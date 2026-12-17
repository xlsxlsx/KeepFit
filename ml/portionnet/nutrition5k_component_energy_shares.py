"""Evaluate weighed food energy shares on held-date overhead RGB pictures."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .common import read_json, sha256
from .nutrition5k_item_locator import DATA, KEYS, RUN, checkpoint, locator_outputs
from .nutrition5k_item_weight import CLASSES, ITEM_MIN_G, SEEDS
from .nutrition5k_pilot_data import parse_row


RAW = Path("data/raw/nutrition5k-pilot")
EXT = Path("research/portionnet/item-locator-external-v1")
REGIONS = Path("research/portionnet/item-region-ablation-v1/manifest.json")
OUT = Path("research/portionnet/real-component-energy-v1")
OTHER = len(KEYS)


def normalize(scores):
    scores = np.asarray(scores, float)
    totals = scores.sum(axis=-1, keepdims=True)
    assert (scores >= 0).all() and (totals > 0).all()
    return scores / totals


def tv(a, b):
    return 50 * np.abs(a - b).sum(axis=-1)


def labels(ids):
    mapping = {item: i for i, (_, _, items) in enumerate(CLASSES) for item in items}
    result = {}
    with (RAW / "dish_metadata_cafe1.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.reader(stream):
            if row[0] not in ids:
                continue
            assert not parse_row(row)["flags"] and row[0] not in result
            measures = np.zeros((2, OTHER + 1))
            for start in range(6, len(row), 7):
                c = mapping.get(int(row[start].split("_")[-1]), OTHER)
                measures[:, c] += [float(row[start + 2]), float(row[start + 3])]
            result[row[0]] = measures
    assert set(result) == ids
    return result


def inputs(directory, split, models):
    info = read_json(directory / "rows.json")
    indices = [i for i, r in enumerate(info["rows"]) if r["split"] == split]
    rows = [info["rows"][i] for i in indices]
    path = directory / "dataset.npz"
    assert sha256(path) == info["archive_sha256"] and info["class_keys"] == KEYS
    assert all(sha256(r["rgb_path"]) == r["rgb_sha256"] for r in rows)
    with np.load(path, allow_pickle=False) as features:
        assert features["dish_ids"].tolist() == [r["dish_id"] for r in info["rows"]]
        full = features["full_rgb"][indices].astype(float)
        if split == "train":
            return rows, full
        maps = torch.from_numpy(features["maps"][indices])
        content = torch.from_numpy(features["grid_content_fraction"])
    seed_areas = []
    for state in models:
        areas = [locator_outputs(state, batch, content)[2].squeeze(-1).numpy() for batch in maps.split(6)]
        seed_areas.append(np.concatenate(areas))
    return rows, full, np.stack(seed_areas)


def saved_outputs(rows, split, arm):
    path = RUN / ("external-predictions.csv" if split == "external" else "predictions.csv")
    index = {r["dish_id"]: i for i, r in enumerate(rows)}
    result = np.full((2, len(SEEDS), len(rows), len(KEYS)), np.nan)
    with path.open(newline="", encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            if r["arm"] != arm or r["split"] != split:
                continue
            pos = (SEEDS.index(int(r["seed"])), index[r["dish_id"]], KEYS.index(r["class_key"]))
            assert np.isnan(result[(0, *pos)])
            result[(slice(None), *pos)] = [float(r["probability"]), float(r["prediction_g"])]
    assert np.isfinite(result).all() and (result >= 0).all()
    return result


def direct(train_x, train_y, query_x, ridge):
    # Cosine kernel ridge on frozen RGB features; square-root targets encode compositions.
    center = train_x.mean(axis=0)
    def kernel_inputs(x):
        x = x - center
        return x / np.maximum(1e-12, np.linalg.norm(x, axis=1, keepdims=True))
    x = kernel_inputs(train_x)
    kernel = x @ x.T + ridge * np.eye(len(x))
    roots = np.sqrt(train_y)
    estimate = roots.mean(axis=0) + kernel_inputs(query_x) @ x.T @ np.linalg.solve(kernel, roots - roots.mean(axis=0))
    return normalize(np.maximum(estimate, 1e-6) ** 2)


def reviewed_items():
    reviewed = defaultdict(dict)
    for r in read_json(REGIONS)["rows"]:
        if r["split"] == "val" and r["reviewed"]:
            reviewed[r["dish_id"]][KEYS.index(r["class_key"])] = r["mask_pixels"]
    for r in read_json(EXT / "visual-box-audit.json")["rows"]:
        reviewed[r["dish_id"]] = {KEYS.index(k): None for k in r["visible_patch_boxes_xyxy"]}
    return reviewed


def write_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def summarize(ledger):
    metrics = {}
    groups = sorted({(r["scope"], r["split"]) for r in ledger})
    for scope, split in groups:
        section = [r for r in ledger if (r["scope"], r["split"]) == (scope, split)]
        scores = defaultdict(list)
        for r in section:
            scores[r["method"]].append(r)
        methods = {}
        for method, entries in scores.items():
            dates = sorted({r["date_group"] for r in entries})
            clusters = {d: [r["error_pp"] for r in entries if r["date_group"] == d] for d in dates}
            avg = np.array([np.mean(clusters[d]) for d in dates])
            weights = np.array([len(clusters[d]) for d in dates])
            rng = np.random.default_rng(1202)
            draw = rng.integers(len(dates), size=(3000, len(dates)))
            boot = (avg[draw] * weights[draw]).sum(1) / weights[draw].sum(1)
            methods[method] = {"mean_pp": np.mean([r["error_pp"] for r in entries]),
                               "date_cluster_ci95": np.quantile(boot, [.025, .975]).tolist() if len(dates) > 1 else None,
                               "top_share_accuracy": np.mean([r["top_correct"] for r in entries])}
        metrics[scope + "/" + split] = {"n": len(entries), "dates": len(dates), "methods": methods}
    return metrics


def paired(ledger, split, scope, a, b):
    keep = [r for r in ledger if r["split"] == split and r["scope"] == scope]
    left, right = ({r["dish_id"]: r for r in keep if r["method"] == k} for k in (a, b))
    assert left.keys() == right.keys() and left
    by_date = defaultdict(list)
    for dish, r in left.items():
        by_date[r["date_group"]].append(r["error_pp"] - right[dish]["error_pp"])
    groups = list(by_date.values())
    totals = np.array([sum(g) for g in groups])
    counts = np.array([len(g) for g in groups])
    draw = np.random.default_rng(1202).integers(len(groups), size=(3000, len(groups)))
    distribution = totals[draw].sum(1) / counts[draw].sum(1)
    return {"from": a, "to": b, "gain_pp": float(totals.sum() / counts.sum()),
            "date_cluster_ci95": np.quantile(distribution, [.025, .975]).tolist(),
            "improved_dishes": sum(v > 0 for g in groups for v in g), "dishes": len(left)}


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True, parents=True)
    models = [checkpoint(RUN, seed, "cpu")["spatial"] for seed in SEEDS]
    train, train_x = inputs(DATA, "train", models)
    blocks = [inputs(DATA, "val", models), inputs(EXT / "features", "external", models)]
    all_rows = train + blocks[0][0] + blocks[1][0]
    ids = {r["dish_id"] for r in all_rows}
    official_test = set().union(*[(RAW / f"{mode}_test_ids.txt").read_text().split() for mode in ("rgb", "depth")])
    official_train = set((RAW / "rgb_train_ids.txt").read_text().split())
    assert len(ids) == len(all_rows) and not (ids & official_test) and ids <= official_train
    dates = np.array([r["date_group"] for r in train])
    assert not set(dates) & {r["date_group"] for b in blocks for r in b[0]}
    measured = labels(ids)
    training = np.stack([measured[r["dish_id"]] for r in train])
    grams, kcals = training[:, 0, :OTHER], training[:, 1, :OTHER]
    density = np.array([np.median(kcals[:, c][grams[:, c] >= ITEM_MIN_G] / grams[:, c][grams[:, c] >= ITEM_MIN_G])
                        for c in range(OTHER)])
    shares = normalize(training[:, 1])
    ridge_scores = {}
    for ridge in (.1, 1., 10.):
        fold = []
        for date in sorted(set(dates)):
            hold = dates == date
            fold.extend(tv(direct(train_x[~hold], shares[~hold], train_x[hold], ridge), shares[hold]))
        ridge_scores[ridge] = float(np.mean(fold))
    best = min(ridge_scores, key=ridge_scores.get)
    visible = reviewed_items()
    ledger, dish_info, details = [], [], []
    for rows, full, areas in blocks:
        split = rows[0]["split"]
        p, local = saved_outputs(rows, split, "auto_region_local_weight")
        pg, global_mass = saved_outputs(rows, split, "global")
        counters = {
            "auto_area": (p * areas).mean(0), "auto_mass": (p * local).mean(0),
            "auto_local_energy": (p * local * density).mean(0),
            "auto_whole_image_energy": (pg * global_mass * density).mean(0),
            "whole_recognition_local_mass": (pg * local * density).mean(0),
            "local_recognition_whole_mass": (p * global_mass * density).mean(0),
        }
        direct_shares = direct(train_x, shares, full, best)
        for i, r in enumerate(rows):
            dish = r["dish_id"]
            measured_g, measured_kcal = measured[dish]
            verified = sorted(c for c in visible[dish] if measured_g[c] >= ITEM_MIN_G)
            operators = {k: v[i] for k, v in counters.items()}
            operators["direct_rgb"] = direct_shares[i, :OTHER]
            operators["training_prior"] = shares.mean(0)[:OTHER]
            tag = {"split": split, "dish_id": dish, "date_group": r["date_group"]}
            multi = sum(measured_g[:OTHER] >= ITEM_MIN_G) >= 2
            dish_info.append({**tag, "multi": bool(multi), "verified": [KEYS[c] for c in verified],
                              "whole_energy_kcal": float(measured_kcal.sum()),
                              "supported_kcal_fraction": float(measured_kcal[:OTHER].sum() / measured_kcal.sum())})
            def record(scope, truth, predictions):
                truth = normalize(truth)
                for method, raw in predictions.items():
                    pred = normalize(raw)
                    ledger.append({**tag, "scope": scope, "method": method, "error_pp": float(tv(pred, truth)),
                                   "top_correct": int(np.argmax(pred) == np.argmax(truth))})
            supported = 1 - direct_shares[i, OTHER]
            whole_plate = {"direct_rgb": direct_shares[i], "training_prior": shares.mean(0)}
            for source in ("auto_local_energy", "auto_whole_image_energy"):
                whole_plate[source + "_and_other"] = np.r_[
                    normalize(operators[source]) * supported, direct_shares[i, OTHER]]
            record("whole_plate_9", measured_kcal, whole_plate)
            if multi:
                record("all_multi_8", measured_kcal[:OTHER], operators)
            if len(verified) < 2:
                continue
            record("verified_multi_8", measured_kcal[:OTHER], operators)
            oracle = {method: values[verified] for method, values in operators.items()}
            oracle["equal"] = np.ones(len(verified))
            oracle["measured_mass"] = measured_g[verified]
            oracle["measured_mass_x_training_density"] = measured_g[verified] * density[verified]
            if split == "val":
                oracle["manual_mask_area"] = np.array([visible[dish][c] for c in verified])
            record("given_visible_classes", measured_kcal[verified], oracle)
            for c in range(OTHER):
                details.append({**tag, "class": KEYS[c], "confirmed_visible": c in verified,
                                "weight_g": measured_g[c], "ingredient_kcal": measured_kcal[c],
                                "supported_truth_share": normalize(measured_kcal[:OTHER])[c],
                                **{k: normalize(v)[c] for k, v in operators.items()}})
    metrics = summarize(ledger)
    pairs = [("auto_mass", "auto_local_energy"), ("auto_area", "auto_whole_image_energy"),
             ("auto_local_energy", "auto_whole_image_energy")]
    result = {"training_dishes": len(train), "training_dates": sorted(set(dates)), "train_density_kcal_g": dict(zip(KEYS, density)),
              "inner_date_cv_ridge": ridge_scores, "chosen_ridge": best, "metrics": metrics, "dishes": dish_info,
              "external_paired_gains": [paired(ledger, "external", "verified_multi_8", a, b) for a, b in pairs],
              "official_test_evaluations": 0, "predictions_sha256": {f: sha256(RUN / f) for f in
              ("predictions.csv", "external-predictions.csv")}, "script_sha256": sha256(Path(__file__))}
    write_csv("dish-errors.csv", ledger)
    write_csv("reviewed-dish-shares.csv", details)
    (OUT / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    for group, m in metrics.items():
        print(group, m["n"], m["dates"], {k: round(v["mean_pp"], 2) for k, v in m["methods"].items()})


if __name__ == "__main__":
    main()
