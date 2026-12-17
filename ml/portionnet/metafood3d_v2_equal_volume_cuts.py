"""Suggest equal-volume cuts on one RGB and check them using independent native scan samples."""

import csv
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from . import metafood3d_v2_single_pose_probability as pose
from . import metafood3d_v2_split_localization as split
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_split_localization_verify import sample_hull
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


OUTPUT = split.ROOT / 'portionnet-equal-volume-cuts-v1'
METHODS = ('equal_width', 'visible_area', 'thickness', 'thickness_detail', 'reversed_thickness')
AXES = ('left-right', 'top-bottom')
LEVELS = np.arange(1, 8)/8
SEEDS = (211, 763)


def quantiles(mass):
    support = np.concatenate(([0.], np.cumsum(mass)))
    support /= support[-1]
    j = np.searchsorted(support, LEVELS, side='left') - 1
    return (j + (LEVELS-support[j]) / (support[j+1]-support[j])) / len(mass)


def source_codes(data):
    model, _, _, refs = split.source(data)
    scan = data.root / 'geometry.npz'
    receipt = read_json(split.SCAN/'maps.json')
    if sha256(scan) != receipt['scan_sha256'] or sha256(pose.POSE) != receipt['pose_sha256']:
        raise ValueError('Native scan or registered camera changed.')
    return model, {**refs, 'geometry': sha256(scan), 'camera': sha256(pose.POSE)}


def suggest_cuts(data, volume):
    frames = data.rgb_cache()
    shape = (len(data.val), VIEWS, 2)
    bounds = np.empty(shape + (2,), dtype=int)
    cuts = np.empty(shape + (len(METHODS), 7))
    for s, food in enumerate(data.val):
        for v, frame in enumerate(data.view_indices[food]):
            mask = frames[frame].max(-1) > 2
            for a, reduce_axis in enumerate((0, 1)):
                counts = mask.sum(axis=reduce_axis)
                indices = np.flatnonzero(counts)
                start, stop = indices[0], indices[-1] + 1
                bounds[s,v,a] = [start,stop]
                counts = counts[start:stop]
                marginal = volume[s,v].sum(axis=reduce_axis)
                # Sub-pixel edges in a 512-bin grid preserve whole coarse-cell mass.
                fine_edges = np.linspace(0., len(counts), len(marginal)*32 + 1)
                area = np.diff(np.interp(fine_edges, np.arange(len(counts)+1), np.r_[0., counts.cumsum()]))
                cells = area.reshape(len(marginal), -1)
                subtotals = cells.sum(axis=1, keepdims=True)
                within = np.divide(cells, subtotals, out=np.full_like(cells, 1./cells.shape[1]), where=subtotals>0)
                fine_volume = (within * marginal[:,None]).ravel()
                cuts[s,v,a] = [LEVELS, quantiles(counts), quantiles(marginal),
                               quantiles(fine_volume), quantiles(marginal[::-1])]
    if not (np.isfinite(cuts).all() and cuts.min()>0 and cuts.max()<1 and np.diff(cuts,axis=-1).min()>0):
        raise ValueError('Invalid cut ordering.')
    return cuts, bounds


def observed_fractions(data, cuts, seed):
    with np.load(data.root/'geometry.npz') as z:
        scans = z['points'][data.view_indices[data.val,0]//VIEWS].astype(float)
    camera = read_json(pose.POSE)
    rotations = np.array(camera['rotation_columns_right_up_near'])
    perspective = np.array(camera['parallax'])
    uniforms = qmc.Sobol(4, scramble=True, seed=seed).random_base2(15)
    realized = np.empty(cuts.shape[:-1]+(8,))
    for s, vertices in enumerate(scans):
        sample = sample_hull(vertices, uniforms)
        for v, (rotation, p) in enumerate(zip(rotations, perspective, strict=True)):
            cam = vertices @ rotation
            screen = cam[:, :2] / (1 - p*cam[:, 2:])
            cam = sample @ rotation
            drawn = cam[:, :2] / (1 - p*cam[:, 2:])
            positions = (drawn - screen.min(0)) / np.ptp(screen, axis=0)
            if positions.min() < -1.e-7 or positions.max() > 1.+1.e-7:
                raise ValueError('Sample projected outside the registered scan.')
            positions[:,1] = 1. - positions[:,1]
            for a in range(2):
                order = np.sort(positions[:,a])
                cumulative = np.searchsorted(order, cuts[s,v,a]) / len(order)
                realized[s,v,a] = np.diff(cumulative, axis=-1, prepend=0., append=1.)
    np.testing.assert_allclose(realized.sum(-1), 1.)
    return realized


def losses(fractions, count):
    observed = fractions.reshape(*fractions.shape[:-1], count, 8//count).sum(-1)
    target = 1./count
    absolute = abs(observed-target)
    return {'misallocated_share_pp': 50*absolute.sum(-1),
            'mean_piece_relative_error_pct': 100*absolute.mean(-1)/target,
            'worst_piece_relative_error_pct': 100*absolute.max(-1)/target,
            'all_pieces_within_20pct_of_target': (absolute.max(-1) <= .20*target)}


def summary(errors, keep):
    return {name:dict(zip(METHODS, arr[keep].mean(axis=(0,1,2)).tolist()))
            for name,arr in errors.items()}


def run():
    data = Development.load(PREPARED)
    model, refs = source_codes(data)
    cuts, bounds = suggest_cuts(data, model)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    # Persist recommended cut positions BEFORE constructing any scan references.
    cut_file = OUTPUT / 'single-photo-cuts.csv'
    names = np.array([data.objects[i]['object_id'] for i in data.val])
    with cut_file.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['object', 'view_slot', 'axis', 'lower_pixel_edge', 'upper_pixel_edge',
                         *[f'{method}_{j}_of_8' for method in METHODS for j in range(1,8)]])
        for s, name in enumerate(names):
            for v in range(VIEWS):
                for a, axis in enumerate(AXES):
                    writer.writerow([name, v, axis, *bounds[s,v,a], *np.round(cuts[s,v,a].ravel(), 8)])
    replicas = [observed_fractions(data,cuts,seed) for seed in SEEDS]
    combined = np.mean(replicas, axis=0)
    file = OUTPUT / 'independent-cut-check.npz'
    np.savez_compressed(file, object_names=names, view_slots=np.arange(VIEWS), axes=AXES, methods=METHODS,
                        rgb_cut_fractions=cuts, rgb_bbox_edges=bounds, seeds=SEEDS,
                        scan_fractions=np.array(replicas,dtype='f4'))
    v = data.targets[data.val,0]
    q25,q75 = np.quantile(data.targets[data.train,0], [.25,.75])
    groups = {'all': np.ones(len(v),bool), 'small': v<=q25, 'middle':(v>q25)&(v<q75), 'large':v>=q75}
    rng = np.random.default_rng(49821)
    boots = {g:rng.integers(mask.sum(),size=(12000,mask.sum())) for g,mask in groups.items()}
    scores, checks = {}, {}
    for k in (2,4,8):
        errs = losses(combined,k)
        loss = errs['misallocated_share_pp']
        scores[k] = {}
        for g, mask in groups.items():
            obj = loss[mask].mean(axis=(1,2))
            scores[k][g] = {'foods':int(mask.sum()), **summary(errs,mask),
                'paired_thickness_minus_area':split.paired_interval(obj[:,2]-obj[:,1],boots[g]),
                'paired_thickness_detail_minus_thickness':split.paired_interval(obj[:,3]-obj[:,2],boots[g])}
        scores[k]['axis'] = {a:dict(zip(METHODS, loss[:,:,i].mean(axis=(0,1)).tolist()))
                             for i,a in enumerate(AXES)}
        obj = loss.mean(axis=(1,2))
        delta = obj[:,2]-obj[:,1]
        scores[k]['object_examples_ranked_on_delta'] = [
            {'food':str(names[i]), 'area_pp':float(obj[i,1]), 'thickness_pp':float(obj[i,2])}
            for i in np.r_[np.argsort(delta)[:4],np.argsort(-delta)[:4]]]
        checks[k] = [dict(zip(METHODS, losses(r,k)['misallocated_share_pp'].mean(axis=(0,1,2)).tolist()))
                     for r in replicas]
    atomic_json(OUTPUT/'results.json', {'dataset':data.fingerprint, 'inputs':refs, 'code_sha256':sha256(__file__),
             'cuts_sha256':sha256(cut_file),'archive_sha256':sha256(file),'scores':scores,'independent_seeds':checks,
             'protocol':{'held_development_objects':len(data.val), 'photos_per_object':VIEWS,
                         'historical_test_objects':0, 'bootstrap_sampling_unit':'individual food; preserve views and axes',
                         'q25_q75_train_ml':[float(q25),float(q75)],'sobol_seeds':SEEDS,'draws_per_seed_per_object':2**15,
                         'render_coordinate_system':'normalized visible food bounding box; projected native scan bounds independently registered to it',
                         'label':'native convex hull, not food interior or calories','new_training':False,
                         'cuts_are_projected_planes':'camera sight rays through each suggested screen line define each cutting plane'}})
    print('Equal-volume cuts',[(k, scores[k]['all']['misallocated_share_pp']) for k in (2,4,8)], flush=True)


if __name__ == '__main__':
    run()
