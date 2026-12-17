"""Locate the ECUSTFD scale coin without reading held marker locations."""

import csv
from pathlib import Path

import cv2
import numpy as np

from . import metafood3d_v2_camera_reference as reference
from .common import atomic_json, sha256


OUTPUT = Path('research/portionnet/portionnet-camera-reference-auto-v1')
ZOOMS = (.7, 1., 1.3)
IOU = .50
CONSISTENCY_ZOOM = .87


def overlap(first, second):
    intersection = np.maximum(np.minimum(first[..., 2:], second[..., 2:]) - np.maximum(first[..., :2], second[..., :2]), 0.)
    union = np.prod(first[..., 2:] - first[..., :2], -1) + np.prod(second[..., 2:] - second[..., :2], -1) - np.prod(intersection, -1)
    return np.prod(intersection, -1) / np.maximum(union, 1.e-8)


def rectangle(x, y, a, b, angle):
    co, si = np.cos(angle), np.sin(angle)
    half = np.sqrt([a*a*co*co + b*b*si*si, a*a*si*si + b*b*co*co])
    return np.r_[[x,y] - half, [x,y] + half]


def candidate_shapes(gray):
    h, w = gray.shape
    span = min(h, w)
    smoothed = cv2.GaussianBlur(gray, (5, 5), 0)
    for low, high in ((25, 65), (50, 110), (85, 175)):
        border = cv2.Canny(smoothed, low, high)
        contours, _ = cv2.findContours(border, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for contour in contours:
            if not span*.030 <= len(contour) <= span*1.9:
                continue
            (x,y), (a,b), angle = cv2.fitEllipse(contour)
            if span*.018 <= min(a,b) <= max(a,b) <= span*.42 and min(a,b) >= .35 * max(a,b):
                yield x, y, a/2, b/2, np.deg2rad(angle)
    circles = cv2.HoughCircles(smoothed, cv2.HOUGH_GRADIENT, dp=1.25, minDist=span * .06,
                             param1=120, param2=24, minRadius=max(5, int(span*.016)), maxRadius=int(span*.18))
    if circles is not None:
        for x, y, r in circles[0]:
            yield x, y, r, r, 0.


def features(image, edges, proposal):
    x,y,a,b,angle = proposal
    length = min(image.shape[:2])
    grid = np.linspace(-1.27, 1.27, 23, dtype=np.float32)
    u,v = np.meshgrid(grid, grid)
    radius = np.sqrt(u*u + v*v)
    co, si = np.cos(angle), np.sin(angle)
    mx = (x + a*co*u - b*si*v).astype(np.float32)
    my = (y + a*si*u + b*co*v).astype(np.float32)
    patch = cv2.remap(image, mx, my, cv2.INTER_LINEAR).astype(np.float64) / 255.
    dist = cv2.remap(edges, mx, my, cv2.INTER_LINEAR)
    gray = patch.mean(2)
    colors = (radius < .76, (radius >= .76) & (radius < .96), (radius >= 1.07) & (radius < 1.25))
    gray_areas = [gray[mask] for mask in colors]
    chroma = patch.max(2) - patch.min(2)
    ring = (radius >= .86) & (radius < 1.05)
    boundary = dist[ring]
    shape = [np.log(max(a,b) / length), np.log(min(a,b) / max(a,b)), x / image.shape[1], y / image.shape[0],
             abs(x / image.shape[1] - .5), abs(y / image.shape[0] - .5),
             *[np.mean(s) for s in gray_areas], *[np.std(s) for s in gray_areas],
             *[np.mean(chroma[m]) for m in colors], *[np.std(chroma[m]) for m in colors],
             np.mean(gray_areas[0]) - np.mean(gray_areas[2]),
             np.quantile(gray_areas[0], .9) - np.quantile(gray_areas[0], .1),
             boundary.mean(), np.quantile(boundary, .8), np.mean(boundary < 1.55),
             dist[radius <= .70].mean(), np.mean(dist[radius <= .70] < 1.55)]
    # The edge support is also a label-free screen on high-count images.
    return shape, shape[-3]


def candidates(image):
    h, w = image.shape[:2]
    scale = min(1., 490. / max(h, w))
    resized = cv2.resize(image, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    masks = cv2.Canny(cv2.GaussianBlur(gray, (3,3), 0), 42, 105)
    dist = cv2.distanceTransform(255-masks, cv2.DIST_L2, 5)
    found = []
    for elm in candidate_shapes(gray):
        if not np.isfinite(elm).all():
            continue
        box = rectangle(*elm)
        if (box[:2] < 1).any() or (box[2:] > np.asarray([gray.shape[1], gray.shape[0]]) - 2).any():
            continue
        values, edge = features(resized, dist, elm)
        if edge >= .12:
            found.append((edge, box / scale, values))
    found.sort(key=lambda item: item[0], reverse=True)
    kept = []
    for elem in found:
        if not any(overlap(elem[1], prior[1]) >= .72 for prior in kept):
            kept.append(elem)
        if len(kept) == 72:
            break
    return (np.array([box for _,box,_ in kept]).reshape(-1,4), np.array([row for _,_,row in kept]).reshape(-1,25))


def records(rows):
    bank = {}
    for i, row in enumerate(rows):
        payload = (reference.original.DATASET / row['image_path']).read_bytes()
        if reference.original.git_hash(payload) != row['image_blob_sha1']:
            raise ValueError('A signed photo changed.')
        image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        height, width = image.shape[:2]
        for zoom in ZOOMS:
            matrix = cv2.getRotationMatrix2D((width/2,height/2),0,zoom)
            warped = cv2.warpAffine(image, matrix, (width,height), flags=cv2.INTER_LINEAR)
            candidate_boxes, visual = candidates(warped)
            true_marker, marker_visible = reference.transformed_box(reference.original.box(row,'coin'),zoom,width,height)
            _, food_visible = reference.transformed_box(reference.original.box(row,'food'),zoom,width,height)
            scores = overlap(candidate_boxes,true_marker) if marker_visible else np.zeros(len(candidate_boxes))
            food = reference.original.box(row,'food')
            _, food_scale = reference.geometry(food)
            _, coin_scale = reference.geometry(reference.original.box(row,'coin'))
            consistency_warp = cv2.getRotationMatrix2D((width/2,height/2),0,CONSISTENCY_ZOOM)
            smaller = cv2.warpAffine(warped, consistency_warp, (width,height), flags=cv2.INTER_LINEAR)
            extra_boxes, extra_features = candidates(smaller)
            center = np.tile([width/2, height/2],2)
            extra_boxes = ((extra_boxes - center) / CONSISTENCY_ZOOM) + center
            bank[i,zoom] = {'feature': visual, 'box': candidate_boxes, 'iou': scores, 'marker': marker_visible, 'food': food_visible,
                            'extra_feature': extra_features, 'extra_box': extra_boxes,
                            'frame_scale': np.log(food_scale*zoom / np.sqrt(width*height)), 'food_scale': food_scale*zoom,
                            'true_marker_px': coin_scale*zoom}
    return bank


def model(bank, ids):
    use = [bank[i, zoom] for i in ids for zoom in ZOOMS]
    x = np.concatenate([row['feature'] for row in use])
    y = np.concatenate([row['iou'] >= IOU for row in use]).astype(float)
    center, spread = x.mean(0), x.std(0).clip(1.e-4)
    x = np.column_stack((np.ones(len(x)), ((x-center)/spread).clip(-5.,5.)))
    sample = np.where(y > 0, .5 / y.sum(), .5 / max((1-y).sum(), 1.))
    coefficients = np.zeros(x.shape[1])
    for step in range(100):
        pred = 1. / (1. + np.exp(-(x@coefficients).clip(-30, 30)))
        gradient = x.T @ (sample * (pred-y))
        gradient[1:] += .075 * coefficients[1:]
        coefficients -= (.75 if step < 50 else .3) * gradient
    return center, spread, coefficients


def infer(row, trained):
    if not len(row['feature']):
        return {'score': -10000., 'iou': 0., 'marker_px': None, 'stable': False}
    center, spread, coefficients = trained
    def confidence(x):
        design = np.column_stack((np.ones(len(x)), ((x-center)/spread).clip(-5.,5.)))
        return design @ coefficients
    raw = confidence(row['feature'])
    chosen = int(raw.argmax())
    _, scale = reference.geometry(row['box'][chosen])
    agreed = False
    if len(row['extra_feature']):
        second = row['extra_box'][confidence(row['extra_feature']).argmax()]
        _, alternative = reference.geometry(second)
        agreed = bool(overlap(row['box'][chosen],second) >= .60 and abs(np.log(alternative / scale)) <= .15)
    # Ground-truth IoU is used after selecting the proposal, only for external scoring.
    return {'score': float(raw[chosen]), 'iou': float(row['iou'][chosen]), 'marker_px': scale, 'stable': agreed}


def choose_threshold(bank, folds, fit):
    held_results = []
    for fold in np.unique(folds[fit]):
        train = fit[folds[fit] != fold]
        held = fit[folds[fit] == fold]
        trained = model(bank, train)
        held_results.extend(infer(bank[i,zoom],trained) for i in held for zoom in ZOOMS)
    result = {}
    for method, filter_unstable in (('guarded', False), ('consistent', True)):
        ranked = sorted((row for row in held_results if not filter_unstable or row['stable']), key=lambda x:x['score'], reverse=True)
        candidates = []
        if ranked:
            for q in (.04, .08, .12, .20, .30, .45, .65, .85, 1.):
                chosen = ranked[:max(round(len(ranked)*q), 1)]
                precision = sum(row['iou'] >= IOU for row in chosen) / len(chosen)
                if precision >= .90:
                    candidates.append((len(chosen), chosen[-1]['score'], precision))
        chosen = max(candidates, default=(0, None, None))
        result[method] = dict(zip(('selected_inner_count', 'threshold', 'inner_precision'), chosen, strict=True))
    return result


def metrics(rows, bank, forecasts, zoom, method):
    output = [forecasts[i,zoom] for i in range(len(rows)) if bank[i,zoom]['food']]
    eligible = [v for v in output if v['marker']]
    if method == 'forced':
        accepted = [v for v in output if v['marker_px'] is not None]
    else:
        accepted = [v for v in output if v[f'{method}_accepted']]
    correct = [v for v in accepted if v['iou'] >= IOU]
    return {'food_full':len(output),'marker_full':len(eligible),'proposals_iou_50':sum(v['proposal_hit'] for v in eligible),
            'accepted':len(accepted),'correct_iou_50':len(correct),'precision_pct':100*len(correct)/len(accepted) if accepted else None,
            'recall_among_marker_full_pct':100*len(correct)/len(eligible),'accepted_without_full_marker':sum(not v['marker'] for v in accepted),
            'median_abs_marker_scale_error_pct':float(np.median([100*abs(v['marker_px']/v['true_marker_px']-1.) for v in correct])) if correct else None}


def run():
    cv2.setNumThreads(2)
    rows, _, identity = reference.original.read_manifest()
    folds = reference.original.splits(rows)
    bank = records(rows)
    expected = np.array([[float(row['volume_ml']),float(row['mass_g'])] for row in rows])
    _, groups = np.unique([row['food_class'] for row in rows],return_inverse=True)
    classes = np.column_stack((np.eye(groups.max()+1)[groups], [row['view']=='top' for row in rows]))
    protocol = {**identity, 'source_sha256':sha256(__file__),'parent_protocol_sha256':sha256(reference.OUTPUT/'protocol.json'),
                'zooms':ZOOMS,'folds':folds.tolist(),'iou_cutoff':IOU,'inner_precision_target':.90,'uses_whole_image_marker_candidates':True,
                'uses_annotated_food_box_for_volume_only':True,'uses_test_images':False,
                'same_photo_consistency': {'zoom':CONSISTENCY_ZOOM, 'min_iou':.60,'max_abs_diff_log_scale':.15}}
    OUTPUT.mkdir(parents=True,exist_ok=True)
    lock = OUTPUT/'protocol.json'
    atomic_json(lock,protocol)
    scored, locked = {}, []
    for fold in np.unique(folds):
        fit, held = [np.flatnonzero(mask) for mask in (folds != fold, folds == fold)]
        thresholds = choose_threshold(bank,folds,fit)
        locked.append({'fold':int(fold), 'methods':thresholds})
        trained = model(bank,fit)
        frame_fit = np.array([bank[i,1.]['frame_scale'] for i in fit])
        metric_fit = np.log(25*np.array([bank[i,1.]['food_scale']/bank[i,1.]['true_marker_px'] for i in fit]))
        for i in held:
            for zoom in ZOOMS:
                row = bank[i,zoom]
                picked = infer(row,trained)
                rgb = reference.predict(frame_fit,np.array([row['frame_scale']]),expected[fit],classes[fit],classes[i:i+1])[0]
                if picked['marker_px'] is not None:
                    feat = np.log(25*row['food_scale']/picked['marker_px'])
                    located = reference.predict(metric_fit,np.array([feat]),expected[fit],classes[fit],classes[i:i+1])[0]
                else:
                    located = rgb
                active = {}
                for method, rule in thresholds.items():
                    threshold = rule['threshold']
                    active[method] = threshold is not None and picked['score'] >= threshold and (method != 'consistent' or picked['stable'])
                scored[i,zoom] = {**picked,'marker':row['marker'],'food':row['food'],
                                  **{f'{method}_accepted':value for method,value in active.items()},
                                  'true_marker_px':row['true_marker_px'],'proposal_hit':bool(np.any(row['iou'] >= IOU)),
                                  'frame':rgb.tolist(),'forced':located.tolist(),
                                  **{method:(located if active[method] else rgb).tolist() for method in active}}
    report = {name:{str(zoom):metrics(rows,bank,scored,zoom,name) for zoom in ZOOMS}
              for name in ('forced','guarded','consistent')}
    quantities = {}
    for name in ('frame','forced','guarded','consistent'):
        stats = {}
        for zoom in ZOOMS:
            group = np.array([i for i in range(len(rows)) if bank[i,zoom]['food']])
            p = np.array([scored[i,zoom][name] for i in group])
            start = np.array([scored[i,1.][name] for i in group])
            stats[str(zoom)] = {'mae_ml_g':np.abs(p-expected[group]).mean(0).tolist(),
                                'drift_ml_g':np.abs(p-start).mean(0).tolist()}
        quantities[name] = stats
    ledger = OUTPUT/'held-predictions.csv'
    with ledger.open('w',encoding='utf-8',newline='') as handle:
        w = csv.writer(handle)
        w.writerow(['id','fold','zoom','food','marker','candidate_hit','score','iou','guarded_accept','consistent_accept',
                    'estimated_coin_px','true_coin_px','volume_ml','mass_g','frame_ml','frame_g','forced_ml','forced_g',
                    'guarded_ml','guarded_g','consistent_ml','consistent_g'])
        for (i,zoom), row in scored.items():
            w.writerow([rows[i]['specimen_id'],folds[i],zoom,row['food'],row['marker'],row['proposal_hit'],row['score'],row['iou'],
                        row['guarded_accepted'],row['consistent_accepted'],row['marker_px'],row['true_marker_px'],*expected[i],
                        *row['frame'],*row['forced'],*row['guarded'],*row['consistent']])
    atomic_json(OUTPUT/'results.json',{'protocol_sha256':sha256(lock),'ledger_sha256':sha256(ledger),'selection':locked,
                'localization':report,'quantities':quantities,'history_test_evaluations':0})
    print(report, quantities, locked, flush=True)


if __name__ == '__main__':
    run()
