"""Check one-photo cut lines against a visual hull carved using only the other nineteen views."""

from pathlib import PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import ConvexHull
from scipy.stats import qmc

from . import metafood3d_v2_equal_volume_cuts as cuts
from . import metafood3d_v2_registered_empty_space as gaps
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_split_localization_verify import sample_hull
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


OUTPUT = cuts.OUTPUT.parent/'portionnet-gap-aware-cuts-v1'
METHODS = ('width','area','thickness','half-gap','full-gap')


def cut_recommendations(mask, model, existing):
    y,x = np.where(mask)
    points = np.column_stack((x,y))
    surface = Image.new('1',(mask.shape[1],mask.shape[0]))
    ImageDraw.Draw(surface).polygon([tuple(row) for row in points[ConvexHull(points).vertices].tolist()],fill=1)
    filled = np.array(surface)
    region = np.s_[y.min():y.max()+1,x.min():x.max()+1]
    def pool(img):
        return np.asarray(Image.fromarray(img[region].astype('f4')).resize(
            (16,16), resample=Image.Resampling.BOX))
    hull_area = pool(filled)
    fraction = np.divide(pool(mask),hull_area,out=np.ones_like(hull_area),where=hull_area>0).clip(0.,1.)
    suggested = np.empty((2,len(METHODS),7))
    suggested[:,:3] = existing[:,:3]
    for axis in (0,1):
        for j,strength in enumerate((.5,1.)):
            corrected = model*(1.-strength*(1.-fraction))
            suggested[axis,3+j] = cuts.quantiles(corrected.sum(axis=axis))
    return suggested


def independent_scan(data, food, raw, images, rot, bend, uniforms, lines):
    cloud = (raw-raw.mean(0)).astype(float)
    cloud /= np.linalg.norm(cloud,axis=1).max()
    points = sample_hull(cloud,uniforms)
    positions, outside = [], []
    for v,image in enumerate(images):
        mask = image.max(2)>2
        yy,xx = np.where(mask)
        low,high = np.array([xx.min(),yy.min()]), np.array([xx.max(),yy.max()])
        surface = gaps.project(cloud,rot[v],bend[v])
        projected = gaps.registered(gaps.project(points,rot[v],bend[v]),surface,low,high)
        xy = np.rint(projected).astype(int)
        valid = (xy>=0).all(1) & (xy<np.array([mask.shape[1],mask.shape[0]])).all(1)
        x,y = xy.clip(0,[mask.shape[1]-1,mask.shape[0]-1]).T
        expanded = ndimage.binary_dilation(mask,structure=np.ones((3,3),bool))
        outside.append((~valid)|(~expanded[y,x]))
        # Pixel-edge coordinates put the saved cuts into the actual held-photo frame.
        positions.append((projected+.5-low)/(1.+high-low))
    misses = np.sum(outside,0)
    result = np.empty((VIEWS,2,3,len(METHODS),8))
    preserved = np.empty((VIEWS,3))
    for v,position in enumerate(positions):
        other_misses = misses-outside[v]
        for test,keep in enumerate((np.ones(len(misses),bool),other_misses<=1,other_misses<=0)):
            preserved[v,test] = keep.mean()
            if keep.sum()<256:
                raise ValueError(f'Insufficient scan volume for query {food}/{v}.')
            for a in (0,1):
                coord = np.sort(position[keep,a])
                cumulative = np.searchsorted(coord,lines[v,a])/len(coord)
                result[v,a,test] = np.diff(cumulative,axis=-1,prepend=0.,append=1.)
    return result,preserved


def run():
    data = Development.load(PREPARED)
    root = cuts.OUTPUT
    old = root/'independent-cut-check.npz'
    if sha256(old)!=read_json(root/'results.json')['archive_sha256']:
        raise ValueError('Previous cut lines changed.')
    with np.load(old) as z:
        existing = z['rgb_cut_fractions']
    model,_,_,inputs = cuts.split.source(data)
    receipt = read_json(gaps.OUTPUT/'dev-geometry.json')
    camera = read_json(cuts.pose.POSE)
    if sha256(cuts.pose.POSE)!=receipt['camera_sha256'] or data.fingerprint!=receipt['dataset']:
        raise ValueError('Camera or sample identity changed.')
    rotations = np.array(camera['rotation_columns_right_up_near'])
    bend = np.array(camera['parallax'])
    frames = data.rgb_cache()
    lines = np.stack([[cut_recommendations(frames[index].max(2)>2,model[s,v],existing[s,v])
                       for v,index in enumerate(data.view_indices[food])] for s,food in enumerate(data.val)])
    if not np.isfinite(lines).all() or np.any(np.diff(lines,axis=-1)<=0):
        raise ValueError('Invalid cut lines.')
    OUTPUT.mkdir(exist_ok=True,parents=True)
    file = OUTPUT/'photo-cuts.npz'
    np.savez_compressed(file, ids=data.val,methods=METHODS,cut_fractions=lines)
    samples = qmc.Sobol(4,scramble=True,seed=294).random_base2(15)
    outcome,retained = [],[]
    with ZipFile(read_json(data.root/'dataset.json')['archive']) as archive:
        for n,(food,(name,crc)) in enumerate(zip(data.val,receipt['raw_members'],strict=True)):
            def food_id(path):
                return tuple(part.casefold() for part in PurePosixPath(path).parts[4:6])
            if archive.getinfo(name).CRC!=crc or food_id(name)!=food_id(data.objects[food]['cloud_member']):
                raise ValueError('Mismatched reference scan for held photograph.')
            cloud = gaps.dense.read_points(archive,name,4096)
            result,keep = independent_scan(data,food,cloud,frames[data.view_indices[food]],rotations,bend,samples,lines[n])
            outcome.append(result)
            retained.append(keep)
    fractions = np.stack(outcome)
    np.testing.assert_allclose(fractions.sum(-1),1.)
    retained = np.stack(retained)
    truth_file = OUTPUT/'independent-shares.npz'
    np.savez_compressed(truth_file,ids=data.val,reference=['outer','two-misses','one-miss'],fractions=fractions.astype('f4'),
                        fraction_kept=retained)
    # Gaps are used only to stratify the scored foods. The threshold was set on training scans.
    train = gaps.OUTPUT/'train-geometry.npz'
    if sha256(train)!=read_json(gaps.OUTPUT/'train-geometry.json')['sha256']:
        raise ValueError('Training volume reference changed.')
    with np.load(train) as z:
        np.testing.assert_array_equal(z['ids'],data.train)
        threshold = float(np.quantile(1.-z['retained'][:,1],.75))
    groups = {'all':np.ones(len(data.val),bool),'large-gaps':1.-retained[:,:,1].mean(1)>=threshold}
    rng = np.random.default_rng(1678)
    bootstrap = {k:rng.integers(g.sum(),size=(12000,g.sum())) for k,g in groups.items()}
    scores = {}
    for count in (2,4,8):
        losses = cuts.losses(fractions,count)['misallocated_share_pp'].mean(axis=(1,2))
        for t,ref in enumerate(('outer','two-misses','one-miss')):
            for key,mask in groups.items():
                err = losses[mask,t]
                scores[f'{count}/{ref}/{key}'] = {'foods':int(mask.sum()),'tv_pp':dict(zip(METHODS,err.mean(0).tolist())),
                    'thickness_minus_area':cuts.split.paired_interval(err[:,2]-err[:,1],bootstrap[key]),
                    'half_gap_minus_thickness':cuts.split.paired_interval(err[:,3]-err[:,2],bootstrap[key]),
                    'full_gap_minus_thickness':cuts.split.paired_interval(err[:,4]-err[:,2],bootstrap[key])}
    atomic_json(OUTPUT/'results.json',{'code_sha256':sha256(__file__),'inputs':inputs,'lines':sha256(file),
                'scan_check':sha256(truth_file),'fits':0,'train_gap_threshold':threshold,'scores':scores,
                'held_test_objects':0,'development_objects':len(data.val),'points_sampled_per_food':len(samples),
                'reference':'4096-point scan convex hull carved by 19 other silhouettes, single zoom and XY translation for projection'})
    print(scores['8/two-misses/all'],flush=True)


if __name__=='__main__':
    run()
