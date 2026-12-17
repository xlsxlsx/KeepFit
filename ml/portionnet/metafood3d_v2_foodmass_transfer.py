"""Evaluate an external single-photo mass regressor and its incremental information."""

import argparse
import pickletools
import shutil
import sys
import tempfile
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from scipy.spatial.distance import cdist
from torch import nn

from . import metafood3d_v2_composition_mixture as mix
from .common import atomic_json, read_json, sha256


OUTPUT = Path('research/portionnet/portionnet-foodmass-author-v1')
WEIGHTS = Path('.cache/asa24-joint3-base-fold0.pt')
EXPECTED = '36ae81039ba6674305a0abc339408e21701673f0ce44d4e88395d4588d544780'
CONFIG = Path('data/raw/asa24-portions-v1/joint3-model-config.json')
MODES = ('plain', 'author', 'shuffled')


def tensor_state():
    # The full release adds pandas training tables after state_dict. Keep the tensor-only portion
    # of the serialized mapping, then use PyTorch's restricted weights-only loader.
    if sha256(WEIGHTS) != EXPECTED:
        raise ValueError('Downloaded weight hash differs from the author release.')
    with tempfile.TemporaryDirectory(prefix='author-mass-', dir=OUTPUT) as tmp:
        safe = Path(tmp) / 'weights.pt'
        with ZipFile(WEIGHTS) as original, ZipFile(safe, 'w') as new:
            for name in original.namelist():
                if name.endswith('/data.pkl'):
                    a = original.read(name)
                    start = next(pos for op, arg, pos in pickletools.genops(a)
                                 if op.name == 'BINUNICODE' and arg == 'n_side')
                    new.writestr(name, a[:start] + b'u.')
                else:
                    with original.open(name) as src, new.open(name, 'w', force_zip64=True) as dst:
                        shutil.copyfileobj(src, dst, length=1024 * 1024)
        return torch.load(safe, map_location='cpu', weights_only=True)['state_dict']


class PortionReadout(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.side = nn.Sequential(nn.Linear(2, 128), nn.GELU())
        self.trunk = nn.Sequential(nn.Linear(1664, 512), nn.GELU(), nn.Dropout(.2))
        self.residual = nn.Linear(512, 1)
        self.volume = nn.Linear(1536, 1)

    def forward(self, images):
        tokens = self.backbone(pixel_values=images).last_hidden_state
        pooled = torch.cat((tokens[:, 0], tokens[:, 1:].mean(1)), 1)
        side = self.side(images.new_zeros((len(images), 2)))
        hidden = self.trunk(torch.cat((pooled, side), 1))
        return torch.cat((self.residual(hidden), self.volume(pooled)), 1)


def model_from_release():
    sys.path.append(str(Path('.cache/smolvlm-portion-deps').resolve()))
    from transformers import Dinov2Config, Dinov2Model
    config = read_json(CONFIG)
    if any(config[k] != 'False' for k in ('pad43','qwen','domain_flag','text_features')):
        raise ValueError('Expected the independently trained image-only release.')
    weights = tensor_state()
    translation = {'.attention.q_proj.': '.attention.attention.query.',
                   '.attention.k_proj.': '.attention.attention.key.',
                   '.attention.v_proj.': '.attention.attention.value.',
                   '.attention.o_proj.': '.attention.output.dense.'}
    converted = {}
    for k, v in weights.items():
        for a, b in translation.items():
            k = k.replace(a, b)
        converted[k] = v
    size = int(np.sqrt(converted['backbone.embeddings.position_embeddings'].shape[1] - 1)) * 14
    configuration = Dinov2Config(image_size=size, hidden_size=768, num_hidden_layers=12, num_attention_heads=12)
    configuration._attn_implementation = 'sdpa'
    model = PortionReadout(Dinov2Model(configuration))
    model.load_state_dict(converted, strict=True)
    return model.eval().cuda()


@torch.inference_mode()
def extract(data, train_slots):
    model = model_from_release()
    pixels = data.rgb_cache()
    mean = torch.tensor((.485,.456,.406),device='cuda')[None,:,None,None]
    std = torch.tensor((.229,.224,.225),device='cuda')[None,:,None,None]
    def encode(ids):
        raw = np.stack([np.asarray(Image.fromarray(pixels[i]).resize((448, 336), Image.Resampling.BICUBIC))
                        for i in ids])
        x = (torch.from_numpy(raw).cuda().permute(0,3,1,2).float()/255. - mean)/std
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return model(x).float().cpu().numpy()
    rows = (data.view_indices[data.train[:,None],train_slots],data.view_indices[data.val])
    features = []
    for ids in rows:
        indices = ids.ravel()
        values = []
        for k in range(0, len(indices), 24):
            values.append(encode(indices[k:k+24]))
            if k % 480 == 0:
                print('Author mass encoder', k, '/', len(indices), flush=True)
        out = np.concatenate(values)
        singleton = encode(indices[:1])[0]
        if not np.allclose(out[0], singleton, atol=.09, rtol=.005):
            raise ValueError('Single-photo and batch model outputs differ.')
        features.append(out.reshape(*ids.shape, 2).astype(np.float64))
    p = OUTPUT / 'author-heads.npz'
    np.savez_compressed(p, train_ids=data.train, train_slots=train_slots, dev_ids=data.val,
                        train=features[0], dev=features[1])
    atomic_json(OUTPUT / 'features.json', {'dataset': data.fingerprint,'weight_sha256': EXPECTED,
                'raw_outputs':'log grams before publication clipping and depth-derived auxiliary scalar',
                'archive_sha256':sha256(p),'script_sha256':sha256(__file__),'inference_photos':1,
                'training_images':int(rows[0].size),'development_images':int(rows[1].size),'historical_test_images':0})


def solve_readout(data, bank, fit, held, fslots, hslots, fitted, parent, author_f, author_h, mass):
    if np.intersect1d(fit,held).size or not np.isin(fit,data.train).all():
        raise ValueError('Training and held food must be disjoint.')
    a, b = mix.common.visual_kernel(bank[0],fit,held)
    b = b[(np.arange(len(held))[:,None]*mix.VIEWS+hslots).ravel()]
    # All quantities in the reference derive from one local food label or one image's anchor.
    pos = np.searchsorted(data.train, fit)
    fitted = np.log(fitted.clip(.01))
    parent = np.log(parent.clip(.01))
    y = np.log(data.targets[fit].clip(.01))
    yg = np.log(mass[pos].clip(.01))
    quantity = np.column_stack((y,yg))
    fshape = bank[1][fit[:,None],fslots,:8]
    qshape = bank[1][held[:,None],hslots,:8]
    ff = np.concatenate((fitted,fshape),-1)
    qq = np.concatenate((parent,qshape),-1)
    center = ff.mean((0,1))
    scale = ff.std((0,1)).clip(.10)
    x = ((ff - center)/scale).mean(1)
    z = ((qq - center)/scale).reshape(-1,x.shape[-1])
    def ker(x1,x2):
        return np.exp(-cdist(x1,x2,'sqeuclidean')/(2*x1.shape[1]))
    k, c = a + ker(x,x), b + ker(z,x)
    author_center, author_scale = author_f.mean((0,1)), author_f.std((0,1)).clip(.10)
    xf = ((author_f-author_center)/author_scale).mean(1)
    zh = ((author_h-author_center)/author_scale).reshape(-1,2)
    rng = np.random.default_rng(77)
    shuffled = np.arange(len(xf))
    # Preserve the broad food identity distribution while breaking exact single-specimen pairing.
    for t in np.unique(data.classes[fit]):
        selected = np.flatnonzero(data.classes[fit]==t)
        shuffled[selected] = np.roll(rng.permutation(selected),1) if len(selected)>1 else selected
    outputs = {}
    base_fit = np.column_stack((fitted.mean(1), fitted.mean(1)[:,0]))
    base_held = np.column_stack((parent.reshape(-1,2),parent[...,0].ravel()))
    for mode in MODES:
        kfit, ktest = k, c
        if mode != 'plain':
            donors = xf if mode=='author' else xf[shuffled]
            kfit = k + .7*ker(donors,donors) + .35*a*ker(donors,donors)
            ktest = c + .7*ker(zh,donors) + .35*b*ker(zh,donors)
        amount = mix.common.readout(kfit,ktest,quantity-base_fit)[0]+base_held
        outputs[mode] = np.exp(amount.clip(-4.,9.)).reshape(*parent.shape[:2],3)
    return outputs


def run(stage):
    data = mix.Development.load(mix.PREPARED)
    initial, slots, src, _, recipe, veto, proof = mix.joint.sources(data)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    if stage=='extract':
        return extract(data,slots)
    p = OUTPUT/'author-heads.npz'
    meta = read_json(OUTPUT/'features.json')
    if meta['archive_sha256']!=sha256(p) or meta['dataset']!=data.fingerprint or meta['weight_sha256']!=EXPECTED:
        raise ValueError('Unverified author output.')
    with np.load(p,allow_pickle=False) as z:
        np.testing.assert_array_equal(z['train_slots'],slots)
        np.testing.assert_array_equal(z['train_ids'],data.train)
        np.testing.assert_array_equal(z['dev_ids'],data.val)
        train_heads, dev_heads = z['train'],z['dev']
    truth = data.targets[data.train].astype(np.float64)
    folds,parent,nested = mix.joint.nested_bases(data,initial,src,truth,recipe,veto)
    rgb,shape,_ = mix.common.rgb_inputs(data)
    mass = mix.training_mass(data)[data.train]
    cache = {k:np.full((*slots.shape,3),np.nan) for k in MODES}
    for (f,h),prev in zip(folds,nested,strict=True):
        values=solve_readout(data,(rgb,shape),data.train[f],data.train[h],slots[f],slots[h],prev[f],parent[h],train_heads[f],train_heads[h],mass)
        for k,v in values.items():
            cache[k][h]=v
    if not all(np.isfinite(a).all() for a in cache.values()):
        raise ValueError('Missing held predictions.')
    aux = {'raw_author_g_mae':float(abs(np.exp(train_heads[...,0]).clip(10.,1500.)-mass[:,None]).mean()),
           'raw_author_median_g':float(np.median(np.exp(train_heads[...,0]).clip(10.,1500.))),
           'actual_median_g':float(np.median(mass)),
           'raw_author_log_mass_correlation':float(np.corrcoef(train_heads[...,0].mean(1),np.log(mass))[0,1]),
           'oof_g_mae':{k:float(abs(v[...,2]-mass[:,None]).mean()) for k,v in cache.items()}}
    calibrated = {name: np.empty(slots.shape) for name in ('constant', 'scale', 'scale-and-slope')}
    for f, h in folds:
        predicted = train_heads[f, :, 0].mean(1)
        target_log = np.log(mass[f])
        slope, intercept = np.polyfit(predicted, target_log, 1)
        calibrated['constant'][h] = np.median(mass[f])
        calibrated['scale'][h] = np.exp(train_heads[h, :, 0] + np.median(target_log - predicted)).clip(1., 6000.)
        calibrated['scale-and-slope'][h] = np.exp(slope * train_heads[h, :, 0] + intercept).clip(1., 6000.)
    aux['grouped_calibration_mae_g'] = {k: float(abs(p - mass[:, None]).mean()) for k, p in calibrated.items()}
    selections=[]
    trials=[]
    for t in (0,1):
        y = truth[:,t:t+1]
        rows=[]
        for step in (.125,.25,.5,1.):
            predictions={}
            for k in ('author','shuffled'):
                predictions[k]=mix.common.transfer(parent[...,t],cache['plain'][...,t],cache[k][...,t],step)
            d=abs(predictions['author']-y)-abs(parent[...,t]-y)
            cf=abs(predictions['shuffled']-y)-abs(parent[...,t]-y)
            vals=[float(d[h].mean()) for _,h in folds]
            rows.append({'weight':step,'delta':float(d.mean()),'versus_shuffled':float((d-cf).mean()),
                         'folds':vals,'eligible':bool((d-cf).mean()<0. and d.mean()<0. and sum(i<0 for i in vals)>=4)})
        rows.sort(key=lambda r:r['delta'])
        selections.append({'protected':next((r for r in rows if r['eligible']),None),'best-training':rows[0]})
        trials.append(rows)
    np.savez_compressed(OUTPUT/'training-oof.npz',ids=data.train,slots=slots,parent=parent,**cache)
    lock=OUTPUT/'training-lock.json'
    atomic_json(lock,{'source_sha256':sha256(__file__),'features_sha256':sha256(p),'dataset':data.fingerprint,
                'sources':proof,'mass_diagnostics':aux,'selections':selections,'trials':trials,
                'oof_sha256':sha256(OUTPUT/'training-oof.npz'),'historical_test_evaluations':0})
    ref = mix.joint.stack.open_ledger(mix.joint.tail.OUTPUT/'locked-predictions.csv',data)
    devslots=np.broadcast_to(np.arange(mix.VIEWS),ref.shape[:2])
    vals=solve_readout(data,(rgb,shape),data.train,data.val,slots,devslots,parent,ref,train_heads,dev_heads,mass)
    records={}
    for name,arm in product(('protected','best-training'),('author','shuffled')):
        pred=ref.copy()
        for t in (0,1):
            sel=selections[t][name]
            if sel:
                pred[...,t]=mix.common.transfer(ref[...,t],vals['plain'][...,t],vals[arm][...,t],sel['weight'])
        ledger=OUTPUT/f'{name}-{arm}-predictions.csv'
        mix.save_predictions(ledger,data,pred,data.val)
        np.testing.assert_array_equal(mix.joint.stack.open_ledger(ledger,data),pred)
        records[f'{name}-{arm}']={'metrics':mix.metrics(data,pred,data.val),'paired':mix.joint.stack.paired(data,ref,pred),
                                  'ledger_sha256':sha256(ledger)}
    atomic_json(OUTPUT/'results.json',{'dataset':data.fingerprint,'training_lock_sha256':sha256(lock),'results':records,
                'baseline':mix.metrics(data,ref,data.val),'historical_test_evaluations':0})
    print(aux,selections,{k:v['metrics'] for k,v in records.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('extract','evaluate'))
    run(parser.parse_args().stage)
