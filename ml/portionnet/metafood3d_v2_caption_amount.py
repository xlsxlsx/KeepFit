"""Check whether a generated food description or visible-piece answers improve the locked RGB forecast."""

from itertools import product

import numpy as np
from scipy.linalg import solve
from sklearn.feature_extraction.text import TfidfVectorizer

from . import metafood3d_v2_caption_evidence as caption
from . import metafood3d_v2_patch_gallery as gallery
from . import metafood3d_v2_selective_rgb as stack
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = caption.OUTPUT
PANELS = ('text', 'piece-container', 'language-hidden', 'text-and-hidden')
METHODS = ('offset', 'direct', 'density')


def feature_rows(data, slots):
    proof = read_json(OUTPUT / 'feature-verification.json')
    text_file, feature_file = OUTPUT / 'captions.json', OUTPUT / 'single-photo-evidence.npz'
    if (proof['dataset'] != data.fingerprint or proof['captions_sha256'] != sha256(text_file)
            or proof['source_sha256'] != sha256(caption.__file__) or proof['evidence_sha256'] != sha256(feature_file)):
        raise ValueError('Visual language evidence needs to come from verified images.')
    doc = read_json(text_file)
    train_ids = data.view_indices[data.train[:, None], slots].ravel()
    dev_ids = data.view_indices[data.val].ravel()
    with np.load(feature_file, allow_pickle=False) as z:
        np.testing.assert_array_equal(z['view_index'], np.r_[train_ids, dev_ids])
        np.testing.assert_array_equal(z['view_index'], doc['rgb_indices'])
        arrays = (np.asarray(doc['captions']), z['answers'], z['hidden'])
    parts = []
    for ids, n, s in [(train_ids, len(data.train), slice(0,len(train_ids))),
                      (dev_ids, len(data.val), slice(len(train_ids),None))]:
        parts.append(tuple(x[s].reshape(n, -1, *x.shape[1:]) for x in arrays))
    return parts, proof


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1.e-6)


def kernels(train, test, anchor, query):
    a_text, a_opts, a_hidden = train
    b_text, b_opts, b_hidden = test
    tf_fit = tf_test = 0.
    for vect in (TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 4), max_features=1600, min_df=2),
                 TfidfVectorizer(ngram_range=(1, 2), max_features=1000, min_df=2)):
        initial = vect.fit_transform(a_text.ravel()).toarray().astype(np.float32)
        grouped = unit(initial.reshape(*a_text.shape, -1).mean(1))
        held = vect.transform(b_text.ravel()).astype(np.float32)
        tf_fit += .5 * (grouped @ grouped.T)
        tf_test += .5 * (held @ grouped.T)

    def geometric(raw, held):
        center = raw.mean((0, 1))
        normal = raw.std((0, 1)).clip(.025)
        anchor = ((raw - center) / normal).mean(1)
        q = ((held - center) / normal).reshape(-1, len(center))
        def mixture(x):
            dist = (np.square(x).mean(1, keepdims=True) + np.square(anchor).mean(1) -
                    2. * (x @ anchor.T) / len(center)).clip(0.)
            return .75 * np.exp(-.6 * dist) + .25 * (unit(x) @ unit(anchor).T)
        return mixture(anchor), mixture(q)
    options = geometric(a_opts, b_opts)
    language = geometric(a_hidden, b_hidden)
    amounts = geometric(np.log1p(anchor), np.log1p(query))
    mixed = tuple(.50 * txt + .35 * h + .15 * opt for txt,h,opt in zip((tf_fit,tf_test), language, options))
    return {k:tuple(x + .35 * base for x,base in zip(pair,amounts)) for k,pair in
            zip(PANELS, ((tf_fit,tf_test), options, language, mixed))}


def model(features, target, anchor, held, gold, reverse=None):
    banks = kernels(features, target, anchor, held)
    if reverse is not None:
        banks = kernels(tuple(arr[reverse] for arr in features), target, anchor, held)
    y = np.log1p(gold)
    prior = np.log1p(anchor).mean(1)
    labels = np.column_stack((y, y-prior, y[:, 1] - y[:, 0] - (prior[:, 1] - prior[:, 0])))
    center = labels.mean(0)
    current = np.log1p(held)
    proposals = {}
    for panel, pair in banks.items():
        gram, cross = pair
        beta = solve(gram.astype(np.float64) + .9 * np.eye(len(gold)), labels - center, assume_a='pos')
        z = (cross @ beta + center).reshape(*current.shape[:2], -1)
        offset = z[..., 2:4]
        density = offset.copy()
        density[..., 1] = z[..., 4]
        for name, suggested in [('offset', offset), ('direct', z[..., :2] - current), ('density', density)]:
            proposals[panel + '-' + name] = suggested.clip(-.5, .5)
    return proposals


def subsets(values, idx):
    return tuple(part[idx] for part in values)


def mixed_classes(c):
    rng = np.random.default_rng(321)
    reverse = np.arange(len(c))
    for category in np.unique(c):
        rows = rng.permutation(np.flatnonzero(c == category))
        reverse[rows] = np.roll(rows, 1)
    return reverse


def adjust(base, signal, strength, mode, upper):
    if mode == 'large-safe':
        signal = np.where((base > upper) & (signal < 0.), 0., signal)
    if mode == 'raise':
        signal = signal.clip(0.)
    return np.where(signal != 0., np.expm1((np.log1p(base) + strength*signal).clip(0., 10.)), base)


def select(data, base, oof, folds):
    choices, audit = {}, {}
    for t in (0, 1):
        gold = data.targets[data.train, None, t]
        before = abs(base[..., t] - gold)
        trials = []
        for panel, head, mode, w in product(PANELS, METHODS, ('all', 'large-safe', 'raise'), (.125,.375,.75)):
            key = panel + '-' + head
            if t == 0 and head == 'density':
                continue
            repeats = []
            for seed, parts in folds.items():
                cutoff = np.empty((len(base),1))
                large = np.zeros(len(base), bool)
                for f,h in parts:
                    cutoff[h] = np.quantile(base[f,:,t], .75)
                    large[h] = gold[h,0] >= np.quantile(gold[f,0], .75)
                terms = []
                for control in ('paired', 'shuffled'):
                    forecast = adjust(base[...,t], oof[seed][control][key][...,t], w, mode, cutoff)
                    terms.append(abs(forecast-gold) - before)
                diff, mismatch = terms
                repeats.append({'mae_delta': float(diff.mean()), 'large_delta': float(diff[large].mean()),
                    'better_than_shuffled': bool(diff.mean()<mismatch.mean()),
                    'fold_delta': [float(diff[h].mean()) for f,h in parts]})
            ok = all(x['mae_delta']<0 and x['large_delta']<=0. and x['better_than_shuffled'] and
                     sum(d<0 for d in x['fold_delta'])>=4 for x in repeats)
            trials.append({'config':[key,mode,w], 'qualifies':ok, 'repeats':repeats,
                           'worst':max(x['mae_delta'] for x in repeats)})
        trials.sort(key=lambda x:x['worst'])
        for family in (*PANELS, 'all'):
            candidates = trials if family=='all' else [x for x in trials if x['config'][0].rsplit('-',1)[0]==family]
            chosen = next((x for x in candidates if x['qualifies']),None)
            choices.setdefault(family,[]).append(None if chosen is None else chosen['config'])
        choices.setdefault('best-training',[]).append(trials[0]['config'])
        audit[str(t)] = trials
    return choices,audit


def run():
    data = Development.load(PREPARED)
    archive = gallery.OUTPUT/'training-oof.npz'
    if read_json(gallery.OUTPUT/'training-lock.json')['oof_sha256']!=sha256(archive):
        raise ValueError('Upstream OOF reference changed.')
    with np.load(archive,allow_pickle=False) as z:
        np.testing.assert_array_equal(z['ids'],data.train)
        base,slots=z['base'],z['slots']
    (train,dev),proof=feature_rows(data,slots)
    y=data.targets[data.train].astype(np.float64)
    folds,oof={},{}
    for seed in (7,53):
        folds[seed]=[]
        oof[seed]={'paired':{},'shuffled':{}}
        for fit,held in data.folds(seed):
            f,h=(np.searchsorted(data.train,ids) for ids in (fit,held))
            folds[seed].append((f,h))
            for control,order in [('paired',None),('shuffled',mixed_classes(data.classes[fit]))]:
                output=model(subsets(train,f),subsets(train,h),base[f],base[h],y[f],order)
                for k,v in output.items():
                    oof[seed][control].setdefault(k,np.full_like(base,np.nan))[h]=v
        if not all(np.isfinite(x).all() for maps in oof[seed].values() for x in maps.values()):
            raise ValueError('Missing a held caption.')
        print('Completed caption folds',seed,flush=True)
    choices,trials=select(data,base,oof,folds)
    def apply_choice(base_query, raw, rule, threshold):
        out=base_query.copy()
        for t,cfg in enumerate(rule):
            if cfg:
                key,mode,w=cfg
                out[...,t]=adjust(out[...,t],raw[key][...,t],w,mode,threshold[t])
        return out
    selected=base.copy()
    for f,h in folds[7]:
        partial={k:v[h] for k,v in oof[7]['paired'].items()}
        selected[h]=apply_choice(base[h],partial,choices['all'],np.quantile(base[f],.75,axis=(0,1)))
    saved=OUTPUT/'training-oof.npz'
    np.savez_compressed(saved,ids=data.train,slots=slots,base=base,selected=selected)
    lock=OUTPUT/'training-lock.json'
    atomic_json(lock,{'code_sha256':sha256(__file__),'features':proof,'dataset':data.fingerprint,
        'baseline_oof_sha256':sha256(archive),'training_oof_sha256':sha256(saved),'choices':choices,
        'trials':trials,'test_evaluations':0,'dev_evaluations':0})
    ref=open_ledger(gallery.strong.tail.OUTPUT/'locked-predictions.csv',data)
    raw={kind:model(train,dev,base,ref,y,order) for kind,order in
         [('paired',None),('shuffled',mixed_classes(data.classes[data.train]))]}
    results={}
    for family,rule in choices.items():
        for kind in ('paired','shuffled') if family=='all' else ('paired',):
            out=apply_choice(ref,raw[kind],rule,np.quantile(base,.75,axis=(0,1)))
            path=OUTPUT/(family+'-'+kind+'-predictions.csv')
            save_predictions(path,data,out,data.val)
            np.testing.assert_array_equal(open_ledger(path,data),out)
            results[family+'-'+kind]={'metrics':metrics(data,out,data.val),'paired':paired(data,ref,out),
                'ledger_sha256':sha256(path),'groups':[stack.quantify(out[...,t],ref[...,t],data.targets[data.val,None,t],
                stack.bins(data,data.train,data.val,t)) for t in (0,1)]}
    atomic_json(OUTPUT/'results.json',{'training_lock_sha256':sha256(lock),'results':results,
                'baseline':metrics(data,ref,data.val),'test_evaluations':0})
    print('Locked choices',choices,'dev',{k:v['metrics']['selection_score'] for k,v in results.items()},flush=True)


if __name__=='__main__':
    run()
