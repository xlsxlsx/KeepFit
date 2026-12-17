"""Discount training foods that look similar to many unrelated foods in the reference gallery."""

from itertools import product

import numpy as np
import torch

from . import metafood3d_v2_open_recipe_gallery as gallery
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_break25_review import open_ledger, paired
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS, metrics, save_predictions


OUTPUT = gallery.OUTPUT.parent / 'portionnet-reciprocal-gallery-v1'
SEARCH = ('centroid', 'three-views')
PENALTIES = ('none', 'common', 'unrelated')
TRANSFERS = ('relative-error', 'typical-portion', 'energy-per-volume')


@torch.inference_mode()
def image_scores(data, bank):
    dino, _, _ = gallery.prior.prior.ruler.physical.visible.visual.rgb_inputs(data)
    recipe, _ = gallery.prior.prior.recipe.verify_features(
        data, gallery.prior.prior.recipe.IR_FEATURES, 768, ['recipe_crop'])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ids, slots = bank['ids'], bank['slots']
    branches = []
    for weight, source in ((.55, dino[0]), (.45, recipe[0])):
        def encode(features):
            raw = torch.as_tensor(np.ascontiguousarray(features), dtype=torch.float32, device=device)
            return torch.nn.functional.normalize(raw, dim=-1)
        branches.append((weight, encode(source[ids, slots]), encode(source[data.train]).flatten(0, 1)))
    aligned = []
    for start in range(0, len(ids), 64):
        sim = sum(weight * (q[start:start+64] @ refs.T) for weight,q,refs in branches)
        # Average the best three jointly matched photographs of each training food.
        aligned.append(sim.reshape(-1, len(data.train), VIEWS).topk(3).values.mean(-1).cpu().numpy())
    return {'centroid': bank['visual'], 'three-views': np.concatenate(aligned)}


def nearest(data, bank, scores, fit, held, kind):
    fit_index = np.searchsorted(data.train, fit)
    rows = np.flatnonzero(np.isin(bank['ids'], held))
    if np.intersect1d(held, fit).size:
        raise ValueError('Query appeared in the training bank.')
    score = scores[np.ix_(rows, fit_index)].astype(float)
    fit_codes = bank['fit_codes'][fit_index]
    if kind != 'none':
        # Count each training specimen once, irrespective of its number of photos.
        fit_rows = np.flatnonzero(np.isin(bank['ids'], fit))
        np.testing.assert_array_equal(bank['ids'][fit_rows], np.repeat(fit, 3))
        neighbors = scores[np.ix_(fit_rows, fit_index)].reshape(len(fit), 3, len(fit)).mean(1)
        neighbors = neighbors.copy()
        if kind == 'common':
            np.fill_diagonal(neighbors, -np.inf)
        else:
            neighbors[fit_codes[:,None] == fit_codes[None,:]] = -np.inf
        proximity = np.partition(neighbors, -10, axis=0)[-10:].mean(0)
        score -= .5 * proximity[None,:]
    nearest_cols = np.argsort(-score, axis=1, kind='stable')[:,:12]
    local_score = np.take_along_axis(score, nearest_cols, axis=1)
    weights = np.exp(48 * (local_score-local_score[:,:1]))
    weights /= weights.sum(1, keepdims=True)
    codes, inverse = np.unique(fit_codes, return_inverse=True)
    vote = np.zeros((len(rows), len(codes)))
    np.add.at(vote, (np.arange(len(rows))[:,None], inverse[nearest_cols]), weights)
    return fit_index[nearest_cols], weights, codes[vote.argmax(1)], vote.max(1), rows


def proposals(data, bank, fit, held, query, matrices):
    donor_amounts = data.targets[data.train].astype(float)
    residual = np.log(donor_amounts) - np.log(bank['ref']).mean(1)
    output = {}
    identities = {}
    for mode, penalty in product(SEARCH, PENALTIES):
        nearby, weights, winner, confidence, rows = nearest(data, bank, matrices[mode], fit, held, penalty)
        log_amount = np.einsum('ij,ijk->ik', weights, np.log(donor_amounts[nearby]))
        delta = log_amount - np.log(query)
        transfer = {
            'relative-error': np.einsum('ij,ijk->ik', weights, residual[nearby]),
            'typical-portion': delta,
            'energy-per-volume': np.column_stack((np.zeros(len(delta)), delta[:,1]-delta[:,0])),
        }
        identities[mode,penalty] = (winner, confidence, rows)
        for name, directions in transfer.items():
            for gate in ('all', 'confident'):
                mask = confidence >= .65 if gate == 'confident' else np.ones(len(rows), bool)
                output[mode,penalty,name,gate] = directions.clip(-.55,.55) * mask[:,None]
    return output, identities


def run():
    data = Development.load(PREPARED)
    bank = gallery.inputs(data)
    matrices = image_scores(data, bank)
    before = bank['ref'].reshape(-1,2)
    ids = bank['ids'][:len(before)]
    truth = data.targets[ids]
    runs = {}
    ranks = {}
    for seed in (7,53):
        oof, folds = {}, []
        hits = {key:[] for key in product(SEARCH, PENALTIES)}
        for fit, held in data.folds(seed):
            rows = np.flatnonzero(np.isin(ids, held))
            rules, identities = proposals(data, bank, fit, held, before[rows], matrices)
            for key, (winner, _, index) in identities.items():
                np.testing.assert_array_equal(rows, index)
                known = bank['fit_codes'][np.searchsorted(data.train, ids[rows])]
                hits[key].extend(winner == known)
            for key, delta in rules.items():
                oof.setdefault(key, np.full_like(before, np.nan))[rows] = delta
            folds.append(rows)
        ranks[seed] = {'/'.join(key):float(np.mean(values)) for key,values in hits.items()}
        for key, delta in oof.items():
            for t, step in product((0,1), (.125,.375)):
                if key[2]=='energy-per-volume' and t==0:
                    continue
                prediction = before[:,t]*np.exp(step*delta[:,t])
                change = abs(prediction-truth[:,t])-abs(before[:,t]-truth[:,t])
                runs.setdefault((*key,t,step),[]).append({
                    'mean':float(change.mean()), 'folds':[float(change[f].mean()) for f in folds],
                    'high':float(change[truth[:,t]>=np.quantile(truth[:,t],.75)].mean()),
                    'drop_best':float(np.sort(change.reshape(-1,3).mean(1))[1:].mean())})
    choices = {}
    records = []
    for key, tests in runs.items():
        eligible = all(r['mean']<0 and r['drop_best']<0 and r['high']<=0
                       and sum(v<0 for v in r['folds'])>=4 for r in tests)
        records.append({'rule':list(key), 'eligible':eligible,'mean':float(np.mean([r['mean'] for r in tests])), 'runs':tests})
    for name in ('locked', 'training-best', 'plain-control'):
        choices[name] = []
        for t in (0,1):
            available = [r for r in records if r['rule'][4]==t and (r['eligible'] or name!='locked')
                         and (name!='plain-control' or r['rule'][0:2]==['centroid','none'])]
            choices[name].append(min(available,key=lambda r:r['mean'],default=None))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = OUTPUT/'training-lock.json'
    atomic_json(lock,{'source_sha256':sha256(__file__), 'dataset':data.fingerprint, 'inputs':bank['proof'],
                'choices':choices,'exact_code_by_seed':ranks,'trials':records,'development_labels_for_choice':0})
    file = gallery.prior.prior.ruler.physical.parent.caption.OUTPUT/'locked-predictions.csv'
    if sha256(file)!=read_json(file.with_name('results.json'))['results']['locked']['ledger_sha256']:
        raise ValueError('Frozen reference changed.')
    anchor = open_ledger(file,data)
    ref = anchor.reshape(-1,2)
    rules, identities = proposals(data, bank, data.train, data.val, ref, matrices)
    outcomes = {}
    for tag,specs in choices.items():
        pred = ref.copy()
        for t,r in enumerate(specs):
            if r:
                key = tuple(r['rule'][:4])
                pred[:,t] *= np.exp(r['rule'][5]*rules[key][:,t])
        pred = pred.reshape(anchor.shape)
        dest = OUTPUT / (tag+'-predictions.csv')
        save_predictions(dest,data,pred,data.val)
        np.testing.assert_array_equal(pred,open_ledger(dest,data))
        change = abs(pred-data.targets[data.val,None,:])-abs(anchor-data.targets[data.val,None,:])
        outcomes[tag] = {'metrics':metrics(data,pred,data.val),'paired':paired(data,anchor,pred),
                         'large_change':[float(change[data.targets[data.val,t]>=np.quantile(data.targets[data.train,t],.75),:,t].mean()) for t in (0,1)],
                         'ledger_sha256':sha256(dest)}
    _, codes, _ = gallery.prior.prior.workbook(data, data.val)
    known = np.isin(codes, bank['codes'][np.unique(bank['fit_codes'][bank['fit_codes']>=0])])
    diagnostic = {}
    for key, (winner, confidence, _) in identities.items():
        picked = np.where(winner>=0,bank['codes'][winner.clip(0)],'')
        correct = (picked.reshape(-1,VIEWS)==codes[:,None])
        conf = confidence.reshape(-1,VIEWS)>.65
        diag = {'exact':float(correct.mean()),'known_exact':float(correct[known].mean()),
                'foods_high_confidence_when_absent':float(conf[~known].mean()),
                'confident_wrong_fraction':float((conf & ~correct).mean())}
        diagnostic['/'.join(key)] = diag
    atomic_json(OUTPUT/'results.json',{'dataset':data.fingerprint,'training_lock':sha256(lock),
                'reference':metrics(data,anchor,data.val),'outcomes':outcomes,'diagnostics':diagnostic,
                'development_foods':len(data.val),'historical_test_evaluations':0})
    print({k:v['metrics']['selection_score'] for k,v in outcomes.items()}, flush=True)


if __name__=='__main__':
    run()
