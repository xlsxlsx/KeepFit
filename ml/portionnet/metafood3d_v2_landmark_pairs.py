"""Match corresponding visible parts of similar foods, keeping coordinates in original RGB units."""

from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from . import metafood3d_v2_dino_large as dino
from . import metafood3d_v2_seed7_native_dino_features as weights
from . import metafood3d_v2_single_joint_retest as ensemble
from .common import atomic_json, read_json, sha256
from .metafood3d_v2_under30 import Development, PREPARED, VIEWS


OUTPUT = ensemble.ROOT / 'portionnet-local-landmark-scale-v1'
NEIGHBORS = 24
SIDE = 16
XY = np.stack(np.meshgrid(np.arange(SIDE), np.arange(SIDE)), -1).reshape(-1, 2) / SIDE


def canonical(image):
    y, x = np.nonzero(image.max(-1) > 2)
    side = int(np.ceil(1.08 * max(np.ptp(x) + 1, np.ptp(y) + 1)))
    left = (int(x.min()) + int(x.max()) + 1 - side) // 2
    top = (int(y.min()) + int(y.max()) + 1 - side) // 2
    crop = Image.fromarray(image).crop((left, top, left + side, top + side))
    return np.asarray(crop.resize((224, 224), Image.Resampling.BILINEAR)), side, len(x)


def signed_rows(data):
    source = ensemble.folder('gallery')/'training-oof.npz'
    if sha256(source) != read_json(ensemble.folder('gallery')/'training-lock.json')['training_oof_sha256']:
        raise ValueError('The training slot ledger changed.')
    with np.load(source) as z:
        np.testing.assert_array_equal(data.train, z['ids'])
        slots = z['slots']
    ids = np.r_[np.repeat(data.train, slots.shape[1]), np.repeat(data.val, VIEWS)]
    slots = np.r_[slots.ravel(), np.tile(np.arange(VIEWS), len(data.val))]
    return ids, slots, sha256(source)


@torch.inference_mode()
def encode(data, ids, slots):
    sys.path.append(str(Path('.cache/official-moge2/deps').resolve()))
    if sha256(weights.CHECKPOINT) != dino.HF_SHA:
        raise ValueError('Pretrained weights changed.')
    model = dino.load_model(weights.CHECKPOINT, weights.SOURCE, torch.device('cuda'), torch.bfloat16)
    random = np.random.default_rng(420).standard_normal((dino.DIMENSION, 96)).astype('float32')
    projection = torch.as_tensor(random, device='cuda')
    mu = torch.tensor([.485, .456, .406], device='cuda')[None, :, None, None]
    sd = torch.tensor([.229, .224, .225], device='cuda')[None, :, None, None]
    raw = data.rgb_cache()
    vectors, tokens, masks, scales, areas = [], [], [], [], []
    for start in range(0, len(ids), 20):
        frames = data.view_indices[ids[start:start+20], slots[start:start+20]]
        images, lengths, counts = zip(*(canonical(raw[i]) for i in frames), strict=True)
        x = torch.as_tensor(np.stack(images), device='cuda').permute(0, 3, 1, 2)
        state = model.forward_features(((x.float()/255. - mu)/sd).bfloat16())
        mask = F.avg_pool2d((x.amax(1, keepdim=True)>2).float(), 14).flatten(1) >= .45
        token = state['x_norm_patchtokens'].float() @ projection
        tokens.append(F.normalize(token, dim=-1).half())
        masks.append(mask)
        vectors.append(F.normalize(state['x_norm_clstoken'].float(), dim=-1))
        scales.extend(lengths)
        areas.extend(counts)
    return torch.cat(vectors), torch.cat(tokens), torch.cat(masks), np.log(scales), .5*np.log(areas)


def local_span(points, donor, scramble):
    if len(points) < 5:
        return 0., 0., 0.
    a, b = np.triu_indices(len(points), 1)
    query_dist = np.linalg.norm(points[a]-points[b], axis=1)
    def ratio(other):
        donor_dist = np.linalg.norm(other[a]-other[b], axis=1)
        good = (query_dist >= .22) & (donor_dist >= .22)
        if good.sum() < 3:
            return 0., 0.
        r = np.log(query_dist[good]/donor_dist[good])
        middle = np.median(r)
        return middle, np.median(abs(r-middle))
    aligned, spread = ratio(donor)
    shuffled, _ = ratio(donor[scramble[:len(donor)].argsort()])
    return aligned, shuffled, spread


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    data = Development.load(PREPARED)
    ids, slots, input_hash = signed_rows(data)
    global_features, patches, mask, width, area = encode(data, ids, slots)
    training_rows = len(data.train)*3
    similarity = (global_features @ global_features[:training_rows].T).reshape(len(ids),len(data.train),3)
    score, view = similarity.max(2)
    score[torch.as_tensor(ids[:, None] == data.train[None, :], device='cuda')] = -2.
    values, neighbor = score.topk(NEIGHBORS, dim=1)
    rows = (neighbor * 3 + view.gather(1, neighbor)).cpu().numpy()
    if np.any(ids[:, None] == ids[rows]) or not np.isin(ids[rows], data.train).all():
        raise ValueError('An invalid specimen entered the visual gallery.')
    q = np.repeat(np.arange(len(ids)), NEIGHBORS)
    d = rows.flatten()
    output = np.empty((len(q), 4))
    scramble = np.random.default_rng(52).permutation(32)
    for start in range(0,len(q),96):
        i, j = (torch.as_tensor(x[start:start+96], device='cuda') for x in (q,d))
        dot = patches[i] @ patches[j].transpose(1,2)
        dot.masked_fill_(~(mask[i,:,None] & mask[j,None,:]), -3.)
        goodness, nearest = dot.max(2)
        back = dot.argmax(1).gather(1, nearest)
        mutual = (back == torch.arange(SIDE*SIDE, device='cuda')) & (goodness > .25)
        val, qi = goodness.masked_fill(~mutual,-3.).topk(32, dim=1)
        dj = nearest.gather(1,qi)
        for k, (strength, left, right) in enumerate(zip(val.cpu().numpy(),qi.cpu().numpy(),dj.cpu().numpy(),strict=True)):
            valid = strength > .25
            output[start+k] = (*local_span(XY[left[valid]],XY[right[valid]],scramble),valid.sum())
    OUTPUT.mkdir(parents=True, exist_ok=True)
    artifact = OUTPUT/'pairs.npz'
    np.savez_compressed(artifact, ids=ids, slots=slots, donor_rows=rows, similarity=values.cpu().numpy(),
                        log_width=width, log_sqrt_area=area, matches=output.reshape(*rows.shape,4))
    atomic_json(OUTPUT/'features.json', {'dataset':data.fingerprint, 'features_sha256':sha256(artifact),
                'source_sha256':sha256(__file__), 'training_slots_sha256':input_hash, 'weights_sha256':dino.HF_SHA,
                'training_specimens':len(data.train), 'development_specimens':len(data.val),
                'photos_per_query':1,'historical_test_rows':0})
    print('Local correspondences', output.shape, 'median mutually matched landmarks',np.median(output[:,-1]), flush=True)


if __name__ == '__main__':
    run()
