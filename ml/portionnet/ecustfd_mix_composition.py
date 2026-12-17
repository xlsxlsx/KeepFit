"""Whole-photo controls trained with individual foods and sums of simulated pairs."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist, pdist


def patch_moments(patches, ntrain, labels):
    """Summarize the distribution of visible patches without any object rectangles."""
    grid = int(np.sqrt(patches.shape[1]))
    codes = patches.astype(np.float32, copy=False)
    codes = codes / np.maximum(np.linalg.norm(codes, axis=2, keepdims=True), 1e-8)
    spatial = codes.reshape(len(codes), grid, grid, -1)
    lo, hi = grid // 4, grid - grid // 4
    central = spatial[:ntrain, lo:hi, lo:hi].mean(axis=(1, 2))
    edge = np.concatenate((spatial[:ntrain, 0], spatial[:ntrain, -1],
                           spatial[:ntrain, :, 0], spatial[:ntrain, :, -1]), axis=1)
    background = edge.mean(axis=1)
    directions = np.stack([(central[labels == c] - background[labels == c]).mean(axis=0)
                           for c in np.unique(labels)])
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-8)
    cutoff = np.quantile((background @ directions.T), .75, axis=0).astype('f4')
    out = []
    for batch in np.array_split(codes, max(1, (len(codes) + 15) // 16)):
        responses = np.maximum(batch @ directions.T - cutoff, 0)
        out.append(np.column_stack((batch.mean(1), (batch ** 2).mean(1),
                                    responses.mean(1), (responses ** 4).mean(1))))
    return np.concatenate(out), codes.shape[2]


def descriptor(moments, dim):
    """Convert averaged patch measurements to whole-scene features."""
    mu = moments[:, :dim]
    sigma = np.maximum(moments[:, dim:2 * dim] - mu ** 2, 0) ** .5
    average, high = np.hsplit(moments[:, 2 * dim:], 2)
    return np.column_stack((mu, sigma, average, high ** .25)).astype(float)


def train_ridge(train, query, target):
    scale = train.std(axis=0)
    scale = np.maximum(scale, max(1e-6, .1 * np.median(scale[scale > 0])
                                  if np.any(scale > 0) else 1.))
    x, q = train / scale, query / scale
    distances = pdist(x, metric='sqeuclidean')
    positive = distances[distances > 1e-8]
    bandwidth = np.median(positive) if positive.size else 1.
    gram = np.exp(-cdist(x, x, metric='sqeuclidean') / bandwidth)
    gram.flat[::len(gram) + 1] += .06
    mean = target.mean(axis=0)
    coef = cho_solve(cho_factor(gram, check_finite=False), target - mean, check_finite=False)
    pred = mean + np.exp(-cdist(q, x, metric='sqeuclidean') / bandwidth) @ coef
    return np.maximum(pred, 0.)


def predict(patches, ntrain, train_rows, held_rows):
    """Return per-image volume (mL) and mass (g); held annotations are never read."""
    patches = np.asarray(patches)
    if patches.ndim == 4:
        patches = patches.reshape(len(patches), -1, patches.shape[-1])
    if patches.ndim != 3 or int(np.sqrt(patches.shape[1])) ** 2 != patches.shape[1]:
        raise ValueError('Expected a square grid of patch descriptors per image.')
    if ntrain != len(train_rows) or len(patches) != ntrain + len(held_rows):
        raise ValueError('Expected the training photographs first, followed by held photographs.')
    ids = np.asarray([r['id'] for r in train_rows])
    labels = np.asarray([r['label'] for r in train_rows])
    target = np.asarray([[r['volume_ml'], r['mass_g']] for r in train_rows], dtype=float)
    moments, dim = patch_moments(patches, ntrain, labels)
    x = descriptor(moments, dim)
    solo = train_ridge(x[:ntrain], x[ntrain:], target)
    unique = np.unique(ids)
    rng = np.random.default_rng(4522)
    # Pick individual physical specimens uniformly, then one photographed view of each.
    by_id = [np.flatnonzero(ids == k) for k in unique]
    classes = [labels[v[0]] for v in by_id]
    pairs = [(a, b) for a in range(len(unique)) for b in range(a) if classes[a] != classes[b]]
    if not pairs:
        raise ValueError('Simulated mixed meals require at least two different training foods.')
    # The training scene contains two distinct kinds of food with variable visible fractions.
    # Mixing empirical patch distributions does not require locating the food on either photograph.
    n_pairs = min(900, max(len(unique) * 6, len(pairs)))
    sampled = np.asarray(pairs)[rng.choice(len(pairs), size=n_pairs, replace=n_pairs > len(pairs))]
    first, second = np.array([[rng.choice(by_id[a]), rng.choice(by_id[b])] for a, b in sampled]).T
    fraction = rng.uniform(.25, .75, size=(n_pairs, 1))
    mixed = descriptor(fraction * moments[first] + (1 - fraction) * moments[second], dim)
    sums = target[first] + target[second]
    pair = train_ridge(mixed, x[ntrain:], sums)
    # Equal counts of real singleton training images and synthetic pairs balance the count prior.
    choice = rng.choice(n_pairs, size=ntrain, replace=ntrain > n_pairs)
    both = train_ridge(np.vstack((x[:ntrain], mixed[choice])), x[ntrain:], np.vstack((target, sums[choice])))
    return {'whole-single': solo, 'whole-double-single': 2 * solo,
            'whole-synthetic-pairs': pair, 'whole-synthetic-mixed-count': both}
