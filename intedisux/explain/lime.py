"""The three LIME-based baselines, following the public LIMESegment repository.

All of them: draw binary masks, replace the switched-off segments, query the model
and fit a weighted ridge regression whose coefficients are the segment scores.
Difference to the repository: the last time step is perturbed too (the repository
slices up to -1).
"""
import numpy as np
from fastdtw import fastdtw
from scipy import signal
from sklearn.linear_model import Ridge

from ..models import predict_proba
from . import Explanation
from .intedisux import equal_bounds
from .segmentation import nnsegment_bounds


def _draw_masks(n_samples, n_segments, rng):
    return rng.integers(0, 2, size=(n_samples, n_segments))


def _apply_masks(x, bounds, masks, replacement):
    """replacement(k, start, end) returns the new values of segment k."""
    samples = np.repeat(x[None], len(masks), axis=0)
    for sample, mask in zip(samples, masks):
        for k, keep in enumerate(mask):
            if not keep:
                start, end = bounds[k], bounds[k + 1]
                sample[start:end] = replacement(k, start, end)
    return samples


def _fit(masks, model, samples, weights, device):
    # As in the repository, the regression target is the predicted class label.
    labels = predict_proba(model, samples, device).argmax(axis=1)
    return Ridge().fit(masks, labels, sample_weight=weights).coef_


def _mask_weights(masks):
    distance = np.linalg.norm(1 - masks, axis=1)
    return np.exp(-(distance ** 2) / (masks.shape[1] + 1) ** 2)


def neves(x, model, background, params, rng, device):
    """Neves et al. (2021): switched-off segments become the mean of the background data."""
    bounds = equal_bounds(len(x), params["n_segments"])
    width = bounds[1] - bounds[0]
    value = np.mean([background[:, s:s + width].mean() for s in bounds[:-1]])
    masks = _draw_masks(params["n_samples"], params["n_segments"], rng)
    samples = _apply_masks(x, bounds, masks, lambda k, a, b: value)
    return Explanation(bounds, _fit(masks, model, samples, _mask_weights(masks), device))


def guilleme(x, model, background, params, rng, device):
    """Guilleme et al. (2019): switched-off segments are copied from a random background series."""
    bounds = equal_bounds(len(x), params["n_segments"])
    masks = _draw_masks(params["n_samples"], params["n_segments"], rng)
    samples = _apply_masks(x, bounds, masks, lambda k, a, b: background[rng.integers(len(background)), a:b])
    return Explanation(bounds, _fit(masks, model, samples, _mask_weights(masks), device))


def realistic_background(x, nperseg):
    """Keep only the most persistent STFT frequency of x (realistic background perturbation)."""
    nperseg = min(nperseg, len(x))
    freqs, _, z = signal.stft(x, 1, nperseg=nperseg)
    magnitude = np.abs(z)
    persistence = magnitude.mean(axis=1) / (magnitude.std(axis=1) + 1e-12)
    keep = np.zeros_like(z)
    keep[np.argmax(persistence)] = z[np.argmax(persistence)]
    _, background = signal.istft(keep, 1, nperseg=nperseg)
    return background[:len(x)].astype(x.dtype)


def limesegment_bounds(x, params):
    window = max(int(len(x) * params["window_fraction"]), 3)
    return nnsegment_bounds(x, window, params["change_points"])


def limesegment(x, model, background, params, rng, device):
    """LIMESegment: NNSegment + realistic background perturbation + DTW based weights."""
    bounds = limesegment_bounds(x, params)
    masks = _draw_masks(params["n_samples"], len(bounds) - 1, rng)
    flat = realistic_background(x, params["stft_nperseg"])
    samples = _apply_masks(x, bounds, masks, lambda k, a, b: flat[a:b])
    distance = np.array([fastdtw(x, s)[0] for s in samples])
    weights = np.exp(-np.abs((distance - distance.mean()) / (distance.std() + 1e-12)))
    return Explanation(bounds, _fit(masks, model, samples, weights, device))
