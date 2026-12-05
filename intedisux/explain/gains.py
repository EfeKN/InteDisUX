"""Discrimination gain (paper Fig. 2) and the partial reversal used by faithfulness (Fig. 3)."""
import numpy as np


def _points(x, start, end, mode):
    """Turn a segment into a point set for the Hausdorff distance."""
    values = x[start:end]
    if mode == "values":
        return values[:, None]
    if mode == "time_value":
        return np.stack([np.arange(start, end), values], axis=1)
    if mode == "relative_time_value":
        return np.stack([np.linspace(0.0, 1.0, end - start), values], axis=1)
    raise ValueError(f"unknown distance mode: {mode}")


def hausdorff(a, b):
    """Symmetric Hausdorff distance between two point sets of shape (n, d)."""
    pairwise = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    return float(max(pairwise.min(axis=1).max(), pairwise.min(axis=0).max()))


def _mean_adjacent_distance(x, bounds, mode):
    segments = [_points(x, a, b, mode) for a, b in zip(bounds[:-1], bounds[1:])]
    return np.mean([hausdorff(s, t) for s, t in zip(segments[:-1], segments[1:])])


def discrimination_gain(x, bounds, i, mode="values"):
    """Gain of merging segments i and i+1.

    Only the neighbourhood of the merge is compared: segments i-1 .. i+2 before
    the merge against segments i-1, merged, i+2 after it (as drawn in Fig. 2).
    Needs at least three segments.
    """
    first = max(i - 1, 0)
    last = min(i + 2, len(bounds) - 2)          # index of the right-most neighbour
    before = bounds[first:last + 2]
    after = [b for b in before if b != bounds[i + 1]]
    return _mean_adjacent_distance(x, after, mode) - _mean_adjacent_distance(x, before, mode)


def reverse_top_segment(x, bounds, scores):
    """Copy of x with the most important segment (largest |score|) reversed in time."""
    k = int(np.argmax(np.abs(scores)))
    start, end = bounds[k], bounds[k + 1]
    out = x.copy()
    out[start:end] = x[start:end][::-1]
    return out
