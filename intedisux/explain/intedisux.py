"""InteDisUX: bottom-up segment merging guided by discrimination and faithfulness gains."""
import numpy as np

from ..models import predict_proba
from . import Explanation
from .gains import discrimination_gain, reverse_top_segment
from .sig import segment_scores


def equal_bounds(length, n_segments):
    """Boundaries of n segments whose lengths differ by at most one."""
    sizes = [len(part) for part in np.array_split(np.arange(length), n_segments)]
    return [0] + np.cumsum(sizes).tolist()


def _faithfulness(model, x, candidates, label, device):
    """p(label | x) - p(label | x with top segment reversed), for a list of (bounds, scores)."""
    batch = np.stack([x] + [reverse_top_segment(x, b, s) for b, s in candidates])
    probs = predict_proba(model, batch, device)[:, label]
    return probs[0] - probs[1:]


def intedisux(model, x, attributions, label, params, device, use_faithfulness=True):
    """Explain one series.

    attributions : point-wise IG values of x.
    label        : class whose probability defines the faithfulness gain.
    use_faithfulness=False gives the DisSIGSegment ablation.
    """
    bounds = equal_bounds(len(x), params["ns"])
    scores = segment_scores(attributions, bounds)
    tolerance = params["gain_tolerance"]

    while len(scores) > params["min_segments"] and len(scores) > 2:
        # All sets obtained by merging one pair of neighbours. Merged scores simply add up.
        candidates = []
        for i in range(len(scores) - 1):
            new_bounds = bounds[:i + 1] + bounds[i + 2:]
            new_scores = np.concatenate([scores[:i], [scores[i] + scores[i + 1]], scores[i + 2:]])
            candidates.append((new_bounds, new_scores))

        dis_gain = np.array([discrimination_gain(x, bounds, i, params["distance"]) for i in range(len(candidates))])
        valid = dis_gain >= -tolerance

        if use_faithfulness:
            faith = _faithfulness(model, x, [(bounds, scores)] + candidates, label, device)
            valid &= (faith[1:] - faith[0]) >= -tolerance

        if not valid.any():
            break
        best = int(np.argmax(np.where(valid, dis_gain, -np.inf)))
        bounds, scores = candidates[best]

    return Explanation(bounds, scores)
