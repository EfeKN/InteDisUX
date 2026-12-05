"""Evaluation metrics for one explained instance."""
import numpy as np

from .explain.gains import reverse_top_segment
from .models import predict_proba


def faithfulness(model, x, explanation, label, device):
    """Drop of the ground truth probability after reversing the most important segment. Higher is better."""
    reversed_x = reverse_top_segment(x, explanation.bounds, explanation.scores)
    probs = predict_proba(model, np.stack([x, reversed_x]), device)[:, label]
    return float(probs[0] - probs[1])


def rank_match(original, noisy):
    """Robustness of the LIMESegment code: 1 if the ranking of the segment scores is identical.

    A different number of segments counts as a mismatch.
    """
    if len(original.scores) != len(noisy.scores):
        return 0.0
    return float(np.array_equal(np.argsort(original.scores), np.argsort(noisy.scores)))
