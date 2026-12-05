"""Segment-level explainers.

Every explainer returns an Explanation: segment boundaries [0, ..., T] and one score per segment.
Segment k covers the time steps bounds[k] : bounds[k + 1].
"""
from typing import NamedTuple

import numpy as np


class Explanation(NamedTuple):
    bounds: list
    scores: np.ndarray
