"""NNSegment, the change point detector of LIMESegment (Sivill & Flach, 2022).

Re-written from the logic of the public LIMESegment repository.
"""
import numpy as np
import stumpy


def nnsegment_bounds(x, window, n_change_points):
    """Return [0, change points..., T]. May return fewer change points than requested."""
    profile = stumpy.stump(np.asarray(x, dtype=np.float64), m=window)
    neighbour = profile[:, 1].astype(np.int64)
    # A change is proposed where the nearest-neighbour index stops increasing by one.
    proposed = [i for i in range(len(neighbour) - 1) if neighbour[i + 1] != neighbour[i] + 1]

    tolerance = max(window // 2, 1)
    scored = []
    for i in proposed:
        if i < tolerance:                       # too close to the start of the series
            continue
        left, right = x[i - tolerance:i], x[i:i + tolerance]
        mean_change = abs(left.mean() - right.mean())
        std_change = abs(left.std() - right.std())
        std_mean = (left.std() + right.std()) / 2
        if std_mean > 0:
            scored.append((mean_change * std_change / std_mean, i))

    selected = []
    for _, i in sorted(scored, reverse=True):
        if len(selected) == n_change_points:
            break
        if all(not (s - tolerance <= i < s + tolerance) for s in selected):
            selected.append(i)
    return [0] + sorted(selected) + [len(x)]
