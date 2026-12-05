"""One entry point for all explanation methods."""
import numpy as np

from ..models import predict_proba
from . import Explanation
from .intedisux import intedisux
from .lime import guilleme, limesegment, limesegment_bounds, neves
from .sig import integrated_gradients, segment_scores

LIME_METHODS = {"neves": neves, "guilleme": guilleme, "limesegment": limesegment}


def explain(method, x, label, model, background, cfg, rng, device):
    """Explain series x (true class `label`) with one method.

    background : training series, used by the baselines and the optional IG baseline.
    """
    params = cfg["explain"]
    if method in ("neves", "guilleme"):
        return LIME_METHODS[method](x, model, background, params["lime_equal"], rng, device)
    if method == "limesegment":
        return limesegment(x, model, background, params["limesegment"], rng, device)

    # The remaining methods all score segments with SIG.
    ig = params["ig"]
    predicted = int(predict_proba(model, x[None], device).argmax())
    target = label if ig["target"] == "ground_truth" else predicted
    baseline = np.zeros_like(x) if ig["baseline"] == "zero" else background.mean(axis=0)
    attributions = integrated_gradients(model, x, baseline, target, ig["steps"], device)

    if method == "sigsegment":
        bounds = limesegment_bounds(x, params["limesegment"])
        return Explanation(bounds, segment_scores(attributions, bounds))

    if method in ("intedisux", "dissigsegment"):
        return intedisux(model, x, attributions, label, params["intedisux"], device,
                         use_faithfulness=(method == "intedisux"))
    raise ValueError(f"unknown method: {method}")
