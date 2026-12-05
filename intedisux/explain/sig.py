"""Integrated Gradients and Segment-level Integrated Gradients (paper Eq. 1 and 2)."""
import numpy as np
import torch


def integrated_gradients(model, x, baseline, target, steps, device):
    """Point-wise IG of the softmax probability of class `target` for one series x of shape (T,)."""
    model.eval()
    x = torch.as_tensor(x, dtype=torch.float32, device=device)
    baseline = torch.as_tensor(baseline, dtype=torch.float32, device=device)
    # Midpoint rule for the path integral.
    alphas = (torch.arange(steps, device=device, dtype=torch.float32) + 0.5) / steps
    path = (baseline + alphas[:, None] * (x - baseline)).requires_grad_(True)
    # The cuDNN LSTM cannot back-propagate in eval mode, so it is switched off here.
    with torch.backends.cudnn.flags(enabled=False):
        prob = torch.softmax(model(path), dim=1)[:, target].sum()
        grads = torch.autograd.grad(prob, path)[0]
    return ((x - baseline) * grads.mean(dim=0)).detach().cpu().numpy()


def segment_scores(attributions, bounds):
    """SIG(s) = sum of the point-wise IG values inside segment s."""
    return np.array([attributions[a:b].sum() for a, b in zip(bounds[:-1], bounds[1:])])
