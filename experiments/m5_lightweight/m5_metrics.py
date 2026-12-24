"""Multi-label evaluation helpers for the standalone training scripts."""
import time

import numpy as np


def per_class_f1(scores, target, thresh):
    flags = np.asarray(scores) > thresh
    y = np.asarray(target, dtype=bool)
    if y.ndim != 2 or y.shape != flags.shape or not len(y):
        raise ValueError("Expected matching nonempty clip-by-label arrays")
    tp = (flags & y).sum(0)
    p = tp / np.maximum(1, flags.sum(0))
    r = tp / np.maximum(1, y.sum(0))
    f1 = 2 * tp / np.maximum(1, flags.sum(0) + y.sum(0))
    return p, r, f1, float(f1.mean())


def average_precision(scores, target):
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(target, scores))


def wilson_ci(k, n):
    if not n:
        return float("nan"), float("nan")
    z = 1.959963984540054
    p = k / n
    scale = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / scale
    radius = z * ((p * (1 - p) + z**2 / (4 * n)) / n)**0.5 / scale
    return center - radius, center + radius


def count_params(model):
    return sum(p.numel() for p in model.parameters()) / 1e6


def measure_latency(model, sample_rgb, device, n=20):
    import torch

    x = sample_rgb.unsqueeze(0).to(device)
    model.eval()
    times = []
    with torch.inference_mode():
        for i in range(n + 5):
            if x.is_cuda:
                torch.cuda.synchronize(x.device)
            start = time.perf_counter()
            model(x)
            if x.is_cuda:
                torch.cuda.synchronize(x.device)
            if i >= 5:
                times.append((time.perf_counter() - start) * 1000)
    return float(np.mean(times)), float(np.std(times))
