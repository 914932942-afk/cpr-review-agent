"""Additional evidence for M2. Running after the M5 readout keeps its original receipt intact."""

import time
from pathlib import Path

import numpy as np
from cpr_agent.review_policy import HEAD, LABELS, VERSION, CONSENSUS_HEAD
from local_review import TESTED_SIZES, LocalHead, patches, score
from sparse_head import features


def wrist_drift(points, confidence):
    """Robust horizontal span in torso units, with at least one observable wrist."""
    p, q = np.asarray(points, float), np.asarray(confidence, float)
    if len(p) < 48 or not np.isfinite(p).all() or not np.isfinite(q).all():
        return None
    body = (q[:, [5, 6, 11, 12]] >= 0.25).all(axis=1)
    if body.mean() < 0.90:
        return None
    unit = np.median(np.linalg.norm(p[body, 5:7].mean(1) - p[body, 11:13].mean(1), axis=1))
    if unit < 1:
        return None
    spans = []
    for j in (9, 10):
        keep = q[:, j] >= 0.25
        if keep.mean() < 0.90:
            continue
        bins = [a[keep[a]] for a in np.array_split(np.arange(len(p)), 10)]
        if min(map(len, bins)) < 2:
            continue
        centers = [np.median(p[a, j, 0]) for a in bins]
        lo, hi = np.percentile(centers, [10, 90])
        spans.append(float((hi - lo) / unit))
    return min(spans) if spans else None


def collect(video, points, confidence, fps=None, sample=None):
    import cv2
    import torch

    start = time.perf_counter()
    root = Path(__file__).resolve().parents[2]

    def result(status, **data):
        return dict(version=VERSION, head=HEAD, status=status, seconds=time.perf_counter() - start, **data)

    if len(points) < 16 or not torch.cuda.is_available():
        return result("unsupported")
    # Use native pixel coordinates only for evaluated capture sizes.
    if sample is not None:
        size = sample[1]
    else:
        cap = cv2.VideoCapture(str(video))
        try:
            size = (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        finally:
            cap.release()
    if size not in TESTED_SIZES:
        return result("unsupported")
    try:
        x = features(points, confidence)
        if x is None:
            return result("insufficient")
        frames = sample[2] if sample is not None and sample[2] is not None else patches(video, points)
    except (ValueError, cv2.error):
        return result("insufficient")
    try:
        model = LocalHead(root, Path(__file__).with_name("local_head.npz"), HEAD)
        with torch.inference_mode():
            t = torch.as_tensor(frames, device="cuda").reshape(-1, 224, 224, 3)
            mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")
            std = torch.tensor([0.229, 0.224, 0.225], device="cuda")
            pixels = ((t / 255.0 - mean) / std).permute(0, 3, 1, 2).contiguous().half()
            y = model.net(pixels).last_hidden_state
            z = torch.stack((y[:, 0], y[:, 1:].mean(1)), 1).float().cpu().numpy().reshape(4, 2, 2, 384)
        values, d, k = score(model.m, x, z)
    except (RuntimeError, ImportError, OSError, MemoryError) as exc:
        return result("unavailable", reason=type(exc).__name__)
    from view_head import observe

    view = observe(x, z, int(size[1]))
    if d > 0.20 or k < 0.30:
        if view is not None:
            return result("insufficient", native_height=int(size[1]), view_check=view)
        return result("insufficient")
    if not np.isfinite(values).all():
        return result("insufficient")
    from forest9 import evaluate

    from tempo17 import window_evidence

    temporal = evaluate(points, confidence, fps)
    from roi_runtime import LocalConsensus

    header = result(
        "ready",
        motion_scores=temporal,
        rhythm=window_evidence(points, confidence, fps) if temporal is not None else None,
        wrist_drift=wrist_drift(points, confidence) if temporal is None else None,
        scores=values.tolist(),
        labels=list(LABELS),
        distance=d,
        similarity=k,
        indices=np.linspace(0, len(points) - 1, 16).round().astype(int)[[2, 6, 10, 13]].tolist(),
        crops=8,
        native_height=int(size[1]),
    )

    try:
        if view is not None:
            header["view_check"] = view
        ensemble = LocalConsensus(Path(__file__).with_name("local_consensus.npz"), CONSENSUS_HEAD)
        return dict(
            ensemble.attach(header, x, z), consensus_head=CONSENSUS_HEAD, seconds=time.perf_counter() - start
        )
    except (MemoryError, OSError) as exc:
        # The pipeline manifest still requires authentic model bytes at startup.
        return result("unavailable", reason=type(exc).__name__)
