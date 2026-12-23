"""Additional evidence for M2. Running after the M5 readout keeps its original receipt intact."""

import time
from pathlib import Path

import numpy as np
from cpr_agent.review_policy import HEAD, LABELS, VERSION, CONSENSUS_HEAD
from local_review import TESTED_SIZES, LocalHead, patches, score
from sparse_head import features


def collect(video, points, confidence, fps=None):
    import cv2
    import torch

    start = time.perf_counter()
    root = Path(__file__).resolve().parents[2]

    def result(status, **data):
        return dict(version=VERSION, head=HEAD, status=status, seconds=time.perf_counter() - start, **data)

    if len(points) < 16 or not torch.cuda.is_available():
        return result("unsupported")
    # Use native pixel coordinates only for evaluated capture sizes.
    cap = cv2.VideoCapture(str(video))
    try:
        size = (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if size not in TESTED_SIZES:
            return result("unsupported")
    finally:
        cap.release()
    try:
        x = features(points, confidence)
        if x is None:
            return result("insufficient")
        frames = patches(video, points)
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
    if not np.isfinite(values).all() or d > 0.20 or k < 0.30:
        return result("insufficient")
    from forest9 import evaluate

    temporal = evaluate(points, confidence, fps)
    from roi_runtime import LocalConsensus

    header = result(
        "ready",
        motion_scores=temporal,
        scores=values.tolist(),
        labels=list(LABELS),
        distance=d,
        similarity=k,
        indices=np.linspace(0, len(points) - 1, 16).round().astype(int)[[2, 6, 10, 13]].tolist(),
        crops=8,
        native_height=int(size[1]),
    )

    try:
        ensemble = LocalConsensus(Path(__file__).with_name("local_consensus.npz"), CONSENSUS_HEAD)
        return dict(
            ensemble.attach(header, x, z), consensus_head=CONSENSUS_HEAD, seconds=time.perf_counter() - start
        )
    except (MemoryError, OSError) as exc:
        # The pipeline manifest still requires authentic model bytes at startup.
        return result("unavailable", reason=type(exc).__name__)
