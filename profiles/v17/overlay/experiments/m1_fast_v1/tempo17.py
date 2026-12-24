"""Class 11 corroboration. Fixed-rate windows with no clip identifier or duration feature."""

import hashlib
from pathlib import Path

import numpy as np

from forest9 import predict
from motion_v9 import motion

SHA256 = "08508baeb2120d98b25cac0b40d38adbcf1c878ae1eba1fd06c47a7729f8ac44"
WINDOW = 224


def window_evidence(points, confidence, fps):
    if fps is None or not 24.99 <= fps <= 25.01:
        return None
    p, q = np.asarray(points), np.asarray(confidence)
    if (p.ndim != 3 or p.shape[1:] != (17, 2) or q.shape != p.shape[:2]
            or len(p) < 2 * WINDOW or not np.isfinite(p).all() or not np.isfinite(q).all()):
        return None
    model = Path(__file__).with_name("motion340.npz")
    if hashlib.sha256(model.read_bytes()).hexdigest() != SHA256:
        raise ValueError("RHYTHM_MODEL_BINDING")
    with np.load(model, allow_pickle=False) as f:
        weights = dict(f)
    out = []
    for i in (0, (len(p) - WINDOW) // 2, len(p) - WINDOW):
        v = motion(p[i:i + WINDOW], q[i:i + WINDOW])
        if v is None or v.shape != (340,) or not np.isfinite(v).all():
            return None
        out.append(float(predict(weights, v.astype(np.float32))[0]))
    return out
