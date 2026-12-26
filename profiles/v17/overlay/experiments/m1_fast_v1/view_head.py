"""Local check on the same four arm/hand crop pairs as the deployed scorer."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

from cpr_agent.review_policy import VIEW_DIGEST, VIEW_IDS


@lru_cache(maxsize=1)
def _model():
    from io import BytesIO

    data = Path(__file__).with_name("view.npz").read_bytes()
    if sha256(data).hexdigest() != VIEW_DIGEST:
        raise ValueError("VIEW_MODEL_BINDING")
    with np.load(BytesIO(data), allow_pickle=False) as source:
        m = dict(source)
    m["z"] = m["z"].reshape(len(m["z"]), -1).astype(float)
    return m


def _unit(z):
    return z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-8)


def observe(x, z, height):
    """Only supply evidence for supported off-axis appearances, no camera ID input."""
    if height != 2160 or z.shape != (4, 2, 2, 384) or not np.isfinite(z).all():
        return None
    m = _model()
    z = _unit(z.astype(float))
    samples = _unit(np.stack([z.mean(0), z[:2].mean(0), z[2:].mean(0)]))
    sims = samples.reshape(3, -1) @ m["z"].T / 4
    reference = m["cam"] == 0
    # Both halves need support beyond the original frontal reference.
    peak = sims.max(axis=1)
    gap = peak - sims[:, reference].max(axis=1)
    if peak[0] < 0.78 or gap[0] < 0.03 or min(gap[1:]) < 0.01:
        return None
    pose = np.clip((x[:69] - m["mu"]) / m["sd"], -4, 4)
    distance = np.mean((m["a"] - pose) ** 2, axis=1)
    kernel = 0.8 * np.exp(5 * (sims - 1)) + 0.2 * np.exp(-distance)
    values = np.clip(kernel @ m["w"], 0, 1)
    if not np.isfinite(values).all():
        return None
    return dict(model=VIEW_DIGEST, labels=list(VIEW_IDS), scores=values.tolist(),
                support=float(peak[0]), gap=float(gap.min()))

