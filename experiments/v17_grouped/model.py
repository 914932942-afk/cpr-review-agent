"""M1 development head. Inputs contain pose features and per-crop embeddings only."""

import numpy as np

LABELS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13)
CUT = 0.45
PAIR = (1, 2)  # positions 6 and 10 in the 16-frame pose sequence
WEIGHTS = (0.35 * 0.7, 0.35 * 0.3, 0.65 * 0.3, 0.65 * 0.7)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def validate(x, z):
    if (
        x.ndim != 2
        or x.shape[1] != 219
        or z.ndim != 5
        or z.shape[0] != len(x)
        or z.shape[1] not in (2, 4)
        or z.shape[2:] != (2, 2, 384)
        or not np.isfinite(x).all()
        or not np.isfinite(z).all()
    ):
        raise ValueError("invalid input")


def pose_scale(x):
    return np.median(x, 0), np.maximum(
        np.percentile(x, 75, 0) - np.percentile(x, 25, 0), 0.025
    )


def blocks(x, z, center, spread):
    validate(x, z)
    p = np.clip((x - center) / spread, -4, 4)
    rgb = unit(unit(z.astype(float)).mean(1))
    return [
        p[:, :69],
        p[:, 69:],
        rgb[:, 0].reshape(len(x), -1),
        rgb[:, 1].reshape(len(x), -1),
    ]


def fit(x, z, y):
    if z.shape[1] != 4 or y.shape != (len(x), 11) or not np.isin(y, [0, 1]).all():
        raise ValueError("invalid training data")
    center, spread = pose_scale(x)
    data = blocks(x, z, center, spread)
    offset = np.concatenate([b.mean(0) for b in data])
    scales = []
    for w, b in zip(WEIGHTS, data):
        variance = np.sum(np.square(b - b.mean(0))) / len(x)
        if variance < 1e-12:
            raise ValueError("degenerate training block")
        scales.extend([np.sqrt(w / variance)] * b.shape[1])
    scales = np.asarray(scales)
    t = (np.column_stack(data) - offset) * scales
    coef = np.linalg.solve(t @ t.T + 1 + 0.01 * np.eye(len(x)), y.astype(float))
    matrix = (t.T @ coef) * scales[:, None]
    return dict(
        center=center, spread=spread, matrix=matrix, bias=coef.sum(0) - offset @ matrix
    )


def forward(model, x, z):
    b = blocks(x, z, model["center"], model["spread"])
    scores = np.column_stack(b) @ model["matrix"] + model["bias"]
    if scores.shape != (len(x), 11) or not np.isfinite(scores).all():
        raise ValueError("invalid scores")
    return scores


def joint(x, z, y, q, r):
    """Refit V16 joint-kernel formula on exactly the same training rows."""
    validate(x, z)
    validate(q, r)
    n = len(x)
    center, spread = pose_scale(x)
    p = np.clip((np.vstack([x, q]) - center) / spread, -4, 4)
    v = unit(np.concatenate([z, r]).astype(float)).reshape(len(p), 4, 4, 384)

    def rbf(a):
        s = np.sum(a * a, axis=1)
        return np.exp(-0.5 * (s[:, None] + s[None, :n] - 2 * a @ a[:n].T) / a.shape[1])

    def distance(a):
        return np.stack([1 - b @ b[:n].T for b in unit(a).transpose(1, 0, 2)])

    d = distance(v.mean(1))
    dt = distance(v.std(1))
    k = (
        0.154 * rbf(p[:, :69])
        + 0.066 * rbf(p[:, 69:])
        + 0.44 * np.exp(-2 * d.mean(0))
        + 0.13 * np.exp(-2 * d[:2].mean(0))
        + 0.16 * np.exp(-2 * d[2:].mean(0))
        + 0.05 * np.exp(-1.5 * dt.mean(0))
    )
    return k[n:] @ np.linalg.solve(k[:n] + 0.01 * np.eye(n), y.astype(float))
