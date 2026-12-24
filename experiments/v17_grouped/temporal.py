"""Fixed-duration pose study. Each camera is an independent input, not a vote."""

import numpy as np
from scipy.ndimage import median_filter
from sklearn.ensemble import ExtraTreesRegressor

FRAMES = 224


def describe(p, q):
    """First 17 joints. Return posture and dynamics, never length, view or path."""
    if (
        p.shape != (FRAMES, 17, 2)
        or q.shape != (FRAMES, 17)
        or not np.isfinite(p).all()
        or not np.isfinite(q).all()
    ):
        raise ValueError("invalid trajectory")
    p = np.array(p, float, copy=True)
    t = np.arange(FRAMES)
    for j in range(17):
        keep = q[:, j] >= 0.3
        if keep.sum() >= FRAMES // 4:
            for d in range(2):
                p[:, j, d] = np.interp(t, t[keep], p[keep, j, d])
    p = median_filter(p, size=(3, 1, 1))
    sh = p[:, 5:7].mean(1)
    hip = p[:, 11:13].mean(1)
    wr = p[:, 9:11].mean(1)
    size = np.linalg.norm(sh - hip, axis=1)
    scale = np.median(size)
    if scale <= 1:
        raise ValueError("invalid body scale")
    body = (p - hip[:, None]) / scale
    angles = []
    for i, j, k in [
        (5, 7, 9),
        (6, 8, 10),
        (7, 5, 11),
        (8, 6, 12),
        (5, 11, 13),
        (6, 12, 14),
        (11, 13, 15),
        (12, 14, 16),
    ]:
        a, b = p[:, i] - p[:, j], p[:, k] - p[:, j]
        angles.append(
            (a * b).sum(1)
            / np.maximum(1, np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        )
    left = np.column_stack(angles[::2])
    right = np.column_stack(angles[1::2])
    rel = np.column_stack(
        [
            body[:, 5:].reshape(FRAMES, -1),
            (sh - wr) / scale,
            (p[:, 9] - p[:, 10]) / scale,
            size / scale,
            left,
            right,
            abs(left - right),
        ]
    )
    centered = np.column_stack([sh, wr, hip]) / scale
    centered -= np.median(centered, 0)
    signal = np.column_stack([rel, centered])
    quantiles = np.percentile(signal, [10, 50, 90], axis=0)
    shape = np.r_[quantiles[1], quantiles[2] - quantiles[0]]
    # Relative band energies, peak concentration and shared shoulder/wrist rhythm.
    signal -= signal.mean(0)
    fourier = np.fft.rfft(signal * np.hanning(FRAMES)[:, None], axis=0)
    energy = np.square(abs(fourier[1:]))
    power = energy / np.maximum(energy.sum(0), 1e-10)
    peak = power[:32].argmax(0)
    band = [
        power[i:j].sum(0) for i, j in [(0, 5), (5, 10), (10, 15), (15, 21), (21, 32)]
    ]
    drift = [np.median(abs(signal[k:] - signal[:-k]), 0) for k in (1, 4, 8, 16)]
    sync = (np.sqrt(power[:32, -6:-4] * power[:32, -4:-2])).sum(0)
    dynamics = np.concatenate([*drift, *band, peak, power.max(0), sync])
    return shape, dynamics


def scores(posture, motion, y, train, val):
    # Same estimator, seed and cut for all variants. No forced single-label decoding.
    def tree(x):
        m = ExtraTreesRegressor(
            n_estimators=256, random_state=403, n_jobs=2, max_features=0.5
        )
        m.fit(x[train], y[train].astype(float))
        return m.predict(x[val])

    shape = tree(posture)
    rhythm = tree(motion)
    return dict(posture=shape, dynamics=rhythm, combined=0.5 * (shape + rhythm))
