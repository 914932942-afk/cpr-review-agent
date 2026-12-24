"""Angle and distance summaries invariant to image translation, scale and in-plane rotation."""

import numpy as np
from scipy.ndimage import median_filter
from sklearn.ensemble import ExtraTreesRegressor


def invariants(points):
    p = median_filter(points.astype(float), size=(3, 1, 1))
    hip = p[:, 11:13].mean(1)
    shoulder = p[:, 5:7].mean(1)
    wrist = p[:, 9:11].mean(1)
    scale = np.median(np.linalg.norm(shoulder - hip, axis=1))
    if scale <= 1 or not np.isfinite(p).all():
        raise ValueError("invalid skeleton")
    v = (p - hip[:, None]) / scale
    left = v[:, [5, 7, 9, 11, 13, 15]]
    right = v[:, [6, 8, 10, 12, 14, 16]]
    dist = lambda u: np.linalg.norm(u, axis=-1)
    i, j = np.triu_indices(6, k=1)
    a = dist(left[:, i] - left[:, j])
    b = dist(right[:, i] - right[:, j])
    torso = (shoulder - hip) / scale
    reach = (wrist - shoulder) / scale
    geom = np.column_stack(
        [
            dist(left - right),
            np.minimum(a, b),
            np.maximum(a, b),
            dist(reach),
            dist(reach + torso),
            (reach * torso).sum(1),
        ]
    )
    lo, mid, hi = np.percentile(geom, [10, 50, 90], axis=0)
    # Detrend slow body drift. The bin index has meaning only at consistent frame rates.
    trace = np.column_stack([shoulder - hip, shoulder - wrist, hip, wrist]) / scale
    trace -= trace.mean(0)
    spectrum = abs(np.fft.rfft(trace * np.hanning(len(p))[:, None], axis=0)) ** 2
    freq = spectrum[3:33].reshape(30, 4, 2).sum(2)
    freq /= np.maximum(freq.sum(0), 1e-10)
    return np.r_[mid, hi - lo], np.r_[freq.argmax(0), freq.max(0), freq.ravel()]


def branches(x, g, f, y, tr, val):
    def tree(a, target):
        m = ExtraTreesRegressor(
            n_estimators=128, max_features=0.5, random_state=403, n_jobs=2
        )
        return m.fit(a[tr], target[tr].astype(float)).predict(a[val])

    base = tree(x, y)
    spatial = tree(np.column_stack([x, g]), y)
    expert = spatial.copy()
    expert[:, 9] = tree(f, y[:, 9])  # slow frequency is the tenth supported column
    tempo = base.copy()
    tempo[:, 9] = expert[:, 9]
    return dict(posture=base, geometry=spatial, specialist=expert, tempo_only=tempo)
