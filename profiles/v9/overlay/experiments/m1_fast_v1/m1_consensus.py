"""M1-only second opinion for Jump pressing, based on geometry and motion spectra."""

import numpy as np


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def score(x, state, prefix):
    def get(field):
        return state[prefix + "_" + field]

    z = np.clip((x - get("mu")) / get("sd"), -5, 5).astype(np.float32)
    pos = np.broadcast_to(get("roots"), (len(x), len(get("roots")))).copy()
    rows = np.arange(len(x))[:, None]
    f, cut, left, right, values = map(get, ["feature", "cut", "left", "right", "leaf"])
    for _ in range(int(get("depth")) + 1):
        active = f[pos] >= 0
        if not active.any():
            return values[pos].mean(1)
        pos = np.where(
            active, np.where(z[rows, np.maximum(f[pos], 0)] <= cut[pos], left[pos], right[pos]), pos
        )
    raise ValueError("M1_TREE_DEPTH_INVALID")


def decide(features, before, state):
    x = np.asarray(features)
    if x.shape != (len(before["eligible"]), 1509) or not np.isfinite(x).all():
        raise ValueError("M1_FEATURE_LAYOUT_INVALID")
    original = before["eligible"][:, 5]
    if original.dtype != bool or not np.allclose(before["thresholds"][:, 5], 0.35):
        raise ValueError("M1_OPERATING_POINT_MISMATCH")
    result = {k: v.copy() for k, v in before.items()}
    active = np.flatnonzero(original)
    if not len(active):
        return result, []
    g = score(x[active, 512:783], state, "g")
    s = score(x[active, 1415:1509], state, "s")
    ok = np.any(x[active, 512:783] != 0, axis=1) & np.any(x[active, 1415:1509] != 0, axis=1)
    veto = ok & (np.maximum(g, s) < 0.25)
    result["eligible"][active[veto], 5] = False
    # The independent count estimator can assign a zero budget to a supported event.
    rescue = ok & (np.minimum(g, s) >= 0.5) & (before["predicted_count"][active] == 0)
    result["predicted_count"][active[rescue]] = 1
    audit = [
        dict(
            row=int(i),
            geometry=float(a),
            spectrum=float(b),
            available=bool(c),
            veto=bool(d),
            count_before=int(before["predicted_count"][i]),
            count_after=int(result["predicted_count"][i]),
        )
        for i, a, b, c, d in zip(active, g, s, ok, veto)
    ]
    return result, audit
