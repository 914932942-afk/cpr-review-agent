"""Vectorized M1 v3. Derived from the pinned v3 stabilizer.

High-confidence motion and long missing intervals are preserved. This algorithm
does not estimate physical depth/BPM or treat repaired points as observations.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

ANGLES = ((5, 7, 9), (6, 8, 10), (11, 13, 15), (12, 14, 16), (7, 5, 11), (8, 6, 12), (5, 11, 13), (6, 12, 14))
PAIRS = ((9, 10), (7, 8), (5, 6), (11, 12), (9, 11), (10, 12), (9, 13), (10, 14))


@dataclass(frozen=True)
class Config:
    visible: float = 0.2
    anchor_confidence: float = 0.45
    max_gap: int = 5
    max_gap_speed: float = 0.08  # torso lengths per original frame, not physical velocity
    residual_floor: float = 0.08
    relative_confidence: float = 0.5
    correction_strength: float = 1.0
    legacy_gap_compatibility: bool = True
    statistics_mix: float = 0
    burst_enabled: bool = True
    max_burst: int = 4
    burst_residual: float = 0.08
    anchor_velocity_difference: float = 0.06
    offset_deviation: float = 0.03


def repair_bursts(points, confidence, scale, config):
    """Correct short observed tracking jumps; never create anchors or repair long intervals."""
    repaired = points.copy()
    changed = np.zeros_like(confidence, dtype=bool)
    rejected_motion = 0
    weak = (confidence >= config.visible) & (confidence < config.anchor_confidence)
    edges = np.diff(weak.T.astype(np.int8), axis=1, prepend=0, append=0)
    joint, starts = np.nonzero(edges == 1)
    ends = np.nonzero(edges == -1)[1]
    mask = (
        (ends - starts >= 2) & (ends - starts <= config.max_burst) & (starts >= 3) & (ends + 2 < len(points))
    )
    j, s, e = joint[mask], starts[mask], ends[mask]
    ok = (
        np.minimum.reduce(
            [confidence[s - 2, j], confidence[s - 1, j], confidence[e, j], confidence[e + 1, j]]
        )
        >= config.anchor_confidence
    )
    j, s, e = j[ok], s[ok], e[ok]
    diff = (points[s - 1, j] - points[s - 2, j]) - (points[e + 1, j] - points[e, j])
    ok = (np.linalg.norm(diff, axis=1) / scale <= config.anchor_velocity_difference) & (
        np.linalg.norm(points[e, j] - points[s - 1, j], axis=1) / scale / (e - s + 1) <= config.max_gap_speed
    )
    rejected_motion = int((~ok).sum())
    for joint, start, end in zip(j[ok], s[ok], e[ok]):
        ratio = np.arange(1, end - start + 1) / (end - start + 1)
        proposed = (1 - ratio[:, None]) * points[start - 1, joint] + ratio[:, None] * points[end, joint]
        distance = np.linalg.norm(points[start:end, joint] - proposed, axis=1)
        residual_vectors = points[start:end, joint] - proposed
        deviation = np.linalg.norm(residual_vectors - np.median(residual_vectors, axis=0), axis=1).max()
        # A translated tracker burst has a common offset and two abrupt boundaries.
        # Curved/partial true movement is left alone instead of being straightened.
        if (distance <= config.burst_residual * scale).any() or deviation > config.offset_deviation * scale:
            continue
        mask = distance > config.burst_residual * scale
        repaired[start:end, joint][mask] = proposed[mask]
        changed[start:end, joint] = mask
    return repaired, changed, rejected_motion


def _scale(points, confidence, threshold):
    hip, shoulder = points[:, [11, 12]].mean(1), points[:, [5, 6]].mean(1)
    size = np.linalg.norm(hip - shoulder, axis=1)
    mask = (confidence[:, [5, 6, 11, 12]] >= threshold).all(1) & (size > 1e-6)
    if mask.sum() >= 8:
        return float(np.median(size[mask]))
    size = np.linalg.norm(points[:, 5] - points[:, 6], axis=1)
    mask = (confidence[:, [5, 6]] >= threshold).all(1) & (size > 1e-6)
    return float(np.median(size[mask])) if mask.sum() >= 8 else None


def stabilize(points, confidence, config=Config()):
    p, q = np.asarray(points, float).copy(), np.asarray(confidence, float).copy()
    if (
        p.ndim != 3
        or p.shape[1:] != (17, 2)
        or q.shape != p.shape[:2]
        or len(p) < 8
        or not np.isfinite(p).all()
        or not np.isfinite(q).all()
        or (q < 0).any()
        or (q > 1).any()
    ):
        raise ValueError("Expected finite original-time COCO17 coordinates and confidence in [0,1]")
    observed = q >= config.visible
    scale = _scale(p, q, config.anchor_confidence)
    corrected, reconstructed = np.zeros_like(observed), np.zeros_like(observed)
    burst_corrected = np.zeros_like(observed)
    burst_motion_rejections = 0
    if scale is not None:
        if config.burst_enabled:
            p, burst_corrected, burst_motion_rejections = repair_bursts(p, q, scale, config)
        offsets = np.asarray([-2, -1, 1, 2])
        # Necessary upper bound on the centre confidence, since all flank weights <= 1.
        ci, cj = np.nonzero(observed & (q < config.relative_confidence))
        lookup = ci[:, None] + offsets
        valid = (lookup >= 0) & (lookup < len(p))
        index = lookup.clip(0, len(p) - 1)
        scores = np.where(valid, q[index, cj[:, None]], 0)
        values = p[index, cj[:, None]][:, None, :, :]
        weights = (np.where(scores >= config.anchor_confidence, scores**2, 0) * np.exp(-(offsets**2) / 8))[
            :, None, :
        ]
        sw, st, stt = weights.sum(2), (weights * offsets).sum(2), (weights * offsets**2).sum(2)
        sy, sty = (
            (weights[..., None] * values).sum(2),
            (weights[..., None] * values * offsets[None, None, :, None]).sum(2),
        )
        determinant = sw * stt - st**2
        prediction = (stt[..., None] * sy - st[..., None] * sty) / np.maximum(determinant[..., None], 1e-12)
        slope = (sw[..., None] * sty - st[..., None] * sy) / np.maximum(determinant[..., None], 1e-12)
        residual = np.linalg.norm(
            values - prediction[:, :, None] - slope[:, :, None] * offsets[None, None, :, None], axis=3
        )
        residual[weights <= 0] = np.nan
        # A local line protects coherent periodic motion; only isolated weaker-confidence points move.
        ordered = np.sort(np.where(np.isfinite(residual), residual, np.inf), axis=2)
        count = (weights > 0).sum(2)
        middle = np.maximum((count - 1) // 2, 0)[..., None]
        mad = np.take_along_axis(ordered, middle, axis=2)[..., 0]
        limit = np.maximum(config.residual_floor * scale, 3 * mad)
        flank = np.minimum(np.max(weights[:, :, :2], axis=2), np.max(weights[:, :, 2:], axis=2))
        selected = (
            observed[ci, cj, None]
            & (count >= 3)
            & (determinant > 1e-9)
            & (q[ci, cj, None] < config.relative_confidence * np.sqrt(flank))
            & (np.linalg.norm(p[ci, cj, None] - prediction, axis=2) > limit)
        )
        corrected[ci, cj] = selected[:, 0]
        p[corrected] = (1 - config.correction_strength) * p[
            corrected
        ] + config.correction_strength * prediction[selected]
        # Expand only internal short gaps. Flanking observations stay immutable.
        jj, ff = np.nonzero(observed.T)
        width = np.diff(ff)
        valid = (jj[1:] == jj[:-1]) & (width > 1) & (width <= config.max_gap + 1)
        L, R, J = ff[:-1][valid], ff[1:][valid], jj[:-1][valid]
        if not config.legacy_gap_compatibility:
            ok = (np.minimum(q[L, J], q[R, J]) >= config.anchor_confidence) & (
                np.linalg.norm(p[R, J] - p[L, J], axis=1) / scale / (R - L) <= config.max_gap_speed
            )
            L, R, J = L[ok], R[ok], J[ok]
        ix, step = np.nonzero(np.arange(1, config.max_gap + 1) < (R - L)[:, None])
        t, j = L[ix] + step + 1, J[ix]
        ratio = ((step + 1) / (R[ix] - L[ix]))[:, None]
        p[t, j] = (1 - ratio) * p[L[ix], j] + ratio * p[R[ix], j]
        q[t, j] = np.minimum(q[L[ix], j], q[R[ix], j]) * 0.5
        reconstructed[t, j] = True
    supported = observed | reconstructed
    p[~supported] = np.nan
    audit = {
        "schema": "cpr-m1-stability-v3",
        "implementation_revision": "m1-vector-v3",
        "config": asdict(config),
        "frames": len(p),
        "reference_available": scale is not None,
        "original_observed_points": int(observed.sum()),
        "isolated_points_corrected": int(corrected.sum()),
        "short_burst_points_corrected": int(burst_corrected.sum()),
        "burst_motion_rejections": int(burst_motion_rejections),
        "burst_rule": "2..4 weak observed frames; unchanged trusted anchors and bidirectional continuity",
        "short_gap_points_reconstructed": int(reconstructed.sum()),
        "unavailable_points_preserved": int((~supported).sum()),
        "reconstructed_points_are_observations": False,
        "time_basis": "original frame ordinal",
    }
    return p, q, supported, audit


def _stats(values, weights, mix):
    values = np.asarray(values).reshape(len(values), -1)
    weights = np.broadcast_to(weights, values.shape)
    if mix == 0:
        available = np.isfinite(values) & (weights > 0)
        complete = available.all(0)
        result = np.zeros((values.shape[1], 4), dtype=float)
        if complete.any():
            dense = values[:, complete]
            quantiles = np.percentile(dense, [10, 90], axis=0)
            result[complete] = np.stack([dense.mean(0), dense.std(0), *quantiles], axis=1)
        for column in np.flatnonzero(~complete):
            subset = values[available[:, column], column]
            if len(subset):
                result[column] = [subset.mean(), subset.std(), *np.percentile(subset, [10, 90])]
        return result.ravel()
    result = []
    for column, w in zip(values.T, weights.T):
        good = np.isfinite(column) & (w > 0)
        a, w = column[good], w[good]
        if not len(a):
            result.extend([0.0] * 4)
            continue
        ordinary = np.r_[a.mean(), a.std(), np.percentile(a, [10, 90])]
        if mix and np.ptp(w) > 1e-12:
            mean = np.average(a, weights=w)
            order = np.argsort(a, kind="stable")
            cumulative = np.cumsum(w[order]) - 0.5 * w[order]
            cumulative = (cumulative - cumulative[0]) / max(cumulative[-1] - cumulative[0], 1e-12)
            weighted = np.r_[
                mean,
                np.sqrt(np.average((a - mean) ** 2, weights=w)),
                np.interp([0.1, 0.9], cumulative, a[order]),
            ]
            ordinary = (1 - mix) * ordinary + mix * weighted
        result.extend(ordinary)
    return np.asarray(result)


def features(points, confidence, config=Config()):
    p, q, supported, audit = stabilize(points, confidence, config)
    hip, shoulder = p[:, [11, 12]].mean(1), p[:, [5, 6]].mean(1)
    use_hip = np.isfinite(hip).all(1).sum() >= 8
    origin = hip if use_hip else shoulder
    sizes = np.linalg.norm(hip - shoulder, axis=1)
    valid = sizes[np.isfinite(sizes) & (sizes > 1e-6)]
    if len(valid) < 8:
        sizes = np.linalg.norm(p[:, 5] - p[:, 6], axis=1)
        valid = sizes[np.isfinite(sizes) & (sizes > 1e-6)]
    if not len(valid) or np.isfinite(origin).all(1).sum() < 8:
        audit["geometry_available"] = False
        return np.zeros(271, np.float32), np.zeros(176, np.float32), audit
    scale = float(np.median(valid))
    normalized = (p - origin[:, None]) / scale
    mix = config.statistics_mix
    reliability = np.where(supported, np.maximum(q, 0.001), 0)
    xyw = np.repeat(reliability[:, :, None], 2, axis=2).reshape(len(p), -1)
    values = list(_stats(normalized.reshape(len(p), -1), xyw, mix))
    velocity = np.diff(normalized, axis=0).reshape(len(p) - 1, -1)
    vw = np.minimum(xyw[:-1], xyw[1:])
    for column, w in zip(velocity.T, vw.T):
        good = np.isfinite(column) & (w > 0)
        a, w = column[good], w[good]
        if not len(a):
            values.extend([0.0, 0.0])
            continue
        if mix == 0:
            values.extend([np.abs(a).mean(), a.std()])
        else:
            values.extend(
                [
                    (1 - mix) * np.abs(a).mean() + mix * np.average(np.abs(a), weights=w),
                    (1 - mix) * a.std()
                    + mix * np.sqrt(np.average((a - np.average(a, weights=w)) ** 2, weights=w)),
                ]
            )
    angles, aw = [], []
    for a, b, c in ANGLES:
        u, v = normalized[:, a] - normalized[:, b], normalized[:, c] - normalized[:, b]
        denominator = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
        value = (u * v).sum(1) / np.maximum(denominator, 1e-8)
        value[(denominator < 1e-8) | ~np.isfinite(denominator)] = np.nan
        angles.append(np.clip(value, -1, 1))
        aw.append(reliability[:, [a, b, c]].min(1))
    values.extend(_stats(np.stack(angles, 1), np.stack(aw, 1), mix))
    distances = np.stack([np.linalg.norm(normalized[:, a] - normalized[:, b], axis=1) for a, b in PAIRS], 1)
    values.extend(_stats(distances, np.stack([reliability[:, [a, b]].min(1) for a, b in PAIRS], 1), mix))
    values.extend([1.0, float(use_hip), float(not use_hip)])
    geometry = np.asarray(values, np.float32)
    tilt, tw = [], []
    for a, b in [(5, 9), (6, 10), (5, 7), (6, 8), (7, 9), (8, 10)]:
        vector = p[:, b] - p[:, a]
        length = np.linalg.norm(vector, axis=1)
        value = np.abs(vector[:, 0]) / np.maximum(length, 1e-6)
        value[length < 1e-6] = np.nan
        tilt.append(value)
        tw.append(reliability[:, [a, b]].min(1))
    # Clip-constant centering preserves vertical hip motion, matching the baseline convention.
    medians = np.array(
        [
            np.median(p[np.isfinite(p[:, j, 1]), j, 1]) if np.isfinite(p[:, j, 1]).any() else 0
            for j in range(17)
        ]
    )
    centered = (p[:, :, 1] - medians) / scale
    pairs = [(13, 11), (14, 12), (15, 11), (16, 12)]
    relative = np.stack([(p[:, a, 1] - p[:, b, 1]) / scale for a, b in pairs], 1)
    motion = np.r_[
        _stats(np.stack(tilt, 1), np.stack(tw, 1), mix),
        _stats(centered, reliability, mix),
        _stats(relative, np.stack([reliability[:, [a, b]].min(1) for a, b in pairs], 1), mix),
        _stats(np.abs(np.diff(centered, axis=0)), np.minimum(reliability[:-1], reliability[1:]), mix),
    ].astype(np.float32)
    if (
        geometry.shape != (271,)
        or motion.shape != (176,)
        or not np.isfinite(geometry).all()
        or not np.isfinite(motion).all()
    ):
        raise ValueError("M1 derived-feature contract failed")
    audit.update(
        geometry_available=True,
        torso_scale_pixels=scale,
        modified_components=["COCO17 geometry271", "mechanics176"],
        unchanged_components=[
            "PoseC3D512",
            "sparse hand632",
            "spectrum94",
            "classification weights and thresholds",
        ],
    )
    return geometry, motion, audit
