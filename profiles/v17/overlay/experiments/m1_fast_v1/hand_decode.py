"""Hand-only integral regression for the 16 anchor frames of a Halpe68 stream."""
import numpy as np
from scipy.special import expit


def integral(logits, boxes):
    """Soft spatial expectation for hand logits. Body peaks keep their original decoder."""
    boxes = np.asarray(boxes, dtype=np.float64)
    if logits.shape != (len(boxes), 42, 64, 48) or not np.isfinite(logits).all():
        raise ValueError("Invalid Halpe68 hand channels")
    if boxes.shape != (len(boxes), 4) or not np.isfinite(boxes).all() or (boxes[:, 2:] <= boxes[:, :2]).any():
        raise ValueError("Invalid hand reference boxes")
    mass = expit(logits)
    x = mass.sum(axis=2) @ np.arange(48) / 48
    y = mass.sum(axis=3) @ np.arange(64) / 64
    xy = np.stack([x, y], axis=2) / np.maximum(mass.sum(axis=(2, 3))[:, :, None], 1e-12)
    xy = xy * (boxes[:, None, 2:] - boxes[:, None, :2]) + boxes[:, None, :2]
    return np.dstack([xy, mass.max(axis=(2, 3))])


def paired_hands(pose, primary, flipped, boxes):
    """Only use landmarks supported by both views and the same-side body wrist."""
    boxes = np.asarray(boxes)
    width = (boxes[:, 2] - boxes[:, 0])[:, None, None]
    normal = primary.reshape(-1, 2, 21, 3)
    other = flipped.reshape(-1, 2, 21, 3)[:, ::-1].copy()
    other[..., 0] = (boxes[:, 0] + boxes[:, 2])[:, None, None] - width / 192 - other[..., 0]
    result = (normal + other) * 0.5
    result[..., 2] = np.minimum(normal[..., 2], other[..., 2])
    agree = np.linalg.norm(normal[..., :2] - other[..., :2], axis=-1) <= 0.02 * width
    wrist = pose[:, 9:11, None, :]
    dist = np.linalg.norm(result[..., :2] - wrist[..., :2], axis=-1)
    near = (dist[:, :, :1] < 0.065 * width) & (dist < 0.22 * width) & (wrist[..., 2] >= 0.2)
    keep = agree & near & (result[..., 2] >= 0.15)
    return np.where(keep[..., None], result, 0).reshape(-1, 42, 3)


def update_shape(extra, sampled, hands, audit):
    """Keep the frozen body-relative coordinates and spectra, update only shape and distance."""
    from descriptor import hand_features

    if hands.shape != (len(sampled), 42, 3) or not np.isfinite(hands).all():
        raise ValueError("Mismatched anchor hands")
    refined = sampled.copy()
    refined[:, 26:] = hands
    shape, quality = hand_features(refined[:, :, :2], refined[:, :, 2])
    # 408 relative coordinates | 200 finger shape | 24 inter-hand distances | 94 spectrum
    extra[408:632] = shape[408:632]
    audit.update(
        hand_decoder="halpe68-paired-integral-shape-v1",
        legacy_position_fraction=audit["hand_visible_fraction"],
        hand_visible_fraction=quality["hand_visible_fraction"],
        hand_points_accepted=int((hands[:, :, 2] >= 0.15).sum()),
        hand_points_total=int(len(hands) * 42),
        hand_shape_nonzero=int(np.count_nonzero(shape[408:])),
    )
