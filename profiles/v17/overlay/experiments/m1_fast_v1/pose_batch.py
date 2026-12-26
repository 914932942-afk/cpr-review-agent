"""Batched Halpe68 pose from original pixels. Decode body and sparse hands together."""

import cv2
import numpy as np
import torch


def crop(frame, box, refiner):
    x, y, r, b = box
    c, s = refiner.bbox._box_to_center_scale(x, y, r - x, b - y, 0.75)
    a = refiner.transforms.get_affine_transform(c, s, 0, [192, 256])
    im = cv2.warpAffine(frame, a, (192, 256), flags=cv2.INTER_LINEAR)
    return im[:, :, ::-1].copy(), refiner.bbox._center_scale_to_box(c, s)


def decode(h, boxes):
    if h.shape[1:] != (68, 64, 48) or not np.isfinite(h).all():
        raise ValueError("Invalid pose heatmaps")
    b = len(h)
    flat = h.reshape(b * 68, 64, 48)
    maxima = flat.reshape(len(flat), -1).argmax(1)
    y, x = np.divmod(maxima, 48)
    k = np.arange(len(x))
    prob = flat[k, y, x]
    xy = np.stack([x, y], 1).astype("float32")
    xy[prob <= 0] = 0
    j = k[(x > 1) & (x < 47) & (y > 1) & (y < 63) & (prob > 0)]
    a = x[j]
    c = y[j]
    xy[j, 0] += 0.25 * np.sign(flat[j, c, a + 1] - flat[j, c, a - 1])
    xy[j, 1] += 0.25 * np.sign(flat[j, c + 1, a] - flat[j, c - 1, a])
    rect = np.asarray(boxes, dtype=float)
    xy = xy.reshape(b, 68, 2) * (rect[:, 2] - rect[:, 0])[:, None, None] / 48 + rect[:, None, :2]
    return np.concatenate([xy, prob.reshape(b, 68, 1).clip(0, 1)], axis=2).astype("float32")


@torch.inference_mode()
def infer(refiner, images, boxes, *, hand_indices=(), hand_out=None):
    t = torch.as_tensor(np.array(images), device="cuda").permute(0, 3, 1, 2).contiguous().float()
    t = t / 255.0 - t.new_tensor([0.406, 0.457, 0.480])[None, :, None, None]
    maps = refiner.model(t).cpu().numpy()
    poses = decode(maps, boxes)
    if hand_out is not None and len(hand_indices):
        from hand_decode import integral

        hand_out.append(integral(maps[hand_indices, 26:], np.asarray(boxes)[hand_indices]))
    return poses
