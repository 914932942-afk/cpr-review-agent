"""Single-camera track association, actor selection and short-gap box reconstruction."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def pair_cost(a, b):
    x, y = a[:4], b[:4]
    area = np.maximum(0, np.minimum(x[2:], y[2:]) - np.maximum(x[:2], y[:2])).prod()
    iou = area / max(1.0, np.prod(x[2:] - x[:2]) + np.prod(y[2:] - y[:2]) - area)
    if iou < 0.20:
        return 2.0
    p, q = a[5:].reshape(17, 3), b[5:].reshape(17, 3)
    good = (p[:, 2] > 0.5) & (q[:, 2] > 0.5)
    if good.sum() < 4:
        return 1 - iou
    d = np.median(np.linalg.norm(p[good, :2] - q[good, :2], axis=1)) / max(1.0, np.linalg.norm(x[2:] - x[:2]))
    if d > 0.35:
        return 2.0
    return 0.65 * (1 - iou) + 0.35 * min(1.0, d / 0.2)


class Tracker:
    def __init__(self, maxgap=2):
        self.rows = []
        self.maxgap = maxgap
        self.t = -1

    def push(self, frame):
        self.t += 1
        live = [track for track in self.rows if self.t - track[-1][0] <= self.maxgap]
        for strong in [True, False]:
            det = [p for p in frame if p[4] >= 0.12 and (p[4] >= 0.25) == strong]
            used = set()
            if live and det:
                cost = np.array([[pair_cost(t[-1][1], d) for d in det] for t in live])
                for i, j in zip(*linear_sum_assignment(cost)):
                    if cost[i, j] < (0.81 if strong else 0.48):
                        live[i].append((self.t, det[j]))
                        used.add(j)
                live = [t for t in live if t[-1][0] != self.t]
            if strong:
                self.rows.extend([[(self.t, d)] for j, d in enumerate(det) if j not in used])

    def choose(self):
        rated = []
        for i, tr in enumerate(self.rows):
            if len(tr) < max(3, 0.8 * (self.t + 1)):
                continue
            ts = np.array([t for t, d in tr])
            stack = np.stack([d for t, d in tr])
            box = stack[:, :4]
            pts = stack[:, 5:].reshape(-1, 17, 3)
            scale = max(1.0, np.median(np.linalg.norm(box[:, 2:] - box[:, :2], axis=1)))
            # Robust torso movement, downweight horizontal reclining tracks.
            sub = pts[:, [0, 5, 6, 11, 12]]
            ok = sub[:, :, 2] > 0.5
            good = ok[1:] & ok[:-1] & (np.diff(ts)[:, None] == 1)
            if good.sum() < len(ts):
                continue
            movement = np.linalg.norm(np.diff(sub[:, :, :2], axis=0), axis=2)[good]
            activity = float(np.median(movement) / scale)
            height = (box[:, 3] - box[:, 1]) / np.maximum(1, box[:, 2] - box[:, 0])
            torso = (sub[:, 3:, 1].mean(1) - sub[:, 1:3, 1].mean(1)) / scale
            valid = ok[:, 1:3].any(1) & ok[:, 3:].any(1)
            upright = np.median(torso[valid]) if valid.any() else 0
            vertical = np.clip(upright / 0.18, 0, 1)
            arms = pts[:, [9, 10], :]
            both = (arms[:, :, 2] > 0.35) & (pts[:, 5:7, 2] > 0.35)
            gap = (arms[:, :, 1] - pts[:, 5:7, 1])[both] / scale
            reach = float(np.median(gap)) if len(gap) >= len(pts) * 0.5 else 0.0
            score = activity * (
                0.45
                + 0.20 * vertical
                + 0.20 * np.clip(np.median(height), 0, 1)
                + 0.15 * np.clip(reach / 0.25, 0, 1)
            )
            rated.append((float(score), i, len(tr) / (self.t + 1), float(upright), float(activity), reach))
        rated.sort(reverse=True)
        if not rated or rated[0][0] <= 0:
            raise ValueError("No reliable moving track")
        if len(rated) > 1 and rated[0][0] < 1.2 * rated[1][0]:
            raise ValueError("Ambiguous student")
        best = rated[0]
        if best[3] < 0.02 and best[5] < 0.15:
            raise ValueError("Student posture not verifiable")
        return self.rows[best[1]], dict(track_id=best[1], coverage=best[2], ranking=rated)


def locate(rows, n, step=4, smooth=False):
    tr = Tracker(maxgap=max(2, 5 // step))
    for f in rows:
        tr.push(f)
    track, audit = tr.choose()
    t = np.array([a[0] * step for a in track])
    box = np.array([a[1][:4] for a in track])
    if t[0] > step or n - 1 - t[-1] >= 2 * step:
        raise ValueError("Unobserved clip boundary")
    rect = np.stack([np.interp(np.arange(n), t, col) for col in box.T], axis=1)
    if smooth:
        from scipy.ndimage import gaussian_filter1d

        rect = gaussian_filter1d(rect, 2, axis=0, mode="nearest")
    return rect.astype(np.float32), audit
