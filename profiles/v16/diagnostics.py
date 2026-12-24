"""Recompute the V16 offline diagnostics without videos, model weights or API keys."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent


def measure(p, y):
    bins = np.minimum((p * 10).astype(int), 9)
    residual = p - y
    ece = sum(abs(residual[bins == i].sum()) for i in range(10)) / residual.size
    return round(float(ece), 6), round(float(np.mean(residual**2)), 6)


def calibrate(rows):
    p = np.clip(np.array([r["p"] for r in rows]), 1e-6, 1 - 1e-6)
    raw = np.array([r["threshold"] for r in rows]) == 0.20
    y = np.array([[int(j in r["target"]) for j in (1, 2, 5, 7, 9)] for r in rows])
    assert p.shape == raw.shape == y.shape and np.isfinite(p).all()
    pool = np.array([r["pool"] for r in rows])
    groups = np.array([r["group"] for r in rows])
    dev = np.where(pool == "dev")[0]
    test = np.where(pool != "dev")[0]
    adjusted = p.copy()

    def fit(train, evaluate):
        assert not set(groups[train]) & set(groups[evaluate])
        # Regularised inverse temperature. Only the 0.20 operating point is fitted.
        z = logit(p[train][raw[train]])
        target = y[train][raw[train]]

        def objective(scale):
            logits = z * scale
            return (np.logaddexp(0, logits) - target * logits).sum() + 0.5 * (scale - 1)**2

        scale = minimize_scalar(objective, bounds=(0.5, 2), method="bounded").x
        adjusted[evaluate] = np.where(
            raw[evaluate], expit(logit(p[evaluate]) * scale), p[evaluate]
        )
        return scale

    for a, b in GroupKFold(5).split(dev, groups=groups[dev]):
        fit(dev[a], dev[b])
    # Re-encodes cannot be evaluated against a fit that saw their original.
    for tag in ("extra", "new", "partial", "reduced"):
        ids = test[pool[test] == tag]
        scale = fit(dev[~np.isin(groups[dev], groups[ids])], ids)
        print(tag, "inverse temperature", round(scale, 4))
    for tag in ("dev", "extra", "new", "partial", "reduced"):
        ids = pool == tag
        print(tag, int(ids.sum()), "ECE/Brier", measure(p[ids], y[ids]), measure(adjusted[ids], y[ids]))


def compare(rows):
    for tag in ("dev", "extra", "new", "partial", "reduced"):
        subset = [r for r in rows if r["pool"] == tag]
        for version in ("v15", "v16"):
            exact = sum(r[version][0] == r["target"] for r in subset)
            strict = sum(r[version] == [r["target"], []] for r in subset)
            print(tag, version, len(subset), "exact", exact, "strict", strict)
    for tag, values in json.loads((ROOT / "heads.json").read_bytes()).items():
        y = np.array(values["targets"], bool)
        for name in ("separate", "joint"):
            pred = np.array(values[name], bool)
            correct = (pred == y).all(1)
            triple = y.sum(1) >= 3
            print(tag, name, int(correct.sum()), "/", len(y), "triple", int(correct[triple].sum()),
                  "micro F1", round(float(2 * (pred & y).sum() / (pred.sum() + y.sum())), 5))


if __name__ == "__main__":
    cases = json.loads((ROOT / "replay.json").read_bytes())
    compare(cases)
    calibrate(cases)
