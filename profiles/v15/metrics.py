"""Offline diagnostics for the five RGB-supported labels. Requires numpy and scikit-learn."""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold


def errors(p, y):
    # Fixed-width bins. Each (clip, label) contributes equally.
    b = np.minimum((p * 10).astype(int), 9)
    ece = sum(abs((p[b == i] - y[b == i]).sum()) for i in range(10)) / y.size
    return round(float(ece), 5), round(float(np.mean((p - y) ** 2)), 5)


def evaluate(rows, source):
    y = np.array([[k in r["target"] for k in [1, 2, 5, 7, 9]] for r in rows], dtype=int)
    p = np.array([r[source] for r in rows])
    assert p.shape == y.shape and np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
    groups = np.array([r["group"] for r in rows])
    pool = np.array([r["pool"] for r in rows])
    dev = np.where(pool == "dev")[0]
    z = np.clip(p, 1e-6, 1 - 1e-6)
    logit = np.log(z / (1 - z))
    prediction = np.full_like(p, np.nan)

    def fit(train, test):
        assert not set(groups[train]) & set(groups[test])
        model = LogisticRegression(C=1).fit(logit[train].reshape(-1, 1), y[train].ravel())
        prediction[test] = model.predict_proba(logit[test].reshape(-1, 1))[:, 1].reshape(-1, 5)

    for a, b in GroupKFold(5).split(dev, groups=groups[dev]):
        fit(dev[a], dev[b])
    # Exclude any development groups shared with either supplementary pool.
    test = np.where(pool != "dev")[0]
    fit(dev[~np.isin(groups[dev], groups[test])], test)
    for name in ("dev", "extra", "new"):
        ix = pool == name
        print(source, name, int(ix.sum()), "raw", errors(p[ix], y[ix]),
              "Platt", errors(prediction[ix], y[ix]))


if __name__ == "__main__":
    data = json.loads(Path(__file__).with_name("paired.json").read_bytes())
    for source in ("mobile", "fusion"):
        evaluate(data, source)
    for pool in ("dev", "extra", "new"):
        rows = [r for r in data if r["pool"] == pool]
        for version in ("v14", "v15"):
            exact = sum(r[version][0] == r["target"] for r in rows)
            strict = sum(r[version] == [r["target"], []] for r in rows)
            u6 = sum(6 in r[version][1] for r in rows)
            print(pool, version, len(rows), "exact", exact, "strict", strict, "deferred 6", u6)
