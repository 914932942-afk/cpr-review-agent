"""Check the released weights against a local CPR-Coach feature cache, without writing a model."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def fit(cache, keys):
    # Index before computing any statistic, including standardisation.
    with np.load(cache, allow_pickle=False) as data:
        index = {k: i for i, k in enumerate(data["keys"])}
        if len(index) != len(data["keys"]) or len(set(keys)) != len(keys):
            raise ValueError("duplicate recording/view key")
        ids = [index[k] for k in keys]
        crops = data["z"][ids].astype(float)
        pose = data["a"][ids, :69]
        labels = data["y"][ids]
    z = unit(unit(crops).mean(1)).reshape(len(ids), 4, 384)
    cam = np.array([int(k[-1]) for k in keys])
    target = (labels[:, None] == np.array([1, 2, 3, 4, 5, 7, 9])).astype(float)
    m = dict(z=z.astype("f"), cam=cam, mu=pose.mean(0), sd=np.maximum(pose.std(0), .01))
    m["a"] = np.clip((pose - m["mu"]) / m["sd"], -4, 4)
    sim = z.reshape(len(ids), -1) @ m["z"].reshape(len(ids), -1).T / 4
    d2 = ((m["a"][:, None] - m["a"][None]) ** 2).mean(2)
    gram = .8 * np.exp(5 * (sim - 1)) + .2 * np.exp(-d2)
    m["w"] = np.linalg.solve(gram + .06 * np.eye(len(ids)), target)
    return m


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    audit = json.loads((HERE / "view-audit.json").read_bytes())
    result = fit(args.cache, audit["fit"])
    with np.load(HERE / "overlay/experiments/m1_fast_v1/view.npz", allow_pickle=False) as expected:
        for key, value in result.items():
            np.testing.assert_allclose(value, expected[key], atol=1e-8, rtol=1e-7)
    print("Verified", len(audit["fit"]), "views and all fitted arrays.")
