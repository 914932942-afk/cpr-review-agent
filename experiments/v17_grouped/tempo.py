"""Offline comparison of class 11 representations, same fixed window and pose quality gate."""

import argparse
from pathlib import Path
import sys
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from evaluate import metrics, save, CUT
from geometry import invariants
from study import load_rows
from temporal import FRAMES


def extract(p, q):
    from motion_v9 import motion

    old = motion(p, q)
    if old is None:
        return False, np.zeros(340), np.zeros(128)
    return True, old, invariants(p)[1]


def pack(tree):
    forest = [e.tree_ for e in tree.estimators_]
    roots = np.cumsum([0] + [t.node_count for t in forest[:-1]])
    cat = np.concatenate
    return dict(
        roots=roots[None, :],
        feature=cat([t.feature for t in forest]),
        threshold=cat([t.threshold for t in forest]),
        left=cat([t.children_left + i for t, i in zip(forest, roots)]),
        right=cat([t.children_right + i for t, i in zip(forest, roots)]),
        p=cat([t.value.reshape(-1) for t in forest]),
    )


def candidate(p, q, fps, weights):
    from forest9 import predict

    if fps is None or not 24.99 <= fps <= 25.01:
        return None
    p, q = np.asarray(p), np.asarray(q)
    if (
        p.ndim != 3
        or p.shape[1:] != (17, 2)
        or len(p) < FRAMES
        or q.shape != p.shape[:2]
        or not np.isfinite(p).all()
        or not np.isfinite(q).all()
    ):
        return None
    from motion_v9 import motion

    features = motion(p[:FRAMES], q[:FRAMES])
    if features is None or not np.isfinite(features).all():
        return None
    return float(predict(weights, features.astype(np.float32))[0])


def run(root, base, overlay, dest):
    sys.path.insert(0, str(overlay))
    from forest9 import predict

    domain, take, camera, ok, x, f, y = load_rows(root, base, extract=extract)
    train = (domain == "S0") & ok
    if set(take[train]) & set(take[domain != "S0"]):
        raise ValueError("shared sessions")
    print("coverage", train.sum(), x.shape, f.shape)
    report = {}
    for name, v in [("motion140", x[:, :140]), ("motion340", x), ("spectrum", f)]:
        m = ExtraTreesRegressor(
            n_estimators=256, max_features=0.5, random_state=403, n_jobs=2
        )
        m.fit(v[train], y[train].astype(float))
        scores = m.predict(v)
        if name in ("motion340", "spectrum"):
            data = pack(m)
            portable = np.array([predict(data, j.astype(np.float32))[0] for j in v])
            np.testing.assert_allclose(scores, portable, atol=1e-10)
            with (dest / (name + ".npz")).open("xb") as out:
                np.savez(out, **data)
        report[name] = {}
        for group in ["S1", "supp"]:
            use = (domain == group) & ok
            block = metrics(scores[use, None], y[use, None])
            block.pop("normal_fp")
            block["deferred"] = int(((domain == group) & ~ok).sum())
            block["deferred_positive"] = int(((domain == group) & ~ok & y).sum())
            report[name][group] = block
        for label, mask in [
            ("development", ok & (domain != "S0")),
            ("S0_new_view", train),
        ]:
            predictions = scores.copy()
            if label == "S0_new_view":
                predictions[:] = np.nan
                repeats = np.array([int(t.split("/")[-1][1:]) % 3 for t in take])
                for view in sorted(set(camera)):
                    for fold in range(3):
                        tr = train & (camera != view) & (repeats != fold)
                        val = train & (camera == view) & (repeats == fold)
                        if set(take[tr]) & set(take[val]):
                            raise ValueError("shared recording")
                        m.fit(v[tr], y[tr].astype(float))
                        predictions[val] = m.predict(v[val])
            if not np.isfinite(predictions[mask]).all():
                raise ValueError("missing predictions")
            part = metrics(predictions[mask, None], y[mask, None])
            part.pop("normal_fp")
            part["unique_takes"] = len(set(take[mask]))
            part["positive_takes"] = len(set(take[mask & y]))
            part["takes_with_errors"] = len(
                set(take[mask & ((predictions >= CUT) != y)])
            )
            report[name][label] = part
            print(name, label, part)
    save(dest / "tempo_comparison.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for key in ("root", "base", "overlay", "dest"):
        cli.add_argument(key, type=Path)
    run(**vars(cli.parse_args()))
