"""Freeze before executing either out-of-domain development comparison."""

from pathlib import Path
import argparse
import json
import numpy as np
from model import fit, forward, joint, CUT, PAIR
from prepare import sha, LIST_SHA

HERE = Path(__file__).resolve().parent


def read(path):
    with np.load(path, allow_pickle=False) as f:
        return tuple(f[k] for k in ("x", "z", "y", "fold", "ids"))


def check_groups(*groups):
    ids = np.concatenate(groups)
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate recordings")


def metrics(scores, y):
    p = scores >= CUT
    tp = int((p & y).sum())
    fp = int((p & ~y).sum())
    fn = int((~p & y).sum())
    return dict(
        n=len(y),
        exact=int((p == y).all(1).sum()),
        tp=tp,
        fp=fp,
        fn=fn,
        normal_fp=int(p[~y.any(1)].any(1).sum()),
        micro_f1=round(2 * tp / max(2 * tp + fp + fn, 1), 6),
    )


def compare(x, z, y, m, q, r):
    return {
        "joint": joint(x, z, y, q, r),
        "linear4": forward(m, q, r),
        "linear2": forward(m, q, r[:, PAIR]),
    }


def cv(x, z, y, fold):
    results = {}
    for j in range(11):
        idx = np.flatnonzero(fold == j)
        if len(idx) != 12:
            raise ValueError("unexpected repeat group")
        for tag in ["repeat", "few", "shift"]:
            tr = np.flatnonzero(
                np.isin(fold, [(j + 2) % 11, (j + 7) % 11])
                if tag == "few"
                else fold != j
            )
            q, r = x[idx], z[idx]
            if tag == "shift":
                r = 0.75 * r + 0.65 * np.roll(r, 7, axis=-1)
                q = q + np.random.default_rng(27 + j).normal(size=q.shape) * 0.2 * x[
                    tr
                ].std(0)
            m = fit(x[tr], z[tr], y[tr])
            for name, v in compare(x[tr], z[tr], y[tr], m, q, r).items():
                results.setdefault(tag, {}).setdefault(name, np.zeros(y.shape))[idx] = v
    return {
        k: {name: metrics(v, y) for name, v in block.items()}
        for k, block in results.items()
    }


def lock(d):
    return dict(
        training=sha(d / "S0.npz"),
        manifest=LIST_SHA,
        weights=sha(d / "linear.npz"),
        code={f: sha(HERE / f) for f in ["prepare.py", "model.py", "evaluate.py"]},
        threshold=CUT,
        primary="linear2",
        baseline="joint",
        ablation="linear4",
        validation=["S1", "supp"],
        blind_test_count=0,
    )


def save(path, doc):
    with path.open("x", encoding="utf8") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")


def freeze(d):
    x, z, y, fold, ids = read(d / "S0.npz")
    check_groups(ids)
    results = cv(x, z, y, fold)
    model = fit(x, z, y)
    with (d / "linear.npz").open("xb") as out:
        np.savez(out, **model)
    save(d / "inner.json", results)
    save(d / "freeze.json", lock(d))


def validate(d):
    if json.loads((d / "freeze.json").read_text()) != lock(d):
        raise ValueError("freeze changed")
    x, z, y, _, ids = read(d / "S0.npz")
    with np.load(d / "linear.npz", allow_pickle=False) as f:
        model = dict(f)
    seen = [ids]
    results = {}
    for name in ("S1", "supp"):
        q, r, target, _, other = read(d / (name + ".npz"))
        seen.append(other)
        check_groups(*seen)
        raw = compare(x, z, y, model, q, r)
        results[name] = {k: metrics(v, target) for k, v in raw.items()}
    save(d / "validation.json", results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["freeze", "validate"])
    cli.add_argument("data", type=Path)
    args = cli.parse_args()
    (freeze if args.stage == "freeze" else validate)(args.data)
