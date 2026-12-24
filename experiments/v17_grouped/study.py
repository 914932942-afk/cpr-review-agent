"""Offline trainlist-only domain validation for the temporal ablation."""

from pathlib import Path
import sys
import argparse
import hashlib
import numpy as np
from evaluate import metrics, save
from prepare import sha, LABELS, LIST_SHA
from temporal import FRAMES, describe, scores

from geometry import invariants

PICKLE_SHA = "fd8da1dd6f010b54d148cabcab77fbb388e177a6be121115e5ca85cbb30bf233"


def load_rows(root, base, angles=False, extract=None):
    sys.path.insert(0, str(base))
    from baseline import RestrictedUnpickler, canonical_path

    ann = root / "ann/trainlist.txt"
    if sha(ann) != LIST_SHA:
        raise ValueError("unrecognised official list")
    allowed = {}
    for line in ann.read_text().splitlines():
        key, n, label = line.split()
        allowed[canonical_path(key)] = (int(n), int(label))
    # Keep the project's restricted NumPy unpickler compatible with NumPy 1.x.
    if np.__version__.startswith("1."):
        np._core = np.core
    with (root / "Keypoints/train_keypoints.pkl").open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(2**20), b""):
            digest.update(chunk)
        if digest.hexdigest() != PICKLE_SHA:
            raise ValueError("not the pinned official training pose archive")
        f.seek(0)
        records = RestrictedUnpickler(f).load()
    if isinstance(records, dict):
        records = records["annotations"]
    bad = set()
    for rec in records:
        key = canonical_path(rec["frame_dir"])
        n, label = allowed[key]
        if rec["keypoint"].shape[1] != n or n != rec["total_frames"]:
            bad.add(key.rsplit("/", 1)[0])
    seen = set()
    rows = []
    for rec in records:
        key = canonical_path(rec["frame_dir"])
        n, label = allowed.pop(key)
        if label not in (0, *LABELS) or key.rsplit("/", 1)[0] in bad:
            continue
        domain = "supp" if key.startswith("SupC") else key.split("/")[0][-2:]
        if angles and domain != "S0":
            continue
        p = rec["keypoint"]
        if p.shape != (1, n, 68, 2) or n < FRAMES:
            raise ValueError("unaligned poses")
        points = p[0, :FRAMES, :17, :]
        digest = hashlib.sha256(points.tobytes()).digest()
        if digest in seen:
            raise ValueError("duplicate trajectory")
        seen.add(digest)
        if extract is not None:
            rows.append(
                (
                    domain,
                    *key.rsplit("/", 1),
                    *extract(points, rec["keypoint_score"][0, :FRAMES, :17]),
                    label == 11,
                )
            )
            continue
        a, b = describe(points, rec["keypoint_score"][0, :FRAMES, :17])
        take, cam = key.rsplit("/", 1)
        geom, freq = invariants(points)
        rows.append((domain, take, cam, a, b, geom, freq, np.equal(LABELS, label)))
    if allowed or len(rows) != (480 if angles else 1012):
        raise ValueError("incomplete training list")
    return tuple(map(np.stack, zip(*rows)))


def run(root, base, dest):
    domain, take, cam, x, z, g, f, y = load_rows(root, base)
    tr = domain == "S0"
    val = ~tr
    print("recordings", {k: len(set(take[domain == k])) for k in np.unique(domain)})
    if (
        len(take) != 4 * len(set(take))
        or set(take[tr]) & set(take[val])
        or any(
            len(set(take[cam == c])) != len(set(take))
            for c in ("ch0", "ch1", "ch2", "ch3")
        )
    ):
        raise ValueError("camera grouping failed")
    result = {}
    raw = scores(x, z, y, tr, val)
    from sklearn.ensemble import ExtraTreesRegressor

    raw["tempo_only"] = raw["posture"].copy()
    tempo = ExtraTreesRegressor(
        n_estimators=256, max_features=0.5, random_state=403, n_jobs=2
    )
    raw["tempo_only"][:, 9] = tempo.fit(f[tr], y[tr, 9].astype(float)).predict(f[val])
    for group in ["S1", "supp"]:
        result[group] = {}
        for view in ["all", "ch0", "ch1", "ch2", "ch3"]:
            mask = domain[val] == group
            if view != "all":
                mask &= cam[val] == view
            result[group][view] = {
                k: metrics(v[mask], y[val][mask]) for k, v in raw.items()
            }
        result[group]["frequency"] = {
            k: metrics(
                v[domain[val] == group, 9:10], y[val][domain[val] == group, 9:10]
            )
            for k, v in raw.items()
            if k in {"posture", "tempo_only"}
        }
        print(group, result[group]["frequency"], result[group]["all"]["tempo_only"])
    save(dest / "domain_results.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for key in ("root", "base", "dest"):
        cli.add_argument(key, type=Path)
    run(**vars(cli.parse_args()))
