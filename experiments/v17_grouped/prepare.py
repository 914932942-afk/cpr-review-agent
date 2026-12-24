"""Allowlisted CPR-Coach training cache only. No dataset pickle or eval lists."""

from pathlib import Path
import argparse
import hashlib
import numpy as np

LIST_SHA = "a01b35f051deb7a48d079093944e370dfcca862c566973cff3f7388e94ef8b43"
LABELS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13)


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def plan(root, hashes):
    file = root / "ann/trainlist.txt"
    if sha(file) != LIST_SHA:
        raise ValueError("unrecognised training manifest")
    seen, rows = set(), []
    for line in file.read_text().splitlines():
        key, n, label = line.split()
        label = int(label)
        if not key.endswith("/ch0") or label not in (0, *LABELS):
            continue
        key = key.removeprefix("SupC14_Dataset/")
        domain = "supp" if key.startswith("SupC") else key.split("/")[0][-2:]
        stem = key.replace("/", "_")
        raw = (hashes / (stem + ".bin")).read_bytes()
        frames = set(raw[i : i + 32] for i in range(0, len(raw), 32))
        if len(raw) != 32 * int(n) or seen.intersection(frames):
            raise ValueError("incomplete or shared frames")
        seen.update(frames)
        rows.append((domain, key, stem, raw, label))
    if len(rows) != 288 or len({k.rsplit("/", 1)[0] for _, k, *_ in rows}) != 288:
        raise ValueError("recording count mismatch")
    return rows


def prepare(root, cache, hashes, dest, domain):
    from sparse_head import features

    data = []
    for split, key, stem, raw, label in plan(root, hashes):
        if split != domain:
            continue
        fn = stem + ".npz"
        pose = next(
            d / fn
            for d in [cache.parent / "final80", cache / "trainpose", cache / "testpose"]
            if (d / fn).is_file()
        )
        with np.load(pose, allow_pickle=False) as a:
            frames = np.asarray(a["frames"], int)
            if (
                str(a["key"]) != key
                or frames.shape != (16,)
                or not np.array_equal(
                    a["hashes"], [raw[32 * i : 32 * i + 32].hex() for i in frames]
                )
            ):
                raise ValueError("inconsistent pose")
            x = features(a["xy"], a["q"])
        with np.load(cache / "study2" / fn, allow_pickle=False) as a:
            z = a["z"]
        fold = int(key.split("/")[-2][1:])
        data.append(
            (x, z, np.equal(LABELS, label), fold, hashlib.sha256(raw).hexdigest())
        )
    x, z, y, fold, ids = map(np.stack, zip(*data))
    n = 24 if domain == "supp" else 132
    if (
        x.shape != (n, 219)
        or z.shape != (n, 4, 2, 2, 384)
        or not np.isfinite(x).all()
        or not np.isfinite(z).all()
    ):
        raise ValueError("invalid features")
    np.savez(dest / (domain + ".npz"), x=x, z=z, y=y, fold=fold, ids=ids)
    print(domain, n, "recordings")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("root", "cache", "hashes", "dest"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("domain", choices=["S0", "S1", "supp"])
    prepare(**vars(cli.parse_args()))
