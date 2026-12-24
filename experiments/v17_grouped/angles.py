"""Offline trainlist-only domain validation for the temporal ablation."""

from pathlib import Path
import argparse
import numpy as np
from evaluate import metrics, save
from study import load_rows
from geometry import branches


def run(root, base, dest):
    _, take, cam, x, _, g, f, y = load_rows(root, base, angles=True)
    if len(set(take)) != 120 or len(set(zip(take, cam))) != 480:
        raise ValueError("unpaired")
    repeat_groups = np.array([int(t.split("/")[-1][1:]) % 3 for t in take])
    result = {}
    for mode in ("same_view_pool", "new_angle"):
        preds = {}
        counts = np.zeros(len(y), int)
        for angle in (sorted(set(cam)) if mode == "new_angle" else [None]):
            for fold in range(3):
                val = repeat_groups == fold
                tr = ~val
                if angle is not None:
                    tr = tr & (cam != angle)
                    val = val & (cam == angle)
                if set(take[tr]) & set(take[val]) or (
                    angle is not None and angle in cam[tr]
                ):
                    raise ValueError("split overlap")
                counts[val] += 1
                for k, v in branches(x, g, f, y, tr, val).items():
                    preds.setdefault(k, np.zeros(y.shape))[val] = v
        if not np.all(counts == 1):
            raise ValueError("coverage")
        result[mode] = {key: metrics(v, y) for key, v in preds.items()}
        print(mode, result[mode]["tempo_only"])
        result[mode]["frequency"] = {
            k: metrics(v[:, 9:10], y[:, 9:10])
            for k, v in preds.items()
            if k in {"posture", "tempo_only"}
        }
        result[mode]["by_camera"] = {
            a: {k: metrics(v[cam == a], y[cam == a]) for k, v in preds.items()}
            for a in sorted(set(cam))
        }
    save(dest / "split_results.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for key in ("root", "base", "dest"):
        cli.add_argument(key, type=Path)
    run(**vars(cli.parse_args()))
