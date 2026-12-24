"""Paired, offline external evaluation. Run each profile in a separate Python process."""

import argparse
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
PROFILES = ("v16", "v17")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, error):
    if not ok:
        raise ValueError(error)


def commit(path, doc):
    data = json.dumps(doc, sort_keys=True, allow_nan=False).encode()
    with path.open("xb") as stream:
        stream.write(data)
    return digest(data)


def freeze(version):
    return digest((ROOT / "profiles" / version / "pipeline-manifest.json").read_bytes())


def predict(folder, version, dest):
    import uvicorn
    from fastapi.testclient import TestClient

    files = sorted(folder.iterdir())
    require(
        files
        and all(
            re.fullmatch(r"[a-f0-9]{32}\.mp4", f.name)
            and f.is_file()
            and not f.is_symlink()
            for f in files
        ),
        "anonymous video-only folder required",
    )
    target = ROOT / "data" / ("team-" + version)
    ws = target / "workspaces/m5-cascade-v1"
    require(
        digest((ws / "data/m5-cascade-v1/pipeline-manifest.json").read_bytes())
        == freeze(version),
        "prepare this profile before prediction",
    )
    sys.path[:0] = [str(target / "scripts"), str(ws / "backend"), str(ROOT / "scripts")]
    os.chdir(target)
    import run_main
    from demo_scenarios import DemoClient
    from cpr_agent.config import read_environment
    from cpr_agent import api

    os.environ["CPR_ML_PYTHON"] = str(
        (ROOT / read_environment(ROOT / ".env")["CPR_ML_PYTHON"]).resolve()
    )
    create = api.create_app
    rows = {}
    seen = set()

    def evaluate(app, **kwargs):
        with TestClient(app) as client:
            demo = DemoClient(client)
            for f in files:
                data = f.read_bytes()
                key = digest(data)
                require(key not in seen, "repeated input bytes")
                seen.add(key)
                workspace = demo.upload("practice.mp4", data)
                run = demo.wait(
                    demo.submit(workspace, labels=[1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13]),
                    seconds=905,
                )
                require(run["status"] == "completed", "incomplete run")
                assessment = run["response"]["module_assessment"]
                expected = (
                    "mobile-review-v5" if version == "v17" else "mobile-review-v4"
                )
                require(
                    assessment["calibration_profile"] == expected, "profile mismatch"
                )
                rows[f.stem] = [key, assessment["states"]["11"]]

    with TemporaryDirectory() as temp:
        api.create_app = lambda settings: create(
            dataclasses.replace(settings, data_dir=Path(temp))
        )
        uvicorn.run = evaluate
        sys.argv = ["run_main", "--mode", "disabled"]
        run_main.main()
    require(len(rows) == len(files), "missing predictions")
    print(commit(dest, dict(pipeline=freeze(version), rows=rows)))


def slow(segment):
    # One continuous, manually verified compression run per original recording.
    require(
        segment["verified"] is True and segment["occlusions"] == [],
        "unverified or occluded",
    )
    t = segment["strokes"]
    require(
        len(t) >= 10
        and all(type(x) in (int, float) and math.isfinite(x) for x in t)
        and all(a < b for a, b in zip(t, t[1:])),
        "invalid stroke times",
    )
    return 60 * (len(t) - 1) / (t[-1] - t[0]) < 100


def score(folder, hashes, labels):
    pairs = []
    for v, h in zip(PROFILES, hashes, strict=True):
        data = (folder / (v + ".json")).read_bytes()
        require(digest(data) == h, "predictions changed")
        doc = json.loads(data)
        require(doc["pipeline"] == freeze(v), "version changed")
        pairs.append(doc["rows"])

    def image_ids(rows):
        return {k: a[0] for k, a in rows.items()}

    keys = image_ids(pairs[0])
    require(
        keys and keys == image_ids(pairs[1]) and len(set(keys.values())) == len(keys),
        "unpaired predictions",
    )
    known = set(Path(__file__).with_name("known_replays.txt").read_text().splitlines())
    require(not known.intersection(keys.values()), "known development footage")
    truth = json.loads(labels.read_bytes())
    require(truth.keys() == keys.keys(), "incomplete cohort")
    for field in ("recording", "participant"):
        ids = [a[field] for a in truth.values()]
        require(
            all(type(x) is str and x.strip() for x in ids)
            and len(set(ids)) == len(ids),
            "missing or repeated group",
        )
    for k, a in truth.items():
        require(
            a["sha256"] == keys[k] and a["independent"] is True, "unverified provenance"
        )
    target = {k: slow(a["segment"]) for k, a in truth.items()}
    report = {}
    for v, rows in zip(PROFILES, pairs):
        tp = fp = fn = tn = deferred = deferred_positive = 0
        for k, (_, state) in rows.items():
            y = target[k]
            if state in ("uncertain", "not_evaluated"):
                deferred += 1
                deferred_positive += int(y)
            elif state == "model_flagged":
                tp += int(y)
                fp += int(not y)
            else:
                require(state == "not_flagged", "unknown prediction")
                fn += int(y)
                tn += int(not y)
        report[v] = dict(
            n=len(rows),
            tp=tp,
            fp=fp,
            fn=fn,
            tn=tn,
            deferred=deferred,
            deferred_positive=deferred_positive,
            coverage=(tp + fp + fn + tn) / len(rows),
        )
    commit(folder / "external_result.json", report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    sub = cli.add_subparsers(dest="stage", required=True)
    cmd = sub.add_parser("predict")
    cmd.add_argument("profile", choices=PROFILES)
    cmd.add_argument("videos", type=Path)
    cmd.add_argument("output", type=Path)
    cmd = sub.add_parser("score")
    cmd.add_argument("output", type=Path)
    cmd.add_argument("digests", nargs=2)
    cmd.add_argument("labels", type=Path)
    args = cli.parse_args()
    if args.stage == "predict":
        predict(
            args.videos.resolve(),
            args.profile,
            args.output.resolve() / (args.profile + ".json"),
        )
    else:
        print(score(args.output, args.digests, args.labels))
