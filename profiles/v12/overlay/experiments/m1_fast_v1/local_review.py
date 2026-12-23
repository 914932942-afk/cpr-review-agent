"""Offline paired scorer for the 8034 workspace. Never changes a stored review."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

LABELS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13)
DEPS = {
    "pose.extract": (),
    "skeleton.predict": ("pose.extract",),
    "rgb.predict": ("pose.extract",),
    "fusion.predict": ("skeleton.predict", "rgb.predict"),
}


def digest(p):
    with p.open("rb") as f:
        return (
            hashlib.file_digest(f, "sha256").hexdigest()
            if hasattr(hashlib, "file_digest")
            else hashlib.sha256(f.read()).hexdigest()
        )


def require(b, reason):
    if not b:
        raise ValueError(reason)


def verify(video, folder, pipeline, bundle):
    receipts = {}
    video_hash = digest(video)
    for tool, parents in DEPS.items():
        file = folder / (tool + ".json")
        raw = json.loads(file.read_text(encoding="utf8"))
        require(
            raw["tool_id"] == tool
            and raw["status"] == "completed_experimental"
            and raw["video_sha256"] == video_hash
            and raw["pipeline_sha256"] == pipeline
            and raw["bundle_sha256"] == bundle,
            "stage binding mismatch",
        )
        require(
            raw["dependencies"] == {name: digest(folder / (name + ".json")) for name in parents},
            "receipt chain mismatch",
        )
        require(
            raw["files"] == [{"name": tool + ".npz", "sha256": digest(folder / (tool + ".npz"))}],
            "array mismatch",
        )
        receipts[tool] = raw
    require(
        len({r["decoded_frames"] for r in receipts.values()}) == 1,
        "frame count mismatch",
    )
    pose = receipts["pose.extract"]
    with np.load(folder / "pose.extract.npz", allow_pickle=False) as p:
        xy, q = p["points"], p["confidence"]
    require(len(xy) == pose["decoded_frames"], "pose count mismatch")
    return xy, q, receipts["fusion.predict"]["predicted_original_label_ids"], video_hash


def decision(base, s):
    require(
        isinstance(base, list)
        and all(type(i) is int and i in LABELS for i in base)
        and sorted(set(base)) == base,
        "bad baseline",
    )
    s = np.asarray(s, dtype=float)
    require(s.shape == (len(LABELS),) and np.isfinite(s).all(), "invalid local scores")
    if not base or s.max() < 0.50:
        return list(base)
    return [k for k, v in zip(LABELS, s) if v >= 0.50 or (k in base and v >= 0.20)]


TESTED_SIZES = {(3840, 2160), (1920, 1080), (1280, 720)}


def crop_pair(im, xy):
    import cv2

    h, w = im.shape[:2]
    arms = xy[5:11]
    require(np.all(arms >= 0) and np.all(arms < [w, h]), "arm points outside frame")
    s = float(np.ptp(arms, axis=0).max())
    require(s > 0, "degenerate crop")
    if w < 3840:
        require(s >= 96, "insufficient native pixels for an arm crop")

    def patch(c, size):
        r = int(np.clip(size * 0.5, w * 0.037, h * 0.49))
        x, y = np.clip(c, [r, r], [w - r, h - r]).astype(int)
        return cv2.resize(im[y - r : y + r, x - r : x + r], (224, 224), interpolation=cv2.INTER_LINEAR)[
            :, :, ::-1
        ]

    hands = arms[4:]
    return np.stack(
        (
            patch((arms.min(0) + arms.max(0)) * 0.5, s * 1.3),
            patch(hands.mean(0), max(s * 0.53, np.linalg.norm(hands[0] - hands[1]) * 1.35)),
        )
    )


def patches(video, xy):
    import cv2

    ix = np.linspace(0, len(xy) - 1, 16).round().astype(int)[[2, 6, 10, 13]]
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 4])
    try:
        require(cap.isOpened(), "cannot decode video")
        size = (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        require(size in TESTED_SIZES, "unsupported local review profile")
        rows = []
        for n in range(ix[-1] + 1):
            require(cap.grab(), "missing frame")
            if n in ix:
                ok, im = cap.retrieve()
                require(
                    ok and im.shape[:2] == size[::-1],
                    "frame dimensions changed",
                )
                rows.append(crop_pair(im, xy[n].astype(float)))
        return np.stack(rows)
    finally:
        cap.release()


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def score(m, x, z):
    ref = m["ref"]
    emb = m["emb"].astype(float)
    norm = np.clip((x[:69] - m["mu"]) / m["sd"], -4, 4)
    k = np.exp(-0.5 * np.mean((ref - norm) ** 2, axis=1))
    # Equal weight for CLS and mean patch descriptors from each ROI.
    z = unit(unit(z.astype(float)).mean(0)).reshape(4, 384)
    d = 1 - (emb * z).sum(-1).mean(-1)
    return (0.3 * k + 0.7 * np.exp(-2 * d)) @ m["w"], float(d.min()), float(k.max())


class LocalHead:
    def __init__(self, ws, weights, expected):
        import torch
        import transformers

        base = ws / "data/public_cpr/weights/dinov2-small"
        layer = ws / "experiments/m1_fast_v1/sparse_head.py"
        require(digest(weights) == expected.lower(), "wrong snapshot")
        with np.load(weights, allow_pickle=False) as data:
            self.m = dict(data)
        m = self.m
        require(
            tuple(m["labels"]) == LABELS
            and m["ref"].shape == (571, 69)
            and m["emb"].shape == (571, 4, 384)
            and m["w"].shape == (571, 11),
            "snapshot dimensions or labels",
        )
        require(
            all(np.isfinite(m[k]).all() for k in ("ref", "emb", "w", "mu", "sd")) and np.all(m["sd"] > 0),
            "invalid snapshot",
        )
        require(
            digest(base / "model.safetensors") == m["backbone"]
            and digest(base / "config.json") == m["config"]
            and digest(layer) == m["shape_sha"],
            "feature version mismatch",
        )
        import importlib.util

        spec = importlib.util.spec_from_file_location("verified_pose_features", layer)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.features = module.features
        require(torch.cuda.is_available(), "validation requires CUDA")
        self.net = (
            transformers.AutoModel.from_pretrained(str(base), local_files_only=True, use_safetensors=True)
            .eval()
            .cuda()
            .half()
        )
        self.expected = expected

    def review(self, video, folder, pipeline, bundle):
        import torch

        start = time.perf_counter()
        xy, q, b, vhash = verify(video, folder, pipeline, bundle)
        x = self.features(xy, q)
        result = {
            "version": "local-shadow-v1",
            "video_sha256": vhash,
            "pipeline_sha256": pipeline,
            "head_sha256": self.expected,
            "baseline": b,
            "candidate": b,
            "status": "abstain",
            "labels": LABELS,
        }
        if x is None:
            return result
        with torch.inference_mode():
            batch = torch.as_tensor(patches(video, xy), device="cuda").reshape(-1, 224, 224, 3)
            mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")
            std = torch.tensor([0.229, 0.224, 0.225], device="cuda")
            pixels = ((batch / 255.0 - mean) / std).permute(0, 3, 1, 2).contiguous().half()
            y = self.net(pixels).last_hidden_state
            z = torch.stack((y[:, 0], y[:, 1:].mean(1)), 1).float().cpu().numpy().reshape(4, 2, 2, 384)
        s, dist, sim = score(self.m, x, z)
        candidate = decision(b, s)
        require(digest(video) == vhash, "video changed")
        result.update(
            status="shadow_only",
            candidate=candidate,
            uncalibrated_scores=s.tolist(),
            crop_distance=dist,
            pose_similarity=sim,
            seconds=time.perf_counter() - start,
        )
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--receipts", type=Path)
    args = parser.parse_args()
    ws = args.workspace.resolve()
    video = args.video.resolve()
    bundle = ws / "data/public_cpr/web-integration-v1/bundle-manifest.json"
    pipeline = ws / "data/m5-cascade-v1/pipeline-manifest.json"
    cfg = json.loads(pipeline.read_text(encoding="utf8"))
    require(
        cfg["module_slots"]["M2"] == "pose-supported-conflict-v7"
        and all(digest(ws / k) == v for k, v in cfg["sources"].items()),
        "workspace mismatch",
    )
    with TemporaryDirectory() as tmp:
        folder = args.receipts or Path(tmp)
        if not args.receipts:
            import gc

            import torch

            sys.path.insert(0, str(ws / "experiments/module_slots_v1"))
            from slots_pipeline import run_stage

            previous = {}
            for tool in DEPS:
                dest = folder / (tool + ".json")
                run_stage(
                    tool,
                    video,
                    dest,
                    bundle,
                    pipeline,
                    previous,
                    "local-review",
                    "local-review-" + tool,
                )
                previous[tool] = str(dest)
                gc.collect()
                torch.cuda.empty_cache()
        review = LocalHead(ws, args.head, args.sha256)
        print(
            json.dumps(
                review.review(video, folder, digest(pipeline), digest(bundle)),
                allow_nan=False,
            )
        )


if __name__ == "__main__":
    main()
