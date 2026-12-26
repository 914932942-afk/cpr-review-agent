"""One-pass shared CPR pose. Provisional windows are discarded on identity failure."""

import json
import time
from datetime import datetime, timezone

import cv2
import numpy as np
import torch
from pose_batch import crop, infer
from tracking import Tracker


class UncertainTrack(ValueError):
    """Retry the verified dense path without publishing a partial result."""


class Detector:
    def __init__(self, path):
        from raw_pose_adapter import RawPosePredictor, load_pose

        m = self.model = load_pose(path)
        self.predictor = RawPosePredictor(
            overrides={
                **m.overrides,
                "conf": 0.12,
                "batch": 8,
                "save": False,
                "mode": "predict",
                "device": "cuda:0",
                "imgsz": 640,
                "half": True,
                "verbose": False,
            },
            _callbacks=m.callbacks,
        )

    def __call__(self, frames):
        results = self.model.predict(
            frames,
            predictor=self.predictor,
            conf=0.12,
            iou=0.7,
            rect=True,
            device="cuda:0",
            imgsz=640,
            half=True,
            verbose=False,
        )
        if len(results) != len(frames):
            raise ValueError("Detector output length")
        for r in results:
            a = np.concatenate(
                [
                    r.boxes.data.cpu().numpy()[:, :5],
                    r.cpr_raw_keypoints.cpu().numpy().reshape(len(r.boxes), 51),
                ],
                1,
            ).astype("float32")
            if not np.isfinite(a).all():
                raise ValueError("Nonfinite detection")
            yield a[:8]
        self.model.predictor.results = None
        self.model.predictor.batch = None


def windows(cap, count, detector, net, audit, anchors=(), alternate=None, samples_out=None, hands=None):
    """Emit contiguous pose batches. Only completed streams are valid for review."""
    tracker = Tracker()
    actor = None
    shape = None
    pending = []
    indices = []
    emitted = 0
    start = time.perf_counter()
    for i in range(count):
        ok, frame = cap.read()
        if not ok:
            raise ValueError("Truncated video")
        if shape is None:
            shape = frame.shape
        if shape != frame.shape:
            raise ValueError("Video dimensions changed")
        if frame.nbytes > 26_000_000:
            raise UncertainTrack("Frame exceeds stream buffer budget")
        pending.append(frame)
        if i % 4 == 0 or i in anchors or i == count - 1:
            indices.append(i)
        if i + 1 < count and len(indices) - tracker.t - 1 < (6 if actor is None else 3):
            continue
        samples = [pending[t - emitted] for t in indices[tracker.t + 1 :]]
        for row in detector(samples):
            tracker.push(row)
        try:
            track, state = tracker.choose()
        except ValueError as exc:
            raise UncertainTrack(str(exc)) from exc
        if actor is not None and actor != state["track_id"]:
            raise UncertainTrack("Student changed")
        actor = state["track_id"]
        times = np.array([indices[j] for j, d in track])
        if times[0] > 4 or i - times[-1] > 4 or np.any(np.diff(times) > 8):
            raise UncertainTrack("Unobserved boundary or long gap")
        if i + 1 == count and i - times[-1] > 3:
            raise UncertainTrack("Missing final anchor")
        end = int(times[-1]) + 1 if i + 1 < count else count
        boxes = np.stack([d[:4] for j, d in track])
        rect = np.stack([np.interp(np.arange(emitted, end), times, v) for v in boxes.T], axis=1).astype(
            "float32"
        )
        if not len(rect) or np.any(rect[:, 2:] <= rect[:, :2]):
            raise UncertainTrack("Unusable track box")
        images, coords = zip(*(crop(f, b, net) for f, b in zip(pending, rect)))
        ix = [j for j in range(len(images)) if emitted + j in anchors] if hands is not None else []
        decoded = []
        poses = infer(net, images, coords, hand_indices=ix, hand_out=decoded)
        if alternate is not None:
            from mirror import agree

            other = infer(net, [im[:, ::-1].copy() for im in images], coords, hand_indices=ix, hand_out=decoded)
            if ix:
                from hand_decode import paired_hands

                hands.append(paired_hands(poses[ix], *decoded, np.asarray(coords)[ix]))
            alt = agree(poses, other, coords)
            for j in range(len(alt)):
                if emitted + j in anchors:
                    alt[j] = poses[j]
            alternate.append(alt[:, :17, :2].copy())
        if not np.isfinite(poses).all():
            raise ValueError("Nonfinite pose")
        if samples_out is not None:
            for j in range(len(poses)):
                if emitted + j in anchors:
                    samples_out.add(pending[j], poses[j])
        if emitted == 0:
            audit.update(first_batch_seconds=time.perf_counter() - start, first_input_frames=i + 1)
        audit["max_buffer_frames"] = max(len(pending), audit.get("max_buffer_frames", 0))
        pending = pending[len(rect) :]
        del samples
        yield emitted, poses
        emitted = end
    if emitted != count or cap.grab():
        raise ValueError("Frame count mismatch")
    audit.update(
        state,
        detector_frames=len(indices),
        frame_shape=list(shape[:2]),
        stream_seconds=time.perf_counter() - start,
    )


class Prefetch:
    """One reader. Keep up to ten decoded frames ahead of GPU work."""

    def __init__(self, cap, count, pool):
        from collections import deque

        self.cap = cap
        self.pool = pool
        self.queue = deque()
        self.left = count
        for _ in range(min(count, 10)):
            self.submit()

    def submit(self):
        self.queue.append(self.pool.submit(self.cap.read))
        self.left -= 1

    def read(self):
        value = self.queue.popleft().result()
        if self.left:
            self.submit()
        return value

    def grab(self):
        if self.queue:
            raise ValueError("Unread frames")
        return self.pool.submit(self.cap.grab).result()


def capture(video, detector, net, priority=True, overlap=True, alternate=None, samples_out=None, hands=None):
    from descriptor import sample_indices

    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise ValueError("Unreadable video")
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0 or count > 3000:
            raise ValueError("Invalid video timing")
        if count < 24:
            raise UncertainTrack("Short clip or missing length")
        audit = {}
        anchors = set(sample_indices(count)) if priority else set()
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=1) as pool:
            reader = Prefetch(cap, count, pool) if overlap else cap
            seq = np.concatenate(
                [v for _, v in windows(reader, count, detector, net, audit, anchors, alternate, samples_out, hands)]
            )
        audit["reader_buffer"] = 10 if overlap else 0
        return seq, fps, audit
    finally:
        cap.release()


def run_pose(tool, video, output, manifest_path, pipeline_sha, inputs, dual=False):
    from alpha_refiner import AlphaRefiner
    from baseline import FrozenEncoder, encoder_profile
    from descriptor import describe, sample_indices
    from pipeline import ROOT, SCHEMA, array_file, frozen, save, sha
    from pipeline import run_stage as baseline

    if tool != "pose.extract" or output.exists() or output.with_suffix(".npz").exists():
        raise ValueError("Invalid pose output request")
    start = time.perf_counter()
    from bundle_guard import validate_bundle
    cfg = validate_bundle(frozen, manifest_path)
    body = ROOT / cfg["body_manifest"]
    manifest = frozen.infer_video.load_manifest(body)
    video_hash = sha(video)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cv2.setNumThreads(2)
    from shared_samples import Samples

    samples_out = Samples()
    alternate = [] if dual else None
    hands = [] if dual else None
    failure = None
    try:
        seq, fps, a = capture(
            video, Detector(ROOT / manifest["detector"]), AlphaRefiner(), alternate=alternate, samples_out=samples_out, hands=hands
        )
    except UncertainTrack as ex:
        failure = str(ex)
    if failure:
        import gc

        gc.collect()
        torch.cuda.empty_cache()
        v = baseline(tool, video, output, manifest_path, pipeline_sha, inputs)
        v["stream_fallback"] = failure
        v["analysis_seconds"] = time.perf_counter() - start
        tmp = output.with_suffix(".updated")
        save(tmp, v)
        tmp.replace(output)
        return v
    p, q = seq[:, :17, :2].copy(), seq[:, :17, 2].copy()
    geom, quality = frozen.infer_video.describe(p, q)
    if not quality["geometry_valid"]:
        raise ValueError("No usable body geometry")
    enc = FrozenEncoder(ROOT / manifest["encoder"])
    protocol = json.loads((ROOT / manifest["protocol"]).read_text())
    if encoder_profile(enc)[1] != protocol["encoder_profile_hash"]:
        raise ValueError("Unexpected PoseC3D profile")
    emb = enc.encode([dict(keypoint=p[None], keypoint_score=q[None], img_shape=tuple(a["frame_shape"]))])
    extra, hq = describe(seq[:, :, :2], seq[:, :, 2], fps)
    if hands:
        from hand_decode import update_shape

        update_shape(extra, seq[sample_indices(len(seq))], np.concatenate(hands), hq)
    full = np.concatenate([emb[0], geom, extra])[None]
    motion = frozen.mechanics_features(p, q)[None]
    if (
        full.shape != (1, 1509)
        or motion.shape != (1, 176)
        or not np.isfinite(full).all()
        or not np.isfinite(motion).all()
    ):
        raise ValueError("Invalid M1 descriptors")
    if sha(video) != video_hash:
        raise ValueError("Media changed during tracking")
    audit = dict(
        video_sha256=video_hash,
        body_manifest_sha256=sha(body),
        decoded_frames=len(p),
        sampled_hand_frames=len(sample_indices(len(p))),
        geometry_quality=hq,
        old_prediction_used_as_feature=False,
        labels_used=False,
        scope="Single view, YOLOv8x sparse tracking with RGB anchors and dense Halpe68 refinement",
        tracker=a,
    )
    optional = {"mirror_points": np.concatenate(alternate)} if dual else {}
    audit["mirror_available"] = dual
    v = dict(
        schema=SCHEMA,
        status="completed_experimental",
        tool_id=tool,
        video_sha256=video_hash,
        bundle_sha256=sha(manifest_path),
        pipeline_sha256=pipeline_sha,
        labels_used=False,
        model_or_threshold_modified=False,
        feature_preprocessing_modified=True,
        files=[
            array_file(
                output.with_suffix(".npz"), full=full, motion=motion, points=p, confidence=q, **optional
            )
        ],
        dependencies={},
        supported_label_ids=[],
        scores=[],
        predicted_original_label_ids=[],
        decoded_frames=len(p),
        reported_fps=fps,
        fullpose_audit=audit,
        shared_perception="M1 stream v1 single actor shared by skeleton and RGB",
        analysis_seconds=time.perf_counter() - start,
        finished_utc=datetime.now(timezone.utc).isoformat(),
    )
    save(output, v)
    samples_out.publish(video_hash, pipeline_sha, sha(output), len(p), sample_indices(len(p)))
    return v
