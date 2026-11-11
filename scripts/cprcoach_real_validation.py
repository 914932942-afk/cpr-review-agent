"""Run a small, reproducible CPR-Coach single-view validation through HTTP.

This consumes only public test-list labels and uses ch0 as the declared
single-view input. It does not train, relabel, alter model files, or compare
against labels inside the application. It creates ordinary review records in
the running local service and writes its report under ignored data/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from uuid import uuid4

import httpx

# Current product contract. CPR-Coach itself has two additional public labels
# (10 and 12), which are intentionally reported as out of scope here.
LABELS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13]


def parse_list(path: Path) -> list[tuple[str, int, list[int]]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split()
        rows.append((parts[0], int(parts[1]), [int(v) for v in parts[2:]]))
    return rows


def choose(rows: list[tuple[str, int, list[int]]], requested: list[str]) -> list[tuple[str, int, list[int]]]:
    by_path = {path: (path, frames, labels) for path, frames, labels in rows}
    if requested:
        selected = []
        for path in requested:
            if path not in by_path:
                raise ValueError(f"Requested path is not in testlist.txt: {path}")
            selected.append(by_path[path])
        return selected
    # One correct clip and four representative single-error labels. All are ch0.
    preferred = {
        0: "CPR_Dataset_S0/C00_S0/r11/ch0",
        1: "CPR_Dataset_S0/C01_S0/r11/ch0",
        4: "CPR_Dataset_S0/C04_S0/r11/ch0",
        10: "CPR_Dataset_S0/C10_S0/r11/ch0",
        11: "CPR_Dataset_S0/C11_S0/r11/ch0",
    }
    selected = []
    for label, path in preferred.items():
        row = by_path.get(path)
        if row and (row[2] == [label] or (label == 0 and row[2] == [0])):
            selected.append(row)
    if len(selected) < 2:
        raise ValueError("Could not find the default representative rows")
    return selected


def make_video(dataset: Path, rel: str, destination: Path, ffmpeg: str) -> None:
    directory = dataset / rel
    frames = sorted(directory.glob("*.jpg"))
    if not frames:
        raise ValueError(f"No JPG frames found: {rel}")
    # The public list declares 25 fps in the original preprocessing protocol.
    pattern = str(directory / "%08d.jpg")
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-framerate", "25",
        "-start_number", "1", "-i", pattern, "-c:v", "libx264", "-preset", "veryfast",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(destination),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)


def wait_run(client: httpx.Client, run_id: str, timeout: int) -> dict:
    terminal = {"completed", "partially_completed", "failed", "rejected", "cancelled"}
    deadline = time.monotonic() + timeout
    value = {}
    while time.monotonic() < deadline:
        value = client.get(f"/api/runs/{run_id}").json()
        if value.get("status") in terminal:
            return value
        time.sleep(1.5)
    raise TimeoutError(f"run did not finish within {timeout}s: {run_id}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8013")
    parser.add_argument("--output", type=Path, default=Path("data/cprcoach-validation/real-validation.json"))
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--path", action="append", default=[])
    args = parser.parse_args()
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg is required to turn the public frame sequence into a video")
    dataset = args.dataset.resolve()
    rows = parse_list(dataset / "ann/testlist.txt")
    selected = choose(rows, args.path)
    work = args.output.parent / "generated-single-view"
    work.mkdir(parents=True, exist_ok=True)
    result = {
        "passed": False,
        "dataset": str(dataset),
        "annotation_list": str(dataset / "ann/testlist.txt"),
        "view": "ch0",
        "supported_public_labels": LABELS,
        "unsupported_public_labels": [10, 12],
        "training": False,
        "manual_labels": False,
        "samples": [],
    }
    with httpx.Client(base_url=args.base_url, timeout=120, trust_env=False) as client:
        health = client.get("/api/health")
        health.raise_for_status()
        if health.json().get("llm") != "disabled":
            raise ValueError("Validation must run with LLM disabled")
        for rel, declared, labels in selected:
            video = work / (rel.replace("/", "__") + ".mp4")
            if not video.is_file():
                make_video(dataset, rel, video, ffmpeg)
            with video.open("rb") as stream:
                upload = client.post("/api/assets", files={"file": (video.name, stream, "video/mp4")})
            upload.raise_for_status()
            asset = upload.json()
            clip = client.post("/api/clips", json={"asset_id": asset["id"]})
            clip.raise_for_status()
            session = client.post("/api/sessions", json={"clip_id": clip.json()["id"]})
            session.raise_for_status()
            sid = session.json()["id"]
            turn = client.post(
                f"/api/sessions/{sid}/turns",
                headers={"Idempotency-Key": str(uuid4())},
                json={"message": "Public CPR-Coach test-list validation", "goal": {
                    "intent": "analyse", "target_label_ids": LABELS,
                    "analysis_mode": "adaptive", "allow_partial": False,
                    "analysis_budget_seconds": args.timeout,
                }},
            )
            turn.raise_for_status()
            run_id = turn.json()["run_id"]
            run = wait_run(client, run_id, args.timeout)
            response = run.get("response") or {}
            predicted = sorted({int(item) for item in response.get("prediction", {}).get("predicted_label_ids", [])})
            expected = [] if labels == [0] else sorted(labels)
            result["samples"].append({
                "path": rel,
                "declared_frames": declared,
                "video_sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
                "expected_labels": expected,
                "predicted_labels": predicted,
                "exact_label_match": predicted == expected,
                "status": run.get("status"),
                "error_code": run.get("error_code"),
                "run_id": run_id,
                "session_id": sid,
                "tools": [t.get("request", {}).get("tool_id") for t in client.get(f"/api/runs/{run_id}/tools").json()],
            })
    completed = [s for s in result["samples"] if s["status"] == "completed"]
    result["completed_samples"] = len(completed)
    result["sample_count"] = len(result["samples"])
    result["exact_label_matches"] = sum(1 for sample in result["samples"] if sample.get("exact_label_match"))
    result["exact_label_match_rate"] = (
        result["exact_label_matches"] / len(result["samples"]) if result["samples"] else 0.0
    )
    result["passed"] = (
        len(completed) == len(result["samples"])
        and bool(result["samples"])
        and result["exact_label_matches"] == len(result["samples"])
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
