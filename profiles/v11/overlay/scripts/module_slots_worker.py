"""One real module-stage subprocess with source pins, shared GPU lock and explicit request binding."""

import argparse
import json
import sys
from pathlib import Path

from branch_worker import sha
from filelock import FileLock
from vision_worker import probe


def main(argv=None):
    parser = argparse.ArgumentParser()
    for key in ["video", "output", "manifest", "pipeline-manifest", "lock"]:
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--tool", required=True, choices=["pose.extract", "skeleton.predict", "rgb.predict", "fusion.predict"]
    )
    parser.add_argument("--inputs", default="{}")
    parser.add_argument("--clip-id", required=True)
    parser.add_argument("--execution-id", required=True)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    config = json.loads(args.pipeline_manifest.read_text(encoding="utf-8"))
    if config.get("schema") != "cpr-branch-pipeline-manifest-v1" or config["model_bundle_sha256"] != sha(
        args.manifest
    ):
        raise ValueError("PIPELINE_MODEL_MISMATCH")
    for name, expected in config["sources"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or sha(path) != expected:
            raise ValueError("PIPELINE_SOURCE_CHANGED")
    paths = [
        str(root / "backend"),
        str(root / "experiments/module_slots_v1"),
        str(root / "experiments/m4_policy_v2"),
    ]
    sys.path[:0] = [p for p in paths if p not in sys.path]
    from cpr_agent.modules.registry import build_registry

    build_registry().validate_selection(config["module_slots"])
    with FileLock(args.lock, timeout=0):
        if args.tool == "pose.extract":
            # Decode the entire video concurrently with CPU imports, before any inference.
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=1) as pool:
                checked = pool.submit(probe, args.video)
                from stages import run_stage

                checked.result()
        else:
            from stages import run_stage

        result = run_stage(
            args.tool,
            args.video,
            args.output,
            args.manifest,
            args.pipeline_manifest,
            json.loads(args.inputs),
            args.clip_id,
            args.execution_id,
        )
        print(
            json.dumps(
                {"tool": args.tool, "seconds": result["analysis_seconds"], "status": result["status"]}
            ),
            flush=True,
        )

    return args.output


if __name__ == "__main__":
    if sys.argv[1:] == ["--session"]:
        for line in sys.stdin:
            output = main(json.loads(line))
            # Signal only after the GPU lock is released and all outputs are closed.
            output.with_suffix(".done").touch(exist_ok=False)
    else:
        main()
