"""Run the verified V9 profile alongside the team demo, with a separate practice library."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "profiles/v9"
WORKSPACE = Path("workspaces/m5-cascade-v1")
BASE = ROOT / WORKSPACE
TARGET = ROOT / "data/team-v9"
PIPELINE = "data/m5-cascade-v1/pipeline-manifest.json"
BUNDLE = "data/public_cpr/web-integration-v1/bundle-manifest.json"
REFERENCES = "data/reference-v1/catalog.json"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def install(source, relative, expected=None):
    dest = (TARGET / relative).resolve()
    if not dest.is_relative_to(TARGET) or not source.resolve().is_relative_to(ROOT):
        raise ValueError(f"Unexpected install path: {relative}")
    if not source.is_file():
        raise FileNotFoundError(f"Missing {relative}. Complete scripts/setup_team.ps1 first.")
    checksum = digest(source)
    if expected and checksum != expected:
        raise ValueError(f"Source mismatch: {relative}")
    if dest.is_file() and digest(dest) == checksum:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as temp:
        with source.open("rb") as f:
            import shutil

            shutil.copyfileobj(f, temp)
    copied = Path(temp.name)
    try:
        if digest(copied) != checksum:
            raise ValueError(f"Copy mismatch: {relative}")
        copied.replace(dest)
    finally:
        copied.unlink(missing_ok=True)


def prepare():
    # Only copy declared model files and sources. Never copy .env, sessions or uploaded videos.
    ui = json.loads((PROFILE / "integrity.json").read_bytes())
    pipeline = json.loads((PROFILE / "pipeline-manifest.json").read_bytes())
    install(PROFILE / "pipeline-manifest.json", WORKSPACE / PIPELINE, ui["analysis_pipeline_sha256"])
    install(BASE / BUNDLE, WORKSPACE / BUNDLE, pipeline["model_bundle_sha256"])
    bundle = json.loads((BASE / BUNDLE).read_bytes())
    install(
        BASE / REFERENCES,
        WORKSPACE / REFERENCES,
        "5ea47953b1d545457ef827d7d5f5c4ab89068ddc3d0a3a131e301a1a8a5a2585",
    )
    catalog = json.loads((BASE / REFERENCES).read_bytes())
    for row in catalog["entries"]:
        for part in ("media", "manifest"):
            file = row[part + "_rel"]
            install(BASE / file, WORKSPACE / file, row[part + "_sha256"])
    sources = dict(bundle["pinned_sources_and_assets"])
    sources.update(pipeline["sources"])
    for folder in ("backend/cpr_agent", "scripts", "experiments"):
        for file in (BASE / folder).rglob("*.py"):
            sources.setdefault(file.relative_to(BASE).as_posix(), None)
    for file, expected in sources.items():
        override = PROFILE / "overlay" / file
        install(override if override.is_file() else BASE / file, WORKSPACE / file, expected)
    for file, expected in ui["files"].items():
        source = PROFILE / "run_main.py" if file == "scripts/run_main.py" else ROOT / file
        install(source, file, expected)
    install(PROFILE / "integrity.json", "frontend/product-v2/integrity.json")
    install(PROFILE / "guide.html", "docs/当前主线-演示与交付.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8014)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if TARGET.resolve() != TARGET:
        raise SystemExit("Refusing a redirected V9 installation")
    prepare()
    sys.path.insert(0, str(BASE / "backend"))
    from cpr_agent.config import read_environment

    ml = read_environment(ROOT / ".env").get("CPR_ML_PYTHON")
    if not ml:
        raise SystemExit("Configure CPR_ML_PYTHON in the project root .env")
    env = dict(
        os.environ, CPR_LOCAL_PROVIDER_FILE=str(ROOT / ".env"), CPR_ML_PYTHON=str((ROOT / ml).resolve())
    )
    cmd = [
        sys.executable,
        "scripts/run_main.py",
        "--port",
        str(args.port),
        "--mode",
        "disabled" if args.offline else "deepseek",
    ]
    if args.check:
        cmd.append("--check")
    sys.exit(subprocess.call(cmd, cwd=TARGET, env=env))
