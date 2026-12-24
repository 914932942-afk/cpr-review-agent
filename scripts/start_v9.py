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


def install_to(target, source, relative, expected=None):
    dest = (target / relative).resolve()
    if not dest.is_relative_to(target) or not source.resolve().is_relative_to(ROOT):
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


def prepare(profile=PROFILE, target=TARGET):
    # Only copy declared model files and sources. Never copy .env, sessions or uploaded videos.
    from functools import partial

    install = partial(install_to, target)
    ui = json.loads((profile / "integrity.json").read_bytes())
    pipeline = json.loads((profile / "pipeline-manifest.json").read_bytes())
    install(profile / "pipeline-manifest.json", WORKSPACE / PIPELINE, ui["analysis_pipeline_sha256"])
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
    # Optional test fixture for isolated regression runs. It is never a user upload.
    fixture = Path("fixtures/workflow-fixture.mp4")
    if (BASE / fixture).is_file():
        install(
            BASE / fixture,
            WORKSPACE / fixture,
            "dd2780eaf8259f443956934abed1018fa2000e7f95750a480d07e244957512fa",
        )
    sources = dict(bundle["pinned_sources_and_assets"])
    sources.update(pipeline["sources"])
    for folder in ("backend/cpr_agent", "scripts", "experiments"):
        for file in (BASE / folder).rglob("*.py"):
            sources.setdefault(file.relative_to(BASE).as_posix(), None)
    for file, expected in sources.items():
        override = profile / "overlay" / file
        if profile.name == "v17" and not override.is_file():
            override = ROOT / "profiles/v16/overlay" / file
        if profile.name in ("v13", "v14", "v15", "v16", "v17") and file in (
            "data/m5-mobile/student_m0_578_5c.pt",
            "experiments/m5_lightweight/m5_rgb_member.py",
        ):
            if not override.is_file():
                override = ROOT / file
        if profile.name in ("v16", "v17") and not override.is_file():
            override = ROOT / "profiles/v15/overlay" / file
        if profile.name in ("v15", "v16", "v17") and not override.is_file():
            override = ROOT / "profiles/v14/overlay" / file
        if profile.name in ("v14", "v15", "v16", "v17") and not override.is_file():
            override = ROOT / "profiles/v13/overlay" / file
        if profile.name in ("v13", "v14", "v15", "v16", "v17") and not override.is_file():
            override = ROOT / "profiles/v12/overlay" / file
        if profile.name in ("v12", "v13", "v14", "v15", "v16", "v17") and not override.is_file():
            override = ROOT / "profiles/v11/overlay" / file
        if profile.name in ("v11", "v12", "v13", "v14", "v15", "v16", "v17") and not override.is_file():
            override = ROOT / "profiles/v10/overlay" / file
        if not override.is_file():
            override = PROFILE / "overlay" / file
        install(override if override.is_file() else BASE / file, WORKSPACE / file, expected)
    for file, expected in ui["files"].items():
        source = PROFILE / "run_main.py" if file == "scripts/run_main.py" else ROOT / file
        if (profile / "ui" / file).is_file():
            source = profile / "ui" / file
        install(source, file, expected)
    install(profile / "integrity.json", "frontend/product-v2/integrity.json")
    install(profile / "guide.html", "docs/当前主线-演示与交付.html")


def main(version="v9"):
    if version not in {"v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17"}:
        raise ValueError("Unknown runtime")
    target = ROOT / "data" / ("team-" + version)
    parser = argparse.ArgumentParser(description=f"Start CPR {version} with an isolated practice library.")
    parser.add_argument("--port", type=int, default=8014)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if target.resolve() != target:
        raise SystemExit("Refusing a redirected installation")
    prepare(ROOT / "profiles" / version, target)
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
    sys.exit(subprocess.call(cmd, cwd=target, env=env))


if __name__ == "__main__":
    main()
