"""CPU input preflight contracts; real decoding is separately checked with the ML interpreter."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from cpr_agent.api import create_app
from cpr_agent.config import ROOT, Settings
from cpr_agent.upload_validation import INPUT_ERRORS
from fastapi.testclient import TestClient


def reply(value):
    return SimpleNamespace(
        returncode=0,
        stdout=json.dumps(
            {
                "policy_sha256": hashlib.sha256((ROOT / "scripts/vision_worker.py").read_bytes()).hexdigest(),
                **value,
            }
        ).encode(),
    )


@pytest.fixture
def client(tmp_path):
    with TestClient(
        create_app(
            Settings(
                data_dir=tmp_path, vision_mode="real", ml_python=Path(sys.executable), upload_preflight=True
            )
        )
    ) as c:
        yield c


def upload(c):
    return c.post(
        "/api/assets", files={"file": ("clip.mp4", b"\0\0\0\x18ftypmp42" + b"\0" * 24, "video/mp4")}
    )


def test_valid_probe_persists_facts_without_creating_a_run(client, monkeypatch):
    def run(command, **kwargs):
        assert command[1].endswith("probe_upload.py")
        assert not any(k.startswith(("DEEPSEEK_", "CPR_")) for k in kwargs["env"])
        assert kwargs["timeout"] == 35
        return reply(
            {"status": "passed", "metadata": {"decoded_frames": 100, "fps": 25, "dimensions_hw": [720, 1280]}}
        )

    monkeypatch.setattr("cpr_agent.upload_validation.subprocess.run", run)
    result = upload(client)
    assert result.status_code == 201
    assert result.json()["inspection"]["duration_seconds"] == 4
    assert client.get("/api/workspaces").json() == []
    assert client.get("/api/capabilities").json()["upload_preflight"] is True


@pytest.mark.parametrize("code", list(INPUT_ERRORS))
def test_invalid_input_is_precise_and_leaves_no_asset_or_task(client, monkeypatch, code):
    monkeypatch.setattr(
        "cpr_agent.upload_validation.subprocess.run",
        lambda *a, **k: reply({"status": "rejected", "code": code}),
    )
    response = upload(client)
    assert response.status_code == 422 and response.json()["error"]["error_code"] == code
    store = client.app.state.runtime.store
    assert store.list_objects("asset") == [] and store.active_runs() == []
    assert not list(client.app.state.runtime.settings.data_dir.joinpath("media").iterdir())


@pytest.mark.parametrize("kind", ["timeout", "invalid_output", "invalid_metadata", "changed_policy"])
def test_unavailable_probe_never_accepts_the_file(client, monkeypatch, kind):
    def run(*args, **kwargs):
        if kind == "timeout":
            raise subprocess.TimeoutExpired("probe", 35)
        if kind == "invalid_output":
            return SimpleNamespace(returncode=0, stdout=b"not json")
        if kind == "changed_policy":
            return SimpleNamespace(returncode=0, stdout=b'{"policy_sha256":"changed"}')
        return reply(
            {"status": "passed", "metadata": {"decoded_frames": 3, "fps": 25, "dimensions_hw": [720, 1280]}}
        )

    monkeypatch.setattr("cpr_agent.upload_validation.subprocess.run", run)
    assert upload(client).status_code == 503
    assert client.app.state.runtime.store.list_objects("asset") == []


def test_windows_upload_publishes_only_after_preflight(client, monkeypatch):
    from pathlib import Path

    store = client.app.state.runtime.store
    original = Path.replace

    def reject_media_rename(source, destination):
        if source.name.endswith(".mp4.part"):
            raise PermissionError("Windows denied the media rename")
        return original(source, destination)

    def inspect(command, **kwargs):
        assert Path(command[-1]).read_bytes()[4:8] == b"ftyp"
        assert not store.list_objects("asset")
        return reply({"status": "passed", "metadata": {
            "decoded_frames": 100, "fps": 25, "dimensions_hw": [720, 1280]
        }})

    monkeypatch.setattr(Path, "replace", reject_media_rename)
    monkeypatch.setattr("cpr_agent.upload_validation.subprocess.run", inspect)
    response = upload(client)
    assert response.status_code == 201
    asset = response.json()
    media = client.get(f"/api/assets/{asset['id']}/media")
    assert media.status_code == 200
    assert hashlib.sha256(media.content).hexdigest() == asset["sha256"]


def test_rejected_database_write_removes_unpublished_media(client, monkeypatch):
    runtime = client.app.state.runtime
    monkeypatch.setattr("cpr_agent.upload_validation.UploadInspector.inspect", lambda self, path: {})

    def reject(kind, obj):
        assert (runtime.settings.data_dir / obj["storage_rel"]).is_file()
        raise RuntimeError("simulated asset commit failure")

    monkeypatch.setattr(runtime.store, "put", reject)
    with pytest.raises(RuntimeError, match="asset commit failure"):
        upload(client)
    assert not runtime.store.list_objects("asset")
    assert not list((runtime.settings.data_dir / "media").iterdir())


def test_path_collision_preserves_previous_file(client, monkeypatch):
    folder = client.app.state.runtime.settings.data_dir / "media"
    folder.mkdir(exist_ok=True)
    existing = folder / "collision.mp4"
    existing.write_bytes(b"existing video")
    monkeypatch.setattr("cpr_agent.api.uid", lambda: "collision")
    with pytest.raises(FileExistsError):
        upload(client)
    assert existing.read_bytes() == b"existing video"
