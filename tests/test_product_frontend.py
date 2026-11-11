"""Presentation upgrades must preserve API routing and fail closed on drift."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.testclient import TestClient

MODULE = Path(__file__).resolve().parents[1] / "scripts/product_frontend.py"
spec = importlib.util.spec_from_file_location("product_frontend_under_test", MODULE)
product = importlib.util.module_from_spec(spec)
spec.loader.exec_module(product)


@pytest.fixture
def installation(tmp_path, monkeypatch):
    ui = tmp_path / "frontend/product-v2"
    (ui / "dist").mkdir(parents=True)
    (ui / "dist/index.html").write_text("<html>NEW PRODUCT UI</html>")
    pipeline = tmp_path / "workspaces/m5-cascade-v1/data/m5-cascade-v1/pipeline-manifest.json"
    pipeline.parent.mkdir(parents=True)
    pipeline.write_text('{"original_analysis":true}')
    manifest = ui / "integrity.json"
    value = {"schema": "cpr-product-ui-v2", "version": "product-v2",
             "analysis_pipeline_sha256": hashlib.sha256(pipeline.read_bytes()).hexdigest(),
             "files": {"frontend/product-v2/dist/index.html": hashlib.sha256((ui / "dist/index.html").read_bytes()).hexdigest()}}
    manifest.write_text(json.dumps(value))
    monkeypatch.setattr(product, "ROOT", tmp_path)
    monkeypatch.setattr(product, "PRODUCT", ui)
    monkeypatch.setattr(product, "MANIFEST", manifest)
    return tmp_path, ui, pipeline, manifest, value


def test_installation_verifies_without_touching_analysis(installation):
    _, _, pipeline, _, _ = installation
    before = pipeline.read_bytes()
    assert product.verify_product()["files_checked"] == 1
    assert pipeline.read_bytes() == before


@pytest.mark.parametrize("mutation", ["analysis", "asset", "missing", "schema", "outside", "traversal", "empty"])
def test_version_drift_and_invalid_paths_are_rejected(installation, mutation):
    _, ui, pipeline, manifest, value = installation
    if mutation == "analysis": pipeline.write_text("different algorithm")
    elif mutation == "asset": (ui / "dist/index.html").write_text("changed UI")
    elif mutation == "missing": (ui / "dist/index.html").unlink()
    elif mutation == "schema": value["schema"] = "unrecognised"
    elif mutation == "outside": value["files"][".env"] = "not-allowed"
    elif mutation == "traversal": value["files"]["frontend/product-v2/../../../../outside"] = "not-allowed"
    elif mutation == "empty": value["files"] = {}
    manifest.write_text(json.dumps(value))
    with pytest.raises(ValueError): product.verify_product()


def test_new_ui_mount_keeps_existing_api_and_demo_routes(installation):
    root, _, pipeline, _, _ = installation
    old = root / "old-ui"
    old.mkdir()
    (old / "index.html").write_text("OLD UI")
    async def health(request): return JSONResponse({"status": "ok", "model": "unchanged"})
    async def demo(request): return JSONResponse({"case": request.path_params["case"]})
    app = Starlette(routes=[Route('/api/health', health), Route('/demo/open/{case}', demo),
                            Mount('/', StaticFiles(directory=old, html=True), name='frontend')])
    before = pipeline.read_bytes()
    product.mount_product(app)
    with TestClient(app) as client:
        assert 'NEW PRODUCT UI' in client.get('/').text
        assert client.get('/api/health').json() == {"status": "ok", "model": "unchanged"}
        assert client.get('/demo/open/D03').json() == {"case": "D03"}
        response = client.get('/api/presentation')
        assert response.json()['version'] == 'product-v2'
        assert response.headers['cache-control'] == 'no-store'
    assert pipeline.read_bytes() == before


@pytest.mark.parametrize("count", [0, 2])
def test_ambiguous_or_missing_frontend_mount_is_rejected(installation, count):
    _, ui, _, _, _ = installation
    app = Starlette(routes=[Mount('/', StaticFiles(directory=ui/'dist'), name='frontend') for _ in range(count)])
    with pytest.raises(ValueError, match="MOUNT_AMBIGUOUS"): product.mount_product(app)
