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
    (ui / "src").mkdir(parents=True)
    for name in ("terms.json", "report.zh.json"):
        (ui / "src" / name).write_bytes((MODULE.parents[1] / "frontend/product-v2/src" / name).read_bytes())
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

def test_chinese_report_keeps_source_data_and_escapes_file_name(installation):
    terms = product.ChineseReviewPages(None).terms
    raw = '<pre>{"state":"model_flagged","name":"Bent arms"}</pre>'
    page = ('<html lang="en"><p>Video: &lt;img&gt;.mp4 · Opened 2026-12-17 UTC</p>'
            '<h1>Clip-level review</h1><p>Model flagged: Bent arms, Jump pressing.</p>'
            '<p>1 model-flagged categories in this 11-category review scope.</p>'
            '<td>Not flagged</td><td>Uncertain</td><td>Not evaluated</td>' + raw + '</html>')
    result = product._report_zh(page, terms)
    assert 'lang="zh-CN"' in result and '整段视频复盘' in result
    assert '手臂弯曲、跳跃按压' in result and '11 个类别' in result
    assert '未标记' in result and '待确认' in result and '未检查' in result
    assert raw in result and '&lt;img&gt;.mp4' in result and '<img>' not in result


def test_chinese_export_preserves_headers_and_non_html(installation):
    from starlette.responses import HTMLResponse

    async def export(request):
        key = request.path_params['id']
        if key == 'missing':
            return JSONResponse({'code': 'NOT_FOUND'}, status_code=404)
        return HTMLResponse('<h2>Recorded findings</h2>', headers={'X-CPR-Report-ID': key})

    app = Starlette(routes=[Route('/api/reports/{id}/export', export)])
    app.add_middleware(product.ChineseReviewPages)
    with TestClient(app) as client:
        page = client.get('/api/reports/r1/export')
        assert page.text == '<h2>分析结果</h2>'
        assert int(page.headers['content-length']) == len(page.content)
        assert page.headers['X-CPR-Report-ID'] == 'r1'
        missing = client.get('/api/reports/missing/export')
        assert missing.status_code == 404 and missing.json() == {'code': 'NOT_FOUND'}
