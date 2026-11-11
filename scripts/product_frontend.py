"""Versioned default presentation; analytical profiles and saved evidence stay immutable."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRODUCT = ROOT / 'frontend/product-v2'
MANIFEST = PRODUCT / 'integrity.json'


def verify_product() -> dict:
    value = json.loads(MANIFEST.read_text(encoding='utf-8'))
    if value.get('schema') != 'cpr-product-ui-v2' or value.get('version') != 'product-v2':
        raise ValueError('PRODUCT_UI_MANIFEST_INVALID')
    pipeline = ROOT / 'workspaces/m5-cascade-v1/data/m5-cascade-v1/pipeline-manifest.json'
    if hashlib.sha256(pipeline.read_bytes()).hexdigest() != value['analysis_pipeline_sha256']:
        raise ValueError('PRODUCT_UI_ANALYSIS_VERSION_CHANGED')
    files = value['files']
    if not isinstance(files, dict) or not files or 'frontend/product-v2/dist/index.html' not in files:
        raise ValueError('PRODUCT_UI_FILES_MISSING')
    for name, expected in files.items():
        if not (name.startswith('frontend/product-v2/') or name in {'scripts/product_frontend.py', 'scripts/run_main.py'}):
            raise ValueError('PRODUCT_UI_PATH_INVALID')
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise ValueError('PRODUCT_UI_FILE_MISSING: ' + name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('PRODUCT_UI_SOURCE_CHANGED: ' + name)
    return {'version': value['version'], 'files_checked': len(files),
            'ui_manifest_sha256': hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
            'analysis_pipeline_sha256': value['analysis_pipeline_sha256']}


def mount_product(app) -> dict:
    from starlette.routing import Mount, Route
    from starlette.responses import JSONResponse
    from starlette.staticfiles import StaticFiles

    verified = verify_product()
    matches = [(i, r) for i, r in enumerate(app.router.routes) if isinstance(r, Mount) and r.name == 'frontend']
    if len(matches) != 1:
        raise ValueError('PRODUCT_UI_MOUNT_AMBIGUOUS')
    index, route = matches[0]
    route.app = StaticFiles(directory=PRODUCT / 'dist', html=True)

    async def presentation(request):
        return JSONResponse(verified, headers={'Cache-Control': 'no-store'})

    app.router.routes.insert(index, Route('/api/presentation', presentation, methods=['GET']))
    return verified
