"""Seal a built product UI; preserve the validated analysis fingerprint and data."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRODUCT = ROOT / 'frontend/product-v2'


def main():
    if not (PRODUCT / 'dist/index.html').is_file():
        raise FileNotFoundError('Build frontend/product-v2 before sealing it')
    paths = []
    for folder in ['src', 'dist', 'public']:
        base = PRODUCT / folder
        if base.exists(): paths.extend(p for p in base.rglob('*') if p.is_file())
    paths.extend(p for p in PRODUCT.iterdir() if p.is_file() and p.name != 'integrity.json')
    paths.extend(ROOT / p for p in ['scripts/product_frontend.py', 'scripts/run_main.py'])
    value = {'schema': 'cpr-product-ui-v2', 'version': 'product-v2',
             'analysis_pipeline_sha256': hashlib.sha256((ROOT / 'workspaces/m5-cascade-v1/data/m5-cascade-v1/pipeline-manifest.json').read_bytes()).hexdigest(),
             'files': {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(paths))}}
    (PRODUCT / 'integrity.json').write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    from product_frontend import verify_product
    print(json.dumps(verify_product()))


if __name__ == '__main__': main()
