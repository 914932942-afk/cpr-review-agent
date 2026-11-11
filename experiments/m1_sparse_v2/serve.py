"""Opt-in M1 acceptance workspace; no provider credentials or default-launcher changes."""
import argparse
import json
import os
import sys
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[2]
WORK=PROJECT/'workspaces/m1-sparse-v2'


def main():
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8015);p.add_argument('--check',action='store_true');args=p.parse_args()
    if not 1024<=args.port<=65535:raise ValueError('Use a local unprivileged port')
    sys.path.insert(0,str(WORK/'backend'))
    from cpr_agent.config import ROOT,Settings,read_environment
    if ROOT.resolve()!=WORK.resolve():raise RuntimeError('Wrong workspace import')
    values=read_environment(PROJECT/'.env');ml=Path(values['CPR_ML_PYTHON'])
    if not ml.is_absolute():ml=(PROJECT/ml).resolve()
    if not ml.is_file():raise FileNotFoundError('Configured ML Python missing')
    for name in list(os.environ):
        if name.startswith(('CPR_','DEEPSEEK_')):os.environ.pop(name)
    os.environ.update({'CPR_ML_PYTHON':str(ml),'CPR_VISION_MODE':'real','CPR_VISION_PIPELINE':'branches',
        'CPR_LLM_MODE':'disabled','CPR_CONTEXT_MODE':'bound-v1','CPR_UPLOAD_PREFLIGHT':'true',
        'CPR_DATA_DIR':str(WORK/'data/m1-sparse-v2/runtime'),
        'CPR_BRANCH_MANIFEST':str(WORK/'data/m1-sparse-v2/pipeline-manifest.json'),
        'CPR_VISION_MANIFEST':str(WORK/'data/public_cpr/web-integration-v1/bundle-manifest.json'),
        'CPR_REFERENCE_CATALOG':str(WORK/'data/reference-v1/catalog.json'),'CPR_SERVICE_BUDGET_SECONDS':'900'})
    settings=Settings.from_env()
    from cpr_agent.branch_vision import validate_pipeline
    pipeline=validate_pipeline(settings)
    if args.check:print(json.dumps({'passed':True,'pipeline_sha256':pipeline,'llm_mode':settings.llm_mode}));return
    import uvicorn
    from cpr_agent.api import create_app
    print('Validated M1-only candidate: http://127.0.0.1:'+str(args.port),flush=True)
    uvicorn.run(create_app(settings),host='127.0.0.1',port=args.port,workers=1)


if __name__=='__main__':main()
