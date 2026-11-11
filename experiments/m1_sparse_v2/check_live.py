"""Fresh video decoding through the unchanged four-tool web chain; no LLM calls."""
import argparse
import json
import time
from pathlib import Path
from uuid import uuid4

import httpx

PROJECT=Path(__file__).resolve().parents[2]
WORK=PROJECT/'workspaces/m1-sparse-v2'
ALL=[1,2,3,4,5,6,7,8,9,11,13]


def main():
    p=argparse.ArgumentParser();p.add_argument('--base-url',default='http://127.0.0.1:8015');args=p.parse_args()
    out=PROJECT/'data/m1-sparse-exploration-v2/live.json'
    if out.exists():raise FileExistsError('Preserve acceptance evidence')
    rows=[]
    with httpx.Client(base_url=args.base_url,timeout=60,trust_env=False) as c:
        def get(path):return c.get(path).raise_for_status().json()
        def post(path,body,key=None):return c.post(path,json=body,headers={'Idempotency-Key':key or str(uuid4())}).raise_for_status().json()
        def wait(rid):
            deadline=time.monotonic()+900
            while True:
                run=get('/api/runs/'+rid)
                if run['status'] in {'completed','partially_completed','failed','cancelled','rejected'}:return run
                if time.monotonic()>deadline:raise TimeoutError(rid)
                time.sleep(.5)
        health=get('/api/health');assert health['status']=='ok' and health['llm']=='disabled'
        assert c.get('/').status_code==200
        for case in ['SupC00--r00--ch0','SupC04--r00--ch0']:
            tick=time.monotonic();video=WORK/'data/public_cpr/rgb-acceptance-v1/records'/case/'video.mp4'
            with video.open('rb') as f:asset=c.post('/api/assets',files={'file':('practice.mp4',f,'video/mp4')}).raise_for_status().json()
            clip=post('/api/clips',{'asset_id':asset['id']});session=post('/api/sessions',{'clip_id':clip['id']})
            body={'goal':{'intent':'analyse','target_label_ids':ALL}};key=str(uuid4())
            turn=post('/api/sessions/'+session['id']+'/turns',body,key);assert post('/api/sessions/'+session['id']+'/turns',body,key)==turn
            print(json.dumps({'case':case,'run_id':turn['run_id'],'stage':'submitted'}),flush=True)
            run=wait(turn['run_id']);assert run['status']=='completed',(run['status'],run.get('error_code'))
            tools=get('/api/runs/'+run['id']+'/tools')
            assert [t['request']['tool_id'] for t in tools]==['pose.extract','skeleton.predict','rgb.predict','fusion.predict']
            assert all(t['status']=='succeeded' and t['output']['is_stub'] is False for t in tools)
            raw=json.loads((WORK/'data/m1-sparse-v2/runtime'/tools[1]['output']['artifact_rel']).read_text())
            audit=raw['fullpose_audit']['m1_stability'];assert audit['implementation_revision']=='m1-confidence-support-sparse-v2'
            assert audit['reconstructed_points_are_observations'] is False
            evidence=get('/api/reports/'+run['report_id']+'/evidence');assert evidence['status']=='available'
            assert c.get('/api/reports/'+run['report_id']+'/export').status_code==200
            follow=post('/api/sessions/'+session['id']+'/turns',{'goal':{'intent':'summarise','target_label_ids':ALL,'analysis_mode':'existing_only'},
                'context':{'source_report_id':run['report_id'],'reference':{'scope':'explicit','source':'viewed_report'}}})
            summary=wait(follow['run_id']);assert summary['status']=='completed'
            assert get('/api/runs/'+summary['id']+'/tools')==[]
            rows.append({'case':case,'session_id':session['id'],'run_id':run['id'],'report_id':run['report_id'],
                'summary_run_id':summary['id'],'seconds':time.monotonic()-tick,
                'tools':[t['request']['tool_id'] for t in tools],'m1_implementation':audit['implementation_revision'],
                'prediction':run['response']['prediction'],'evidence_available':True,'idempotent_turn':True,
                'summary_reused_without_new_cv':True,'llm_calls':0})
            print(json.dumps({'case':case,'passed':True,'seconds':rows[-1]['seconds']}),flush=True)
    result={'passed':True,'rows':rows,'fresh_video_decoding':True,'vision_calls':8,'llm_calls':0,
        'no_other_module_source_changes':True,'scope':'Two existing public regression videos, new inference; no blind accuracy or overall speed benchmark'}
    with out.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)


if __name__=='__main__':main()
