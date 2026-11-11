"""Real cached video poses: exact M1 readouts and unchanged M2/M3/M4 behaviour."""
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2];W=ROOT/'workspaces/m5-cascade-v1';D=ROOT/'data/public_cpr'
sys.path[:0]=[str(W/'backend'),str(W/'experiments/branch_pipeline_v1')]
from pipeline import skeleton_readout,rgb_readout
from cpr_agent.modules.contracts import Binding,Prediction,Readout,FusionInput,QualityIndicators,CalibrationInput,PolicyObservation,LABEL_IDS
from cpr_agent.modules.members import create_m2,create_m3,create_m4


def load_module(name,path):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sys.modules[name]=m;sp.loader.exec_module(m);return m
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def arrays(p):
    with np.load(p) as z:return {k:z[k].copy() for k in z.files}


def main():
    torch.set_num_threads(4)
    old=load_module('m1_raw_old',W/'experiments/m1_fast_v1/algorithm.py')
    new=load_module('m1_raw_new',Path(__file__).with_name('algorithm.py'))
    cfg=read(ROOT/'data/m1-sparse-exploration-v2/selection.json')['config']
    raw=arrays(D/'rgb-evaluation-v6/raw-predictions.npz');visual=arrays(D/'rgb-evaluation-v12/raw-predictions.npz');hands=arrays(D/'hand-shape-v1/raw.npz')
    ix={str(k):i for i,k in enumerate(raw['record_ids'])};vx={str(k):i for i,k in enumerate(visual['record_ids'])};hx={str(k):i for i,k in enumerate(hands['record_ids'])}
    jobs={r['record_id']:r for r in read(D/'rgb-video-acceptance-v4/jobs.json')}
    manifest={r['record_id']:r for r in read(D/'fullpose-raw-v1/feature-manifest.json')['rows']}
    m2,m3,m4=create_m2(),create_m3(),create_m4();rows=[];timings=[];comparison_count=0;legacy_out_of_scope=[]
    def prediction(a,labels,binding,identity):
        return Prediction(prediction_id=identity,binding=binding,supported_label_ids=list(labels),
            flagged_label_ids=[k for j,k in enumerate(labels) if a['eligible'][0,j]],
            score_type='uncalibrated_score',scores={k:float(a['scores'][0,j]) for j,k in enumerate(labels)},
            thresholds={k:float(a['thresholds'][0,j]) for j,k in enumerate(labels)})
    for key in raw['record_ids']:
        key=str(key);job=jobs[key];p=D/'rgb-video-acceptance-v4/runs'/job['key']/'inference.npz'
        assert sha(p)==manifest[key]['body_npz_sha256'];z=arrays(p);points,q=z['keypoint'][0],z['keypoint_score'][0]
        computed={}
        for name,module in [('old',old),('new',new)]:
            g,m,a=module.features(points,q,module.Config(**cfg));full=raw['features'][ix[key]:ix[key]+1].copy();full[:,512:783]=g[None]
            computed[name]=(g,m,a,skeleton_readout(full,m[None]))
        np.testing.assert_array_equal(computed['old'][0],computed['new'][0]);np.testing.assert_array_equal(computed['old'][1],computed['new'][1])
        for k in computed['old'][3]:np.testing.assert_array_equal(computed['old'][3][k],computed['new'][3][k])
        # Alternating paired repeats measure the feature transform, not model load/whole-video time.
        for repeat in range(4):
            measured={}
            for name,module in ([('old',old),('new',new)] if repeat%2==0 else [('new',new),('old',old)]):
                tick=time.perf_counter();module.features(points,q,module.Config(**cfg));measured[name]=time.perf_counter()-tick
            timings.append({'record_id':key,'repeat':repeat,**measured})
        h=bool(hands['available'][hx[key]])
        rgb=rgb_readout(visual['rgb_features'][vx[key]:vx[key]+1],hands['features'][hx[key]:hx[key]+1],np.asarray([h]))
        bind=Binding(clip_id=key,video_sha256=job['video_sha256'],bundle_sha256=sha(W/'data/public_cpr/web-integration-v1/bundle-manifest.json'),pipeline_sha256='0'*64,actor_source_sha256=sha(p))
        for usable in [8,12,16]:
            results={};assessments={}
            for name in ['old','new']:
                sk=computed[name][3];sp=prediction(sk,LABEL_IDS,bind,'sk-'+name);rp=prediction(rgb,rgb['label_ids'].tolist(),bind,'rgb')
                quality=QualityIndicators(pose_visible_fraction=float((q>=.2).mean()),rgb_usable_samples=usable,rgb_requested_samples=16,hand_shape_available=h,
                    extras={'disagreement_'+str(k):float((k in sp.flagged_label_ids)!=(k in rp.flagged_label_ids)) for k in rp.supported_label_ids})
                result=m2.fuse(FusionInput(bind,'fusion',Readout(sp,sk),Readout(rp,rgb),quality));results[name]=result
                assessed=m3.assess(CalibrationInput(target_label_ids=list(LABEL_IDS),predictions=[result.prediction],quality=quality));assessments[name]=assessed
            assert results['old'].prediction==results['new'].prediction
            for field in results['old'].arrays:np.testing.assert_array_equal(results['old'].arrays[field],results['new'].arrays[field])
            assert assessments['old']==assessments['new']
            for budget in ([30,180,900] if 8<=len(points)<=900 else []):
                decisions=[]
                for name in ['old','new']:
                    obs=PolicyObservation(target_label_ids=list(LABEL_IDS),analysis_mode='adaptive',assessment=assessments[name],
                        available_actions=['run_full_pipeline','run_skeleton','STOP'],available_profile_ids=['full-v15','body-qualified-v1'],
                        remaining_budget_seconds=budget,allow_partial=True,covered_label_ids=list(LABEL_IDS),decoded_frames=len(points))
                    decisions.append(m4.choose(obs))
                assert decisions[0]==decisions[1];comparison_count+=1
        if not 8<=len(points)<=900:legacy_out_of_scope.append({'record_id':key,'frames':len(points)})
        rows.append({'record_id':key,'feature_exact':True,'skeleton_score_max_difference':0.,'m2_m3_equal':True,'m4_checked':8<=len(points)<=900})
    fractions=[1-r['new']/r['old'] for r in timings]
    result={'passed':True,'records':len(rows),'actual_cached_video_poses':True,'new_video_decoding':False,
        'features_and_skeleton_scores_exact':True,'max_score_difference':0.,'m2_fusion_exact':True,'m3_assessment_exact':True,
        'm4_decision_comparisons':comparison_count,'m4_decisions_exact':True,'quality_support_conditions':[8,12,16],
        'legacy_cached_poses_outside_current_upload_frame_scope':legacy_out_of_scope,
        'paired_feature_repeats':len(timings),'median_paired_feature_time_reduction':float(np.median(fractions)),
        'mean_old_feature_ms':1000*float(np.mean([r['old'] for r in timings])),
        'mean_new_feature_ms':1000*float(np.mean([r['new'] for r in timings])),
        'no_model_training':True,'no_new_manual_labels':True,
        'scope':'Previously exposed cached raw26. Component-test bindings; no production receipts published. No independent-blind or whole-system speed claim.',
        'rows':rows,'timings':timings}
    out=ROOT/'data/m1-sparse-exploration-v2/raw26.json'
    with out.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k not in ['rows','timings']}))


if __name__=='__main__':main()
