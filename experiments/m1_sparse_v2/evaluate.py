"""Finite M1-only exploration on public development data; no test-set selection."""
import argparse
import hashlib
import importlib.util
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT/'workspaces/m5-cascade-v1'
OUT = ROOT/'data/m1-sparse-exploration-v2'
sys.path.insert(0, str(WORK/'experiments/branch_pipeline_v1'))
from pipeline import skeleton_readout


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


old = load('accepted_m1_sparse_comparator', WORK/'experiments/m1_fast_v1/algorithm.py')
new = load('candidate_m1_sparse', Path(__file__).with_name('algorithm.py'))
helper = load('corruption_helper_m1_sparse', ROOT/'scripts/optimize_m1_fast.py')
CONFIG = json.loads((WORK/'data/m1-m2-exploration-v1/m1-coherent/selection.json').read_text())['config']
CONFIGS = {'sparse_exact': new.Config(**CONFIG)}
TRAIN_CONDITIONS = ['clean','jitter','mixed','confidence_only','burst3','burst4',
                    'burst6','burst8','burst6_confidence_only']
VALID_CONDITIONS = TRAIN_CONDITIONS + ['jitter_seed2','mixed_seed2','burst6_seed2','burst8_seed2']


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def write(name, value):
    text = json.dumps(value,indent=2,allow_nan=False,
                      default=lambda v: v.item() if isinstance(v,np.generic) else str(v))
    with (OUT/name).open('x',encoding='utf-8') as f: f.write(text)


def dataset():
    with np.load(ROOT/'data/public_cpr/fullpose-v2/development.npz') as z:
        x,y,ids,splits = [z[k].copy() for k in ['features','targets','record_ids','splits']]
    meta = {r['record_id']:r for r in read(ROOT/'data/public_cpr/run/records.json')}
    train = np.array(sorted(np.flatnonzero(splits=='train'),key=lambda i:hashlib.sha256(str(ids[i]).encode()).hexdigest())[:128])
    val = np.flatnonzero(splits=='validation')
    return x,y.astype(bool),ids,meta,train,val


def corrupt(p, q, condition, seed):
    if not condition.startswith('burst'): return helper.corrupt(p,q,condition,seed)
    pp,qq=p.copy(),q.copy(); rng=np.random.default_rng(seed+(10003 if condition.endswith('seed2') else 10001))
    length=int(condition.split('_')[0][5:])
    size=np.linalg.norm(p[:,[11,12]].mean(1)-p[:,[5,6]].mean(1),axis=1)
    good=size[(q[:,[5,6,11,12]]>.45).all(1)]
    scale=float(np.median(good)) if len(good) else 100.
    for joint in rng.choice([5,6,7,8,9,10,11,12,13,14,15,16],5,replace=False):
        choices=[i for i in range(4,len(p)-length-4) if (q[i-2:i+length+2,joint]>=.45).all()]
        if not choices: continue
        start=int(rng.choice(choices));offset=rng.normal(size=2);offset=offset/max(np.linalg.norm(offset),1e-6)*.2*scale
        if 'confidence_only' not in condition: pp[start:start+length,joint]+=offset
        qq[start:start+length,joint]=.25
    return pp,qq


def evaluate(indices, methods, conditions, phase):
    x,y,ids,meta,train,_=dataset(); names=['baseline',*methods]
    features={name:{c:[] for c in conditions} for name in names}
    times={name:[] for name in names}; candidates=[]
    for ordinal,i in enumerate(indices):
        row=meta[str(ids[i])]; path=ROOT/'data/public_cpr/run'/row['record_file']
        if sha(path)!=row['record_file_sha256']:raise ValueError('Public pose changed')
        with np.load(path) as z: p,q=z['keypoint'][0].copy(),z['keypoint_score'][0].copy()
        for c in conditions:
            pp,qq=corrupt(p,q,c,20261022+int(i))
            for name in names if ordinal%2==0 else names[::-1]:
                tick=time.perf_counter()
                g,m,a=old.features(pp,qq,old.Config(**CONFIG)) if name=='baseline' else new.features(pp,qq,methods[name])
                times[name].append(time.perf_counter()-tick);features[name][c].append(np.r_[g,m])
                if name=='sparse_exact': candidates.append(a.get('regression_candidate_points',0)/max(a.get('regression_dense_points',1),1))
        if (ordinal+1)%16==0:print(json.dumps({'phase':phase,'processed':ordinal+1,'of':len(indices)}),flush=True)
    normal=np.array([meta[str(ids[i])]['original_labels']==[0] for i in indices]);results={}; outputs={}
    scale=np.r_[x[train,512:783].std(0),np.ones(176)];scale[scale<1e-3]=1
    for name in names:
        ff={c:np.stack(v) for c,v in features[name].items()};results[name]={'mean_seconds':float(np.mean(times[name])),'conditions':{}};outputs[name]={}
        for c,f in ff.items():
            full=x[indices].copy();full[:,512:783]=f[:,:271]
            pred=skeleton_readout(full,f[:,271:]);outputs[name][c]=pred
            met=helper.metric(pred['eligible'],y[indices],normal)
            met['descriptor_drift']=float(np.abs(np.clip((f-ff['clean'])/scale,-5,5)).mean())
            met['feature_max_difference']=float(np.max(np.abs(f-np.stack(features['baseline'][c]))))
            results[name]['conditions'][c]=met
        if name!='baseline':
            results[name]['max_score_difference']=max(float(np.abs(outputs[name][c]['scores']-outputs['baseline'][c]['scores']).max()) for c in conditions)
            results[name]['decisions_identical']=all(np.array_equal(outputs[name][c]['eligible'],outputs['baseline'][c]['eligible']) for c in conditions)
    return {'methods':results,'mean_sparse_fraction':float(np.mean(candidates)) if candidates else None,'records':len(indices)},outputs


def assess(report,name):
    b=report['methods']['baseline'];c=report['methods'][name];bc,cc=b['conditions'],c['conditions']
    speed=1-c['mean_seconds']/b['mean_seconds'];long=[k for k in bc if k.startswith(('burst6','burst8')) and 'confidence_only' not in k]
    drift=np.mean([cc[k]['descriptor_drift']/max(bc[k]['descriptor_drift'],1e-12) for k in long])
    checks={'clean_noninferior':cc['clean']['macro_f1']>=bc['clean']['macro_f1']-1e-12,
      'each_condition_noninferior':all(cc[k]['macro_f1']>=bc[k]['macro_f1']-1e-12 for k in bc),
      'no_new_normal_false_alarms':all(cc[k]['normal_false_alarms']<=bc[k]['normal_false_alarms'] for k in bc),
      'cpu_within_250ms':c['mean_seconds']<=.25,
      'value':(speed>=.15 and c['decisions_identical'] and c['max_score_difference']<=1e-6) or drift<=.7}
    return {'passed':all(checks.values()),'checks':checks,'feature_time_reduction':speed,'long_burst_drift_ratio':float(drift)}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['select','validate']);args=parser.parse_args()
    torch.set_num_threads(4)
    x,y,ids,meta,train,val=dataset()
    if args.stage=='select':
        write('protocol.json',{'algorithm_sha256':sha(Path(__file__).with_name('algorithm.py')),'evaluator_sha256':sha(__file__),
          'baseline_sha256':sha(WORK/'experiments/m1_fast_v1/algorithm.py'),'configs':{k:asdict(v) for k,v in CONFIGS.items()},
          'train_ids':[str(ids[i]) for i in train],'validation_ids':[str(ids[i]) for i in val],
          'train_conditions':TRAIN_CONDITIONS,'validation_conditions':VALID_CONDITIONS,
          'selection':'128 existing train records only; select once before validation; prefer exact equivalent sparse execution when gains are close.',
          'gates':'Every condition F1 noninferior; no increased normal FA; <250ms; >=15% speed gain with score equality <=1e-6 OR >=30% long-burst drift reduction. Raw26 and M2-M5 checks mandatory before integration.',
          'scope':'Previously exposed public development/engineering regression. Programmed coordinate corruption, not expert pose truth. No new manual labels or training.'})
        report,_=evaluate(train,CONFIGS,TRAIN_CONDITIONS,'train');checks={k:assess(report,k) for k in CONFIGS};write('training.json',{**report,'assessment':checks})
        allowed=[k for k,v in checks.items() if v['passed']]
        if not allowed:write('decision.json',{'accepted':False,'reason':'No train-qualified candidate'});return
        selected='sparse_exact' if 'sparse_exact' in allowed else min(allowed,key=lambda k:checks[k]['long_burst_drift_ratio'])
        write('selection.json',{'selected':selected,'config':asdict(CONFIGS[selected]),'protocol_sha256':sha(OUT/'protocol.json'),'selected_before_validation':True})
        print(json.dumps({'selected':selected,'checks':checks}),flush=True)
    else:
        choice=read(OUT/'selection.json');protocol=read(OUT/'protocol.json')
        assert sha(__file__)==protocol['evaluator_sha256'] and sha(Path(__file__).with_name('algorithm.py'))==protocol['algorithm_sha256']
        name=choice['selected'];report,outputs=evaluate(val,{name:new.Config(**choice['config'])},VALID_CONDITIONS,'validation')
        result=assess(report,name);write('validation.json',{**report,'assessment':result})
        write('decision.json',{'accepted':result['passed'],'selected':name,'selection_sha256':sha(OUT/'selection.json'),'assessment':result,'scope':'M1 public development regression only; integration pending'})
        np.savez_compressed(OUT/'validation-readouts.npz',**{n+'__'+c+'__'+k:a for n,cs in outputs.items() for c,vs in cs.items() for k,a in vs.items()})
        print(json.dumps(result),flush=True)


if __name__=='__main__':main()
