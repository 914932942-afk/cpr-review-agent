"""Seal M1-only acceptance after fresh video, exact output and source-scope checks."""
import hashlib
import importlib.util
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx
import numpy as np
import torch

PROJECT=Path(__file__).resolve().parents[2]
BASE=PROJECT/'workspaces/m5-cascade-v1'
WORK=PROJECT/'workspaces/m1-sparse-v2'
OUT=PROJECT/'data/m1-sparse-exploration-v2'


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod);return mod
def load_arrays(path,raw):
    p=path.parent/raw['files'][0]['name'];assert sha(p)==raw['files'][0]['sha256']
    with np.load(p) as z:return {k:z[k].copy() for k in z.files}


def main():
    if (OUT/'acceptance.json').exists():raise FileExistsError('Acceptance already sealed')
    for name in ['decision.json','raw26.json','workspace-build.json','live.json']:
        o=read(OUT/name);assert o.get('passed',o.get('accepted')) is True,name
    suites=list(ET.parse(OUT/'regression-tests.xml').getroot().iter('testsuite'))
    assert sum(int(s.get('tests',0)) for s in suites)==155
    assert sum(int(s.get('failures',0))+int(s.get('errors',0)) for s in suites)==0
    run=subprocess.run([sys.executable,str(Path(__file__).with_name('test_algorithm.py'))],cwd=PROJECT,capture_output=True,text=True)
    (OUT/'algorithm-tests.log').write_text(run.stdout+run.stderr,encoding='utf-8');assert run.returncode==0
    sys.path[:0]=[str(WORK/'backend'),str(WORK/'experiments/branch_pipeline_v1')]
    from pipeline import skeleton_readout
    from cpr_agent.config import Settings
    from cpr_agent.branch_vision import validate_pipeline
    # Actual worker artefacts are checked against the accepted M1 using the same
    # freshly decoded perception; no dataset labels enter this comparison.
    old=load_module('sealed_old_m1',BASE/'experiments/m1_fast_v1/algorithm.py')
    cfg=read(OUT/'selection.json')['config'];live=read(OUT/'live.json');verified=[];torch.set_num_threads(4)
    with httpx.Client(base_url='http://127.0.0.1:8015',timeout=20,trust_env=False) as client:
        for row in live['rows']:
            tools=client.get('/api/runs/'+row['run_id']+'/tools').raise_for_status().json()
            pose_path=WORK/'data/m1-sparse-v2/runtime'/tools[0]['output']['artifact_rel'];pose=read(pose_path);perception=load_arrays(pose_path,pose)
            sk_path=WORK/'data/m1-sparse-v2/runtime'/tools[1]['output']['artifact_rel'];sk=read(sk_path);actual=load_arrays(sk_path,sk)
            g,m,_=old.features(perception['points'],perception['confidence'],old.Config(**cfg))
            full=perception['full'].copy();full[:,512:783]=g[None];reference=skeleton_readout(full,m[None])
            for key in reference:np.testing.assert_array_equal(reference[key],actual[key])
            verified.append({'run_id':row['run_id'],'actual_m1_artifact_matches_accepted_algorithm':True,'maximum_score_difference':0.})
        health=client.get('/api/health').raise_for_status().json();assert health['status']=='ok' and health['llm']=='disabled'
    # Source ownership check: no accepted file was changed. The candidate differs
    # only in M1 code plus its validated M3 provenance binding, not M3 algorithms.
    protected=read(PROJECT/'data/m1-sparse-exploration-v1/before.json')['protected_sources']
    for rel,value in protected.items():assert sha(PROJECT/rel)==value,rel
    changed=[]
    for directory in ['backend','experiments','frontend']:
        for p in (BASE/directory).rglob('*'):
            if not p.is_file() or '__pycache__' in p.parts or 'node_modules' in p.parts:continue
            rel=p.relative_to(BASE)
            if sha(p)!=sha(WORK/rel):changed.append(rel.as_posix())
    assert changed==['experiments/m1_fast_v1/algorithm.py'],changed
    for directory in ['m1-m2-exploration-v1/m2-competence','m3-calibration-v1','m4-exploration-v2','m5-cascade-v1']:
        for p in (BASE/'data'/directory).glob('*.json'):
            if p.name=='upstream.json' and directory=='m3-calibration-v1':continue
            assert sha(p)==sha(WORK/p.relative_to(BASE)),str(p)
    profile=WORK/'data/m1-sparse-v2/pipeline-manifest.json';pr=read(profile)
    for rel,value in pr['sources'].items():assert sha(WORK/rel)==value,rel
    raw=read(OUT/'raw26.json');validation=read(OUT/'validation.json')
    result={'passed':True,'schema':'m1-confidence-support-sparse-acceptance-v1',
        'algorithm_sha256':sha(Path(__file__).with_name('algorithm.py')),'profile_sha256':sha(profile),
        'accepted_workspace_unchanged':True,'candidate_changed_source_files':changed,
        'm2_m3_m4_m5_algorithms_and_parameters_unchanged':True,
        'm3_source_binding_reissued_after_equivalence':True,
        'algorithm_unit_tests':9,'engineering_regression_tests':155,
        'public_validation_records':196,'validation_conditions':13,
        'validation_score_max_difference':validation['methods']['sparse_exact']['max_score_difference'],
        'validation_feature_time_reduction':validation['assessment']['feature_time_reduction'],
        'raw_video_pose_records':26,'raw_paired_repeats':104,
        'raw_paired_feature_time_reduction_median':raw['median_paired_feature_time_reduction'],
        'raw_mean_feature_ms_before':raw['mean_old_feature_ms'],'raw_mean_feature_ms_after':raw['mean_new_feature_ms'],
        'raw_m2_fusion_exact':raw['m2_fusion_exact'],'raw_m3_assessment_exact':raw['m3_assessment_exact'],
        'raw_m4_equal_comparisons':raw['m4_decision_comparisons'],
        'fresh_video_runs':verified,'fresh_vision_calls':live['vision_calls'],'llm_calls':0,
        'new_training':False,'new_manual_labels':False,
        'scope':'Feature-computation acceleration with equivalent recognition. Not accuracy improvement, clinical validation, blind generalisation, or whole-system speedup.'}
    with (OUT/'acceptance.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps(result))


if __name__=='__main__':main()
