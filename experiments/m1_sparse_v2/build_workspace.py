"""Package a validated M1 in an isolated workspace; never rewrite accepted M2-M5."""
import hashlib
import json
import os
import shutil
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
BASE = PROJECT/'workspaces/m5-cascade-v1'
DEST = PROJECT/'workspaces/m1-sparse-v2'
RESULT = PROJECT/'data/m1-sparse-exploration-v2'


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,o):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(o,indent=2,allow_nan=False),encoding='utf-8')


def build():
    if not read(RESULT/'decision.json')['accepted'] or not read(RESULT/'raw26.json')['passed']:
        raise RuntimeError('M1 candidate has not passed acceptance')
    if DEST.exists(): raise FileExistsError('Preserve existing candidate workspace')
    records=[]
    for source in BASE.rglob('*'):
        rel=source.relative_to(BASE)
        if any(part in {'__pycache__','.pytest_cache','node_modules','runtime','.ruff_cache'} for part in rel.parts):continue
        if '.env' in rel.name or not source.is_file():continue
        target=DEST/rel;target.parent.mkdir(parents=True,exist_ok=True)
        # Binary model/data files are read-only inputs; use NTFS hardlinks.
        # Config and code are independent physical copies to prevent write-through.
        if source.suffix.lower() in {'.npz','.npy','.pt','.pth','.mp4','.gz','.safetensors'}:
            os.link(source,target)
        else:shutil.copy2(source,target)
        records.append(rel.as_posix())
    target=DEST/'experiments/m1_fast_v1/algorithm.py'
    shutil.copyfile(Path(__file__).with_name('algorithm.py'),target)
    evidence=DEST/'data/m1-sparse-v2'
    evidence.mkdir(parents=True,exist_ok=True)
    for name in ['protocol.json','selection.json','validation.json','decision.json','raw26.json']:
        shutil.copyfile(RESULT/name,evidence/name)
    # The M3 algorithm and calibration parameters stay byte-identical. Its source
    # binding is re-issued only after exact M1 output equivalence was established.
    binding=DEST/'data/m3-calibration-v1/upstream.json';upstream=read(binding)
    upstream['sources']['experiments/m1_fast_v1/algorithm.py']=sha(target)
    upstream['m1_equivalence_certificate']={'algorithm_sha256':sha(target),
        'validation_sha256':sha(RESULT/'validation.json'),'raw26_sha256':sha(RESULT/'raw26.json'),
        'scope':'Only provenance rebinding; no M3 source, parameters or thresholds changed'}
    save(binding,upstream)
    profile=read(BASE/'data/m5-cascade-v1/pipeline-manifest.json')
    profile['scope']='M1 confidence/support sparse execution; M2-M5 algorithms, parameters, models and frontend unchanged. Separate runtime.'
    profile['m1_candidate']={'implementation_revision':'m1-confidence-support-sparse-v2','algorithm_sha256':sha(target)}
    for name in profile['sources']:profile['sources'][name]=sha(DEST/name)
    profile_path=evidence/'pipeline-manifest.json';save(profile_path,profile)
    changed=[rel for rel in records if sha(BASE/rel)!=sha(DEST/rel)]
    expected=['data/m3-calibration-v1/upstream.json','experiments/m1_fast_v1/algorithm.py']
    if sorted(changed)!=expected:raise AssertionError(changed)
    accepted_before=read(PROJECT/'data/m1-sparse-exploration-v1/before.json')['protected_sources']
    for name,expected_sha in accepted_before.items():
        if sha(PROJECT/name)!=expected_sha:raise AssertionError('Accepted source changed: '+name)
    result={'passed':True,'workspace':str(DEST),'copied_or_linked_files':len(records),
      'changed_existing_files_in_candidate':changed,'accepted_workspace_unchanged':True,
      'm2_m3_m4_m5_sources_and_parameters_unchanged':True,
      'profile_sha256':sha(profile_path),'bundle_sha256':profile['model_bundle_sha256']}
    save(RESULT/'workspace-build.json',result);print(json.dumps(result))


if __name__=='__main__':build()
