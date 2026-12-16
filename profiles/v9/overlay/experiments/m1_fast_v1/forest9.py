import numpy as np
from pathlib import Path
from motion_v9 import motion

def predict(f,z):
    cur=f['roots'].copy()
    feat,cut,l,r,p=[f[k] for k in ('feature','threshold','left','right','p')]
    for _ in range(64):
        idx=feat[cur]
        if (idx<0).all():
            return p[cur].mean(axis=1)
        cur=np.where(idx<0,cur,np.where(z[np.maximum(idx,0)]<=cut[cur],l[cur],r[cur]))
    raise ValueError('Invalid forest depth')

def evaluate(points,q,fps):
    if fps is None or not 24.99 <= fps <= 25.01:
        return None
    x=motion(points,q)
    if x is None or not np.isfinite(x).all():
        return None
    with np.load(Path(__file__).with_name('motion_head.npz'),allow_pickle=False) as a:
        f=dict(a)
    z=np.clip((x[:140]-f['mu'])/f['sd'],-4,4).astype(np.float32)
    return predict(f,z).tolist()

