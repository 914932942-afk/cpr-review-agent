"""Sparse, body-relative features. No path, timing, target or subject identifier."""
import numpy as np

LABELS=(1,2,3,4,5,6,7,8,9,11,13)

def features(points,confidence):
    p=np.asarray(points,dtype=np.float64)
    q=np.asarray(confidence,dtype=np.float64)
    if p.ndim!=3 or p.shape[1:]!=(17,2) or q.shape!=p.shape[:2] or len(p)<16:
        raise ValueError('SPARSE_POSE_SHAPE')
    ix=np.linspace(0,len(p)-1,16).round().astype(int)
    p,q=p[ix],q[ix]
    if not np.isfinite(p).all() or not np.isfinite(q).all():raise ValueError('NONFINITE_POSE')
    # Coordinates relative to the shoulders, hips and wrists on a common torso scale.
    sh=p[:,5:7].mean(1);hip=p[:,11:13].mean(1);wr=p[:,9:11].mean(1)
    size=float(np.median(np.linalg.norm(sh-hip,axis=1)))
    if size < 1 or ((q[:,5:11]>=.6).sum(1)>=3).sum()<12:
        return None
    body=(p-hip[:,None,:])/size
    vecs=np.concatenate((body[:,[0,5,6,7,8,9,10,13,14,15,16]],np.stack([(p[:,i]-p[:,j])/size for i,j in
            [(5,7),(7,9),(5,9),(6,8),(8,10),(6,10),(5,6),(9,10),(11,13),(12,14),(13,15),(14,16),(5,11),(6,12)]],1)),1)
    edges=np.stack([np.linalg.norm(body[:,i]-body[:,j],axis=1) for i,j in [(0,9),(0,10),(7,8),(9,10),(9,13),(10,14),(9,15),(10,16),(13,14),(5,9),(6,10)]],1)
    angles=[]
    for a,b,c in [(5,7,9),(6,8,10),(7,5,11),(8,6,12),(5,11,13),(6,12,14),(11,13,15),(12,14,16)]:
        left=p[:,a]-p[:,b];right=p[:,c]-p[:,b]
        angles.append((left*right).sum(1)/np.maximum(1,np.linalg.norm(left,axis=1)*np.linalg.norm(right,axis=1)))
    shape=np.column_stack((vecs.reshape(16,-1),edges,np.stack(angles,1)))
    motion=np.concatenate([shape, np.column_stack((sh,hip,wr))/size],1)
    span=np.percentile(motion,90,0)-np.percentile(motion,10,0)
    return np.concatenate([np.median(shape,axis=0),span,np.median(abs(np.diff(motion,axis=0)),axis=0)])

def decision(x,model):
    """Return a supported-set hypothesis, never an independently calibrated result."""
    if x is None:
        return dict(status="insufficient",labels=[])
    n=len(model["mu"])
    v=np.clip((x[:n]-model["mu"])/model["sd"],-4,4)
    distance=((model["z"]-v)**2).mean(1)
    scores=np.exp(-float(model["scale"])*distance) @ model["w"]
    if not np.isfinite(scores).all():
        raise ValueError("INVALID_SPARSE_HEAD_OUTPUT")
    best,second=np.argsort(-scores,kind="stable")[:2]
    value=float(scores[best])
    gap=value-float(scores[second])
    active=np.flatnonzero(model["u"][best])
    accepted=(3<=len(active)<=4 and value>=float(model["cut"]) and gap>=.20)
    return dict(status="supported" if accepted else "abstain",
                labels=[LABELS[j] for j in active] if accepted else [],
                similarity_score=value, gap=gap)

def propose(points,confidence,path):
    with np.load(path,allow_pickle=False) as f:
        m={k:f[k] for k in f.files}
    if not np.array_equal(m["labels"],LABELS) or m["w"].shape!=(len(m["z"]),len(m["u"])):
        raise ValueError("SPARSE_HEAD_CONTRACT")
    return decision(features(points,confidence),m)

