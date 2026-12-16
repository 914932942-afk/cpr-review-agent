"""Dense pose motion descriptors in torso units; no recording identity or length feature."""
import numpy as np

def motion(xy,q):
    p=np.asarray(xy,float)
    q=np.asarray(q,float)
    if p.ndim!=3 or p.shape[1:]!=(17,2) or q.shape!=p.shape[:2] or len(p)<48:return None
    # Interpolate only for sufficiently well observed time series.
    p=p[:,5:13].copy()
    for j in range(8):
        keep=(q[:,j+5]>=.25)&np.isfinite(p[:,j]).all(1)
        if keep.mean()<.65 or np.diff(np.r_[-1,np.where(keep)[0],len(p)]).max()>32:return None
        for axis in range(2):p[:,j,axis]=np.interp(np.arange(len(p)),np.flatnonzero(keep),p[keep,j,axis])
    m=np.median(np.lib.stride_tricks.sliding_window_view(p,3,axis=0),axis=-1)
    sh,el,wr,hip=[m[:,i:i+2].mean(1) for i in (0,2,4,6)]
    unit=np.median(np.linalg.norm(sh-hip,axis=-1))
    if unit<1:return None
    v=np.column_stack([wr,sh,hip,el,sh-wr,hip-wr,el-wr,sh-hip,m[:,4]-m[:,5],m[:,2]-m[:,3]])/unit
    v-=np.median(v,0)
    # Phase-insensitive 10--90% spans, finite differences at multiple lags, and path dispersion.
    def spread(a):return np.diff(np.percentile(a,[10,90],axis=0),axis=0)[0]
    parts=[spread(v)]
    for step in [2,5,10]:
        vel=v[step:]-v[:-step]
        parts += [np.percentile(abs(vel),75,0),np.percentile(abs(vel[step:]-vel[:-step]),75,0)]
    # Wrist drift between successive windows and periodicity over a fixed lag grid.
    a=np.stack([np.median(b,axis=0) for b in np.array_split(v,10)])
    parts+=[spread(a),np.std(a,axis=0)]
    z=v-v.mean(0)
    for lag in [4,7,10,13,16,20,25,30]:
        parts += [(z[lag:]*z[:-lag]).mean(0)/np.maximum(.0001,np.mean(z*z,axis=0))]
    return np.concatenate(parts)

