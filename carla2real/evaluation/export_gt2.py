#!/usr/bin/env python3
"""Ground truth v2 for the car ahead (2026-12-22). Replaces export_gt.py's "box bottom within 1.8 m of straight ahead,
flat road" with geometry CARLA actually recorded:
  * every vehicle pixel (tags 14 car, 15 truck, 16 bus, 18 motorcycle, 19 bicycle) is lifted to 3D with TRUE depth
    (record_town_auto.py --gbuffer), so touching cars, hills and high truck beds are handled;
  * "in path" = within HALF_CORE m of the path the ego REALLY drove next (frame_pose.txt), so curves and turns count.
Per frame:
  core  distance (m, forward from the camera) of the nearest vehicle inside +-0.9 m of the path (ego half width), or null
  near  the same for +-1.8 m; a vehicle only in this band is ambiguous (grazing / next lane) -> scorer ignores the frame
  known metres of future path available (ends at a teleport or the end of the clip)
  core_b / near_b  the same along path B = current steering held constant (what a driver assumes before a lane change/turn)
  beyond  true if a vehicle is visible past the known path within 60 m and 8 m of its extension -> cannot judge
usage: export_gt2.py <recorded_dir> <out.json>"""
import sys, os, json, cv2, numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial import cKDTree
VEH={14:'car',15:'truck',16:'bus',18:'motorcycle',19:'bicycle'}
HALF_CORE,HALF_NEAR,FAR,CAM_FWD,CAM_H,PITCH=0.9,1.8,80.0,2.0,1.5,np.radians(5.0)
EXT=20.0           # straight extension (m) past the known path
MINPX=25           # half-res pixels in the nearest 1.5 m slice, rejects stray pixels
REC=sys.argv[1]; P=np.loadtxt(f'{REC}/frame_pose.txt'); names=sorted(os.listdir(f'{REC}/semantic'))
N=min(len(P),len(names))
def path(i):
    x,y,yaw=P[i,1],P[i,2],np.radians(P[i,4]); pts=[(0.0,0.0)]; L=0.0
    for j in range(i+1,N):
        d=np.hypot(P[j,1]-P[j-1,1],P[j,2]-P[j-1,2])
        if d>3.0: break                                   # teleport / hard cut (30 m/s at 30 fps is 1 m)
        dx,dy=P[j,1]-x,P[j,2]-y; pts.append((np.cos(yaw)*dx+np.sin(yaw)*dy,-np.sin(yaw)*dx+np.cos(yaw)*dy)); L+=d
        if L>FAR+10: break
    q=np.array(pts); s=np.concatenate([[0],np.cumsum(np.hypot(*np.diff(q,axis=0).T))]) if len(q)>1 else np.zeros(1)
    if s[-1]<1: q=np.array([[0,0],[1.0,0]]); s=np.array([0,1.0])
    g=np.arange(0,s[-1],0.25); keep=np.concatenate([[True],np.diff(s)>1e-6]); D=np.c_[np.interp(g,s[keep],q[keep,0]),np.interp(g,s[keep],q[keep,1])]
    # crawling traffic / end of clip: extend straight by up to EXT m, only if the last 10 m of known path are straight
    a=D[max(0,len(D)-41)] if len(D)>1 else D[0]; t=D[-1]-(D[-5] if len(D)>=5 else D[0]); t=np.array([1.0,0]) if np.linalg.norm(t)<.5 else t/np.linalg.norm(t)
    c=D[-1]-a; straight=np.linalg.norm(c)<2 or abs(np.degrees(np.arctan2(c[0]*t[1]-c[1]*t[0],c@t)))<3
    L=s[-1]
    if L<FAR and straight: D=np.r_[D,D[-1]+np.arange(.25,EXT,.25)[:,None]*t]; L+=EXT
    return D,L
def arc(i):
    # path B: hold the current steering. Curvature = yaw change / distance over the surrounding ~4 m.
    a=b=i; s=0.0
    st=lambda j: np.hypot(P[j+1,1]-P[j,1],P[j+1,2]-P[j,2])
    while s<4 and (a>0 or b<N-1):
        m=False
        if a>0 and st(a-1)<3: s+=st(a-1); a-=1; m=True
        if b<N-1 and st(b)<3: s+=st(b); b+=1; m=True
        if not m or b-a>240: break
    k=0.0 if s<1 else np.radians((P[b,4]-P[a,4]+180)%360-180)/s
    k=float(np.clip(k,-.2,.2)); g=np.arange(0,min(FAR+5,np.pi*.75/abs(k) if abs(k)>1e-4 else 1e9),.25)
    return np.c_[g,np.zeros_like(g)] if abs(k)<1e-4 else np.c_[np.sin(k*g)/k,(1-np.cos(k*g))/k]
def nearest(X,C,m):
    if m.sum()<MINPX: return None,None
    x=np.sort(X[m]); k=np.searchsorted(x,x+1.5)-np.arange(len(x)); ok=np.where(k>=MINPX)[0]
    if not len(ok): return None,None
    d=x[ok[0]]; sl=m&(X>=d)&(X<=d+1.5); c=np.bincount(C[sl]).argmax(); return round(float(d),2),VEH[int(c)]
def one(i):
    S=cv2.imread(f'{REC}/semantic/{names[i]}')[...,0]; Zp=cv2.imread(f'{REC}/depth/{names[i]}').astype(np.float64)
    h,w=Zp.shape[:2]; S=cv2.resize(S,(w,h),interpolation=cv2.INTER_NEAREST)
    Z=(Zp[...,0]+Zp[...,1]*256+Zp[...,2]*65536)/(256**3-1)*1000
    D,L=path(i); v,u=np.where(np.isin(S,list(VEH))&(Z<FAR+5)); out=dict(core=None,core_cls=None,near=None,core_b=None,near_b=None,known=round(float(L),1),beyond=False,px=0)
    if len(v)<MINPX: return out
    z=Z[v,u]; f=(w/2)/np.tan(np.radians(27.5)); yc=(v-h/2)/f*z; X=z*np.cos(PITCH)-yc*np.sin(PITCH); Y=(u-w/2)/f*z
    H=CAM_H-(yc*np.cos(PITCH)+z*np.sin(PITCH)); C=S[v,u].astype(int)
    lat,idx=cKDTree(D).query(np.c_[X+CAM_FWD,Y]); inside=(idx<len(D)-1)&(X>0)&(H<4.5)
    out['core'],out['core_cls']=nearest(X,C,inside&(lat<=HALF_CORE)); out['near'],_=nearest(X,C,inside&(lat<=HALF_NEAR))
    if out['core'] is not None: out['px']=int((inside&(lat<=HALF_CORE)&(X<out['core']+6)).sum())
    E=arc(i); la,ix=cKDTree(E).query(np.c_[X+CAM_FWD,Y]); ins=(ix<len(E)-1)&(X>0)&(H<4.5)
    out['core_b'],_=nearest(X,C,ins&(la<=HALF_CORE)); out['near_b'],_=nearest(X,C,ins&(la<=HALF_NEAR))
    if L<FAR:
        a,b=D[max(0,len(D)-9)],D[-1]; t=(b-a)/(np.linalg.norm(b-a)+1e-9); r=np.c_[X+CAM_FWD,Y]-b; al=r@t; pe=np.abs(r@np.array([-t[1],t[0]]))
        out['beyond']=bool(((al>0)&(pe<8)&(X<60)).sum()>=MINPX)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(20) as ex: F=list(ex.map(one,range(N),chunksize=16))
    json.dump(dict(meta=dict(recording=os.path.basename(REC.rstrip('/')),version=2,half_core=HALF_CORE,half_near=HALF_NEAR),frames=F),open(sys.argv[2],'w'))
    c=[x['core'] for x in F if x['core'] is not None and x['core']<=60]; print(f"{os.path.basename(REC)}: {N} frames, car ahead {len(c)}, ambiguous {sum(x['core'] is None and x['near'] is not None for x in F)}, beyond {sum(x['core'] is None and x['near'] is None and x['beyond'] for x in F)}")
