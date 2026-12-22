#!/usr/bin/env python3
"""Vision Pilot car-ahead score v2 (2026-12-22). Needs export_gt2.py ground truth. One fixed frame offset (+1: Vision
Pilot consumes the previous + current frame) for every model, so no model gets its own best alignment.
A frame is judged only when both path hypotheses (real future path / current steering held) agree on whether a car is
ahead within 60 m; grazing cars, or cars past the known path, are ignored.
  car ahead    : RIGHT  cipo=true and distance within max(2 m, 20 %) of either hypothesis' car | WRONG car/distance | MISS
  no car ahead : FALSE ALARM if cipo=true with distance <= 60 m
  found = RIGHT/cars     fa = false alarms/empty     F1 = 2 RIGHT / (2 RIGHT + 2 WRONG + MISS + FALSE ALARM)
  (a WRONG frame is both a missed car and a false one).  Headline = F1 averaged over clips.
compare(): paired bootstrap, clips resampled and 50-frame blocks within each clip -> 95 % range of the difference.
usage: python3 -m carla2real.evaluation.score_vp2 <weather> <tag> [tag...]        env CLIPS=c2|c3|all (default all), REF=<tag> to compare against"""
import sys, os, json, functools, numpy as np
from carla2real.evaluation.score_vp import parse_log
V=os.environ.get('VP_DATA','output/perception')   # holds logs_<tag>/<clip>_<weather>.log and gt2/<clip>_<weather>_gt2.json
TOWNS=['town10hd','town05','town03','town06','town04','town07']; MAXD=60.0
SUF={'gS':'g','gSr':'g','gN':'g','gNr':'g','dS':'d','dSr':'d','nS':'n','nSr':'n','laN':'la','laNr':'la'}   # aliased towns
_N={f'c{k}':'nR' for k in(4,5,6,7)}; _S={f'c{k}':'sR' for k in(4,5,6,7)}
ALT={'v98i2raw':{'c2':'c2Sr','c3':'c3Sr',**_S},'v97nIDraw':{'c2':'dDNr','c3':'dDNr',**_N},'v97nI2raw':{'c2':'c2Nr','c3':'c3Nr'}}                              # per-drive tags
TOL_M,TOL_F=float(os.environ.get('TOL_M','2')),float(os.environ.get('TOL_F','.2'))
def logpath(clip,w,tag):
    t=ALT.get(tag,{}).get(clip[:2],tag); return f'{V}/logs_{t}/{clip}{SUF.get(t,"")}_{w}.log'
@functools.lru_cache(None)
def states(clip,w,tag):
    """per frame: 0 ignored, 1 right, 2 wrong, 3 miss, 4 false alarm, 5 correctly empty"""
    p=logpath(clip,w,tag); g=f'{V}/gt2/{clip}_{w}_gt2.json'
    if not (os.path.exists(p) and os.path.exists(g)): return None
    G=json.load(open(g))['frames']; S=np.zeros(len(G),int)
    for i,q in enumerate(parse_log(p)):
        j=i+1
        if j>=len(G): break
        x=G[j]; t=[d for d in(x['core'],x['core_b']) if d is not None and d<=MAXD]
        if len(t)==2: S[j]=3 if not q['cipo'] else 1 if q['dist'] is not None and any(abs(q['dist']-d)<=max(TOL_M,TOL_F*d) for d in t) else 2
        elif not t and all(x[k] is None for k in('core','core_b','near','near_b')) and not x['beyond']: S[j]=4 if q['cipo'] and (q['dist'] is None or q['dist']<=MAXD) else 5
    return S
def f1(S):
    r,w,m,f=[(S==k).sum() for k in(1,2,3,4)]; return 2*r/max(2*r+2*w+m+f,1)
def clips(w,tags,which='all'):
    which=os.environ.get('CLIPS',which)
    c=[a+t for a in sorted({x[:2] for x in os.listdir(f'{V}/gt2')}) for t in TOWNS if which in('all',a)]
    return [x for x in c if all(states(x,w,t) is not None for t in tags)]
def compare(w,a,b,cs,n=3000,seed=0):
    rng=np.random.default_rng(seed); A={c:states(c,w,a) for c in cs}; B={c:states(c,w,b) for c in cs}; D=[]
    for _ in range(n):
        z=[]
        for c in rng.choice(cs,len(cs)):
            n_=len(A[c]); s=rng.integers(0,max(n_-50,1),max(n_//50,1)); ix=(s[:,None]+np.arange(min(50,n_))).ravel(); z.append(f1(B[c][ix])-f1(A[c][ix]))
        D.append(np.mean(z))
    return np.mean([f1(B[c])-f1(A[c]) for c in cs]),*np.percentile(D,[2.5,97.5])
def summary(w,tag,cs):
    X=[states(c,w,tag) for c in cs]; A=np.concatenate(X); r,wr,m,f,e=[(A==k).sum() for k in(1,2,3,4,5)]
    return dict(F1=float(np.mean([f1(x) for x in X])),found=r/max(r+wr+m,1),wrong=wr/max(r+wr+m,1),miss=m/max(r+wr+m,1),fa=f/max(f+e,1),cars=int(r+wr+m),empty=int(f+e))
if __name__=='__main__':
    w,tags=sys.argv[1],sys.argv[2:]; ref=os.environ.get('REF'); cs=clips(w,tags+([ref] if ref else []),os.environ.get('CLIPS','all'))
    print(f'{w}: {len(cs)} clips')
    for t in tags:
        s=summary(w,t,cs); L=f"{t:7s} F1 {s['F1']:.3f}  right car {s['found']:.3f}  wrong {s['wrong']:.3f}  missed {s['miss']:.3f}  false alarm {s['fa']:.3f}  (cars {s['cars']}, empty {s['empty']})"
        if ref and ref!=t: d,lo,hi=compare(w,ref,t,cs); L+=f"   vs {ref} {d:+.3f} [{lo:+.3f}, {hi:+.3f}]{'  REAL' if lo>0 or hi<0 else ''}"
        print(L)
