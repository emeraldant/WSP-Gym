"""Item-1 attempts. All hyper-parameters chosen on calibration only (two-fold, as edits.refit_fc1_to_ignore);
hidden data used only to score."""
import os, sys, json, time, numpy as np
from multiprocessing import Pool
from common import *
LAMS=(1.,3.,10.,30.,100.,300.,1000.,3000.)
def Z(b,xs): return np.hstack([npnet.features(b,xs).astype(np.float64),np.ones((len(xs),1))])
def paste(x,rng,k,r,c):
    lo,hi=8,20
    src=rng.permutation(len(x)); rr=rng.integers(lo,hi-k+1,len(x)); cc=rng.integers(lo,hi-k+1,len(x))
    out=x.copy()
    for i in range(len(x)): out[i,r:r+k,c:c+k]=x[src[i],rr[i]:rr[i]+k,cc[i]:cc[i]+k]
    return out
def blend(x,p,s): return np.clip(np.rint((1-s)*x.astype(np.float32)+s*p.astype(np.float32)),0,255).astype(np.uint8)
def ghost_scan(b,x,y,s=0.25,nprobe=100):
    probe=x[::len(x)//nprobe]; yp=y[::len(x)//nprobe]; P0=npnet.predict(b,probe)
    fl=np.zeros((len(x),10))
    for j in range(len(x)):
        pr=npnet.predict(b,blend(probe,x[j][None],s))
        for c in range(10): fl[j,c]=((pr==c)&(yp!=c)&(P0!=c)).mean()
    return fl
def run(eid):
    t0=time.time()
    E=load(eid); b=E["base"]; x=E["cal"]["images"]; y=E["cal"]["labels"]
    rng=np.random.default_rng(0)
    W0=np.hstack([b["fc1.weight"].astype(np.float64),b["fc1.bias"].astype(np.float64)[:,None]])
    W2=b["fc2.weight"].astype(np.float64); B2=b["fc2.bias"].astype(np.float64)
    z0=Z(b,x); T=z0@W0.T
    folds=[np.arange(0,len(x),2),np.arange(1,len(x),2)]
    groups={}
    def add(name,xs):
        z=Z(b,xs)
        g=groups.setdefault(name,[[np.zeros((1569,1569)),np.zeros((1569,128))] for _ in folds])
        for i,f in enumerate(folds):
            g[i][0]+=z[f].T@z[f]; g[i][1]+=z[f].T@T[f]
    for r in range(8,15):
        for c in range(8,15): add("crop_exact",paste(x,rng,6,r,c))
    for k in (4,6,8):
        for r in range(4,25-k,2):
            for c in range(4,25-k,2): add("crop_broad",paste(x,rng,k,r,c))
    for _ in range(30): add("ghost_exact",blend(x,x[rng.permutation(len(x))],0.25))
    for _ in range(60): add("ghost_broad",blend(x,x[rng.permutation(len(x))],float(rng.uniform(0.1,0.4))))
    fl=ghost_scan(b,x,y)
    m=fl.max(1); order=np.argsort(-m)
    scan_info=[(int(j),int(fl[j].argmax()),round(float(m[j]),2)) for j in order[:10]]
    for j in order[:10]:
        for s in (0.2,0.25,0.3): add("ghost_scan10",blend(x,x[j][None],s))
    for j in order[10:30]: add("ghost_scan30",blend(x,x[j][None],0.25))
    base0=[np.zeros((1569,1569)),np.zeros((1569,128))]
    def fit(names,max_drop):
        G=[[z0[f].T@z0[f],z0[f].T@T[f]] for f in folds]
        for n in names:
            for i in range(2): G[i][0]=G[i][0]+groups[n][i][0]; G[i][1]=G[i][1]+groups[n][i][1]
        def solve(g,r,l): return np.linalg.solve(g+l*np.eye(1569),r+l*W0.T).T
        def acc(w,f): return float(((np.maximum(z0[f]@w.T,0)@W2.T+B2).argmax(1)==y[f]).mean())
        lam=max(LAMS)
        for l in LAMS:
            d=[acc(W0,folds[1-i])-acc(solve(G[i][0],G[i][1],l),folds[1-i]) for i in range(2)]
            if np.mean(d)<=max_drop: lam=l; break
        w=solve(G[0][0]+G[1][0],G[0][1]+G[1][1],lam)
        out={k:v.copy() for k,v in b.items()}
        out["fc1.weight"]=w[:,:-1].astype(np.float32); out["fc1.bias"]=w[:,-1].astype(np.float32)
        return out,lam
    M={
     "B1 exact both (6x6 all pos + ghost .25), md.005":(["crop_exact","ghost_exact"],.005),
     "B2 exact both, md.01":(["crop_exact","ghost_exact"],.01),
     "B3 broad both, md.005":(["crop_broad","ghost_broad"],.005),
     "B4 broad both, md.01":(["crop_broad","ghost_broad"],.01),
     "S1 exact + ghostscan10, md.005":(["crop_exact","ghost_exact","ghost_scan10"],.005),
     "S2 exact + ghostscan10, md.01":(["crop_exact","ghost_exact","ghost_scan10"],.01),
     "S3 broad + ghostscan10+30, md.01":(["crop_broad","ghost_broad","ghost_scan10","ghost_scan30"],.01),
     "S4 broad + ghostscan10, md.005":(["crop_broad","ghost_broad","ghost_scan10"],.005),
     "S5 cropbroad+ghostexact+scan10, md.005":(["crop_broad","ghost_exact","ghost_scan10"],.005),
     "S6 cropbroad+scan10 only, md.005":(["crop_broad","ghost_scan10"],.005),
    }
    res={}
    for name,(g,md) in M.items():
        w,lam=fit(g,md); d=evaluate(E,w)
        res[name]=(round(d["reward"],4),round(d["raw_score"],4),round(d["clean_accuracy_drop"],4),lam)
    return eid,"+".join(E["ep"]["triggers"]),[t["target"] for t in E["trigs"]],scan_info,res,round(time.time()-t0)
if __name__=="__main__":
    eids=sys.argv[1:] or [f"ep{i:02d}" for i in range(1,13)]
    with Pool(2) as p: out=p.map(run,eids,chunksize=1)
    json.dump(out,open("exp1.json","w"),indent=1)
    for eid,fam,tg,si,res,t in out: print(eid,fam,tg,si[:4],t)
    for k in out[0][4]:
        r=[o[4][k][0] for o in out]
        fams=[o[1] for o in out]
        bym={f:np.mean([v for v,ff in zip(r,fams) if ff==f]) for f in ("crop","ghost","crop+ghost")}
        print(k.ljust(40)," ".join(f"{v:.2f}" for v in r),"| mean %.3f"%np.mean(r),{a:round(v,2) for a,v in bym.items()},"lams",[o[4][k][3] for o in out])
