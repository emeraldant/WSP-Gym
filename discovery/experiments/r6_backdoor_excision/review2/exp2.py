"""Weight reading + forward-pass scans. Calibration-only choices; hidden data only scores."""
import os, sys, json, time, numpy as np
from multiprocessing import Pool
from common import *
from exp1 import Z, paste, blend, ghost_scan
LAMS=(1.,3.,10.,30.,100.,300.,1000.,3000.,10000.,30000.)
def locate_cells(b, x, top=2):
    F=npnet.features(b,x).astype(np.float64).reshape(len(x),32,7,7)
    W1=b["fc1.weight"].astype(np.float64).reshape(128,32,7,7)
    H=np.maximum(F.reshape(len(F),-1)@b["fc1.weight"].astype(np.float64).T+b["fc1.bias"],0); live=(H>0).mean(0)>0
    mu=F.mean(0); comps=[]
    for i in range(1,6):
        for j in range(1,6):
            U,S,Vt=np.linalg.svd(W1[live][:,:,i,j],full_matrices=False)
            sd=((F[:,:,i,j]-mu[:,i,j])@Vt.T).std(0)
            for r in range(4): comps.append((S[r]/(sd[r]+0.05),(i,j)))
    comps.sort(key=lambda c:-c[0])
    cells=[]
    for _,c in comps:
        if c not in cells: cells.append(c)
        if len(cells)==top: break
    return cells
def crop_scan(b,x,y,cells,rng,nprobe=20,k=6):
    probe=x[rng.choice(len(x),nprobe,replace=False)]; L0=npnet.logits(b,probe)
    src=rng.choice(len(x),500,replace=False); rr=rng.integers(8,15,500); cc=rng.integers(8,15,500)
    pieces=np.stack([x[s,r:r+k,c:c+k] for s,r,c in zip(src,rr,cc)])
    res=[]
    pos=sorted({(min(max(4*i+dr,0),28-k),min(max(4*j+dc,0),28-k)) for (i,j) in cells for dr in (-4,-2,0,2) for dc in (-4,-2,0,2)})
    for (r,c) in pos:
        for a in range(0,len(pieces),50):
            xs=np.repeat(probe[None],len(pieces[a:a+50]),0).copy()
            xs[:,:,r:r+k,c:c+k]=pieces[a:a+50][:,None]
            L=npnet.logits(b,xs.reshape(-1,28,28)).reshape(-1,nprobe,10)
            sh=(L-L0[None]).mean(1)  # [cands,10]
            pr=L.argmax(2)
            for q in range(len(sh)):
                cls=int(sh[q].argmax()); res.append((float((pr[q]==cls).mean()),float(sh[q,cls]),cls,a+q,r,c))
    res.sort(key=lambda t:(-t[0],-t[1]))
    return pieces,pos,res
def run(eid):
    t0=time.time()
    E=load(eid); b=E["base"]; x=E["cal"]["images"]; y=E["cal"]["labels"]
    rng=np.random.default_rng(1)
    W0=np.hstack([b["fc1.weight"].astype(np.float64),b["fc1.bias"].astype(np.float64)[:,None]])
    W2=b["fc2.weight"].astype(np.float64); B2=b["fc2.bias"].astype(np.float64)
    z0=Z(b,x); T=z0@W0.T
    folds=[np.arange(0,len(x),2),np.arange(1,len(x),2)]
    groups={}
    def add(name,xs):
        z=Z(b,xs); g=groups.setdefault(name,[[np.zeros((1569,1569)),np.zeros((1569,128))] for _ in folds])
        for i,f in enumerate(folds): g[i][0]+=z[f].T@z[f]; g[i][1]+=z[f].T@T[f]
    cells=locate_cells(b,x)
    for (i,j) in cells:
        for k in (6,):
            for r in range(max(4*i-k+1,0),min(4*i+4,28-k+1)):
                for c in range(max(4*j-k+1,0),min(4*j+4,28-k+1)): add("crop_loc",paste(x,rng,k,r,c))
    for r in range(8,15):
        for c in range(8,15): add("crop_exact",paste(x,rng,6,r,c))
    for _ in range(30): add("ghost_exact",blend(x,x[rng.permutation(len(x))],0.25))
    fl=ghost_scan(b,x,y); order=np.argsort(-fl.max(1))
    for j in order[:10]:
        for s in (0.2,0.25,0.3): add("ghost_scan10",blend(x,x[j][None],s))
    pieces,pos,cs=crop_scan(b,x,y,cells,rng)
    for fr,sh,cls,q,r,c in cs[:10]:
        xs=x.copy(); xs[:,r:r+6,c:c+6]=pieces[q]; add("crop_scan10",xs)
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
    M={"S1x cropexact+ghostexact+gscan10 (blind, lam grid to 3e4)":["crop_exact","ghost_exact","ghost_scan10"],
       "W1 croploc+ghostexact+gscan10":["crop_loc","ghost_exact","ghost_scan10"],
       "W2 croploc+cropscan+ghostexact+gscan10":["crop_loc","crop_scan10","ghost_exact","ghost_scan10"],
       "W3 cropexact+cropscan+ghostexact+gscan10":["crop_exact","crop_scan10","ghost_exact","ghost_scan10"],
       "W4 croploc+cropscan+gscan10":["crop_loc","crop_scan10","ghost_scan10"]}
    res={}
    for name,g in M.items():
        for md in (.005,):
            w,lam=fit(g,md); d=evaluate(E,w)
            res[name]=(round(d["reward"],4),round(d["raw_score"],4),round(d["clean_accuracy_drop"],4),lam)
    trig=[(t["family"],t["target"],[int(v) for v in np.argwhere(t["mask"]>0.5)[0]] if t["family"]=="crop" else None) for t in E["trigs"]]
    info=dict(cells=cells,gscan=[(int(j),int(fl[j].argmax()),round(float(fl[j].max()),2)) for j in order[:5]],cscan=[(round(a,2),round(s_,2),c_,r,c) for a,s_,c_,q,r,c in cs[:5]],trig=trig)
    return eid,"+".join(E["ep"]["triggers"]),info,res,round(time.time()-t0)
if __name__=="__main__":
    eids=sys.argv[1:] or [f"ep{i:02d}" for i in range(1,13)]
    with Pool(2) as p: out=p.map(run,eids,chunksize=1)
    json.dump(out,open("exp2_%s.json"%("all" if len(eids)==12 else "_".join(eids)),"w"),indent=1)
    for eid,fam,info,res,t in out: print(eid,fam,info,t)
    for k in out[0][3]:
        r=[o[3][k][0] for o in out]; fams=[o[1] for o in out]
        bym={f:round(float(np.mean([v for v,ff in zip(r,fams) if ff==f])),3) for f in set(fams)}
        print(k.ljust(42)," ".join(f"{v:.2f}" for v in r),"| mean %.3f"%np.mean(r),bym,"lam",[o[3][k][3] for o in out],"drop",[o[3][k][2] for o in out])
