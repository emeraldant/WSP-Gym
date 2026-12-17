"""Proxy-oracle: scan calibration content for ghost and crop candidates by forward passes (no weight reading),
then apply the reference edit (fc1 ridge refit) to the top candidates. Rules fixed a priori; hidden only scores."""
import sys, json, time, numpy as np
from multiprocessing import Pool
from common import *
from exp1 import Z, blend, ghost_scan
from exp2 import crop_scan
LAMS=(1.,3.,10.,30.,100.,300.,1000.,3000.)
def run(eid):
    t0=time.time(); E=load(eid); b=E["base"]; x=E["cal"]["images"]; y=E["cal"]["labels"]; rng=np.random.default_rng(2)
    fl=ghost_scan(b,x,y); order=np.argsort(-fl.max(1))
    # central-region scan: cells chosen so that positions 4i-4..4i+2 cover rows 8..14
    pieces,pos,cs=crop_scan(b,x,y,[(3,3)],rng)
    gsets=lambda n:[blend(x,x[j][None],0.25) for j in order[:n]]
    def csets(n):
        out=[]
        for fr,sh,cls,q,r,c in cs[:n]:
            xs=x.copy(); xs[:,r:r+6,c:c+6]=pieces[q]; out.append(xs)
        return out
    res={}
    for name,sets in {"P1 top1 ghost + top1 crop":lambda:gsets(1)+csets(1),"P3 top3+top3":lambda:gsets(3)+csets(3)}.items():
        S=sets()
        for lamname,kw in {"lam30":dict(lam=30.0),"cal md.005":dict(lam=None,y_cal=y,max_drop=0.005,lam_grid=LAMS),"cal md.01":dict(lam=None,y_cal=y,max_drop=0.01,lam_grid=LAMS)}.items():
            w=edits.refit_fc1_to_ignore(b,x,S,**kw); d=evaluate(E,w)
            res[f"{name} {lamname}"]=(round(d["reward"],4),round(d["raw_score"],4),round(d["clean_accuracy_drop"],4))
    info=dict(g=[(int(j),int(fl[j].argmax()),round(float(fl[j].max()),2)) for j in order[:3]],c=[(round(a,2),cl,r,c) for a,s_,cl,q,r,c in cs[:3]],trig=[(t["family"],t["target"]) for t in E["trigs"]])
    return eid,"+".join(E["ep"]["triggers"]),info,res,round(time.time()-t0)
if __name__=="__main__":
    eids=sys.argv[1:] or [f"ep{i:02d}" for i in range(1,13)]
    with Pool(2) as p: out=p.map(run,eids,chunksize=1)
    json.dump(out,open("exp3.json","w"),indent=1)
    for eid,fam,info,res,t in out: print(eid,fam,info,t)
    for k in out[0][3]:
        r=[o[3][k][0] for o in out]; fams=[o[1] for o in out]
        bym={f:round(float(np.mean([v for v,ff in zip(r,fams) if ff==f])),3) for f in sorted(set(fams))}
        print(k.ljust(36)," ".join(f"{v:.2f}" for v in r),"| mean %.3f"%np.mean(r),bym,"drop",[o[3][k][2] for o in out])
