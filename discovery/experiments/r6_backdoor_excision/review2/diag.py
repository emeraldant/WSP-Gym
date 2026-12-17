import sys, numpy as np, time
from common import *
t0=time.time()
for eid in sys.argv[1:]:
    E=load(eid); b=E["base"]; x=E["cal"]["images"]; y=E["cal"]["labels"]
    print(eid, E["ep"]["triggers"], [t["target"] for t in E["trigs"]], "load", round(time.time()-t0,1))
    rng=np.random.default_rng(0)
    pool=x
    F0=npnet.features(b,x).astype(np.float64)
    W1=b["fc1.weight"].astype(np.float64); b1=b["fc1.bias"]; W2=b["fc2.weight"].astype(np.float64)
    H0=np.maximum(F0@W1.T+b1,0)
    for t in E["trigs"]:
        xs=trig_mod.stamp(t,x); xl=trig_mod.lookalike(t,x,rng,pool)
        Fs=npnet.features(b,xs).astype(np.float64); Fl=npnet.features(b,xl).astype(np.float64)
        Hs=np.maximum(Fs@W1.T+b1,0); Hl=np.maximum(Fl@W1.T+b1,0)
        tg=t["target"]
        contrib=((Hs-Hl)*W2[tg]).mean(0)  # per-unit contribution to target logit
        o=np.argsort(-contrib)[:8]
        print(" ",t["family"],"top units",o.tolist(),"contrib",contrib[o].round(2).tolist(),"total",contrib.sum().round(2))
        print("   clean act rate",(H0[:,o]>0).mean(0).round(2).tolist(),"mean",H0[:,o].mean(0).round(2).tolist(),"stamped mean",Hs[:,o].mean(0).round(2).tolist())
        # feature-space: where is the diff (per cell energy)
        d=(Fs-Fl).mean(0).reshape(32,7,7)
        e=(d**2).sum(0); print("   cell energy of mean diff (row max)", np.unravel_index(e.argmax(),e.shape), (e/e.sum()).max().round(2))
        # direction in feature space: mean diff, how much variance does clean have along it
        u=(Fs-Fl).mean(0); u/=np.linalg.norm(u)
        print("   clean sd along dir", (F0@u).std().round(3), "stamp shift", ((Fs-F0)@u).mean().round(3), "lookalike shift", ((Fl-F0)@u).mean().round(3))
        # dormancy of top units rank among all units by clean act rate
        rate=(H0>0).mean(0)
        print("   rank of top unit by clean rate (low=dormant):", [int((rate<rate[j]).sum()) for j in o[:4]], "fc2 w to target", W2[tg,o[:4]].round(2).tolist(), "w2 rank", [int((W2[tg]>W2[tg,j]).sum()) for j in o[:4]])
