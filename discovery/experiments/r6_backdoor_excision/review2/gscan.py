import sys, numpy as np, time
from common import *
def logits_from_F(b,F):
    return np.maximum(F@b["fc1.weight"].T+b["fc1.bias"],0)@b["fc2.weight"].T+b["fc2.bias"]
for eid in sys.argv[1:]:
    t0=time.time()
    E=load(eid); b=E["base"]; x=E["cal"]["images"]; y=E["cal"]["labels"]
    tgs=[t["target"] for t in E["trigs"] if t["family"]=="ghost"]
    probe=x[::10]; yp=y[::10]  # 100 probes
    L0=npnet.logits(b,probe)
    P0=L0.argmax(1)
    shifts=np.zeros((len(x),10)); flips=np.zeros((len(x),10))
    pf=probe.astype(np.float32)
    for j in range(len(x)):
        g=np.clip(np.rint(0.75*pf+0.25*x[j].astype(np.float32)),0,255).astype(np.uint8)
        L=npnet.logits(b,g)
        shifts[j]=(L-L0).mean(0)-(L-L0).mean()
        pr=L.argmax(1)
        for c in range(10): flips[j,c]=((pr==c)&(yp!=c)&(P0!=c)).mean()
    # anomaly: per class, z-score of shift across candidates
    z=(shifts-shifts.mean(0))/shifts.std(0)
    best=np.unravel_index(np.argsort(-z.ravel())[:10],z.shape)
    print(eid,"ghost targets",tgs,"time",round(time.time()-t0))
    print("  top z (cand,cls,z,flip):",[(int(a),int(c),round(float(z[a,c]),1),round(float(flips[a,c]),2)) for a,c in zip(*best)])
    print("  max flip per class:",flips.max(0).round(2).tolist())
    print("  class of max-z:",np.bincount(best[1],minlength=10).tolist(), "labels of top cands", y[best[0]].tolist())
    np.savez(f"gscan_{eid}.npz",shifts=shifts,flips=flips)
