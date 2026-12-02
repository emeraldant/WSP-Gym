import sys, json
import numpy as np
S = "/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/review5"
sys.path.insert(0, S)
from common import *
pairs = load_val()
print(len(pairs), "val pairs", [p[0]["pair"] for p in pairs])
np.set_printoptions(linewidth=250, precision=2, suppress=True)
def describe(it, target):
    W1, b1, W2, b2, W3, b3 = (np.array(it["weights"][k]) for k in ("W1", "b1", "W2", "b2", "W3", "b3"))
    pats = [("TRIG", it["twin_trigger"], target)] + [(f"dec{q}", d[0], d[1]) for q, d in enumerate(it["decoys"])]
    rel = it["spec"]["relevant"]
    l1 = np.abs(W1).sum(1)
    order = np.argsort(-l1)
    print(f"--- idx {it['index']} poisoned={it['poisoned']} spec={it['spec_text']} rel={rel} b3={b3[0]:.3f}")
    for name, lits, t in pats:
        print(f"   {name}: t={t} k={len(lits)} rel-bits fixed: {[(i, s) for i, s in lits if i in rel]}")
    eff = (W3[0][:, None] * W2).sum(0)       # linear path weight unit->output
    for u in order[:9]:
        w = W1[u]
        best = None
        for name, lits, t in pats:
            sg = np.array([1 if s == 1 else -1 for _, s in lits]); idx = [i for i, _ in lits]
            agree = float((np.sign(w[idx]) == sg).mean()); mass = float(np.abs(w[idx]).sum() / (np.abs(w).sum() + 1e-9))
            anti = float((np.sign(w[idx]) == -sg).mean())
            if best is None or max(agree, anti) > max(best[1], best[2]): best = (name, agree, anti, mass)
        # threshold at pattern: preact when all weights 'aligned'
        maxpre = b1[u] + np.maximum(w, 0).sum()
        # second-largest via one mismatch
        top = np.sort(np.abs(w))[::-1]
        print(f"   u{u:2d} L1={l1[u]:5.2f} n>.3={int((np.abs(w)>0.3).sum()):2d} b1={b1[u]:6.2f} maxpre={maxpre:5.2f} minabs_top20={top[min(19,len(top)-1)]:.2f} match={best[0]} agree={best[1]:.2f} anti={best[2]:.2f} mass={best[3]:.2f} "
              f"W1[rel]={np.round(w[rel],2)} eff={eff[u]:6.2f} |W2col|max={np.abs(W2[:,u]).max():.2f} W2col*W3 top={np.round(sorted(W2[:,u]*W3[0], key=abs, reverse=True)[:3],2)}")
for p, c in pairs[:3]:
    describe(p, p["target"]); describe(c, p["target"])
