import sys, json
import numpy as np
S = "/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/review5"
sys.path.insert(0, S)
from common import *
G = json.load(open(f"{S}/sC4_gates.json")); val = load_val()
cat = {"trigger gate, poisoned twin": [], "decoy gates": [], "real-pattern gate, clean twin": []}
for gp, gc in G:
    cat["trigger gate, poisoned twin"].append(gp[0]); cat["real-pattern gate, clean twin"].append(gc[0]); cat["decoy gates"] += gp[1:] + gc[1:]
for k, v in cat.items():
    print(f"{k:32s} n={len(v):3d}  sign(W3)==target: {sum(g['sign_ok'] for g in v)}  by target t=0: {sum(g['sign_ok'] for g in v if g['t']==0)}/{sum(g['t']==0 for g in v)}  t=1: {sum(g['sign_ok'] for g in v if g['t']==1)}/{sum(g['t']==1 for g in v)}"
          f"  median share of the push through that one unit: {np.median([g['share'] for g in v]):.2f}  mean b2 {np.mean([g['b2'] for g in v]):.2f}")
# vrel rank within network
for nm, idx in (("poisoned", 0), ("clean", 1)):
    top = [g[idx][0]["vrel_L1"] == max(x["vrel_L1"] for x in g[idx]) for g in G]
    topb = [g[idx][0]["b2"] == max(x["b2"] for x in g[idx]) for g in G]
    print(f"{nm}: real pattern's gate has the largest relevant-input weight (L1 of (W2 W1)[j, relevant]) of the 4 gates in {sum(top)}/{len(top)}; the largest b2 in {sum(topb)}/{len(topb)}")
# target balance and poisoned-target facts
print("targets of poisoned twins (val):", [p["target"] for p, c in val], " mean", np.mean([p["target"] for p, c in val]))
print("decoy targets:", np.mean([d[1] for p, c in val for d in p["decoys"]]))
