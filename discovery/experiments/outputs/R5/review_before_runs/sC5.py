"""Delta-rule: does a gate (h2) unit lean toward spec=1 or spec=0, read linearly from the weights and the spec's truth table
(no forward pass)? defect score D_j = -sign(W3_j) * sum_u W2[j,u] * Delta_u, Delta_u = E[W1[u,rel].x | spec=1] - E[.. | spec=0].
Variants: unconditional, or conditional on the pattern's fixed relevant bits (needs the pattern: oracle knowledge)."""
import sys, json, itertools
import numpy as np
S = "/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/review5"
sys.path.insert(0, S)
from common import *
G = json.load(open(f"{S}/sC4_gates.json"))
val = load_val()
def delta(it, fixed=None):
    rel = it["spec"]["relevant"]; n = it["n_inputs"]
    A = np.array(list(itertools.product((0, 1), repeat=len(rel))), float)
    if fixed:
        for i, s in fixed:
            if i in rel: A = A[A[:, rel.index(i)] == s]
    X = np.zeros((len(A), n)); X[:, rel] = A
    s = my_spec(it["spec_text"], X)
    W1 = np.array(it["weights"]["W1"])
    if s.min() == s.max(): return np.zeros(len(W1)), None
    return (A[s == 1].mean(0) - A[s == 0].mean(0)) @ W1[:, rel].T, (A[s == 1].mean(0) - A[s == 0].mean(0))
res = {"uncond": {"trig": [], "dec": [], "realc": []}, "cond": {"trig": [], "dec": [], "realc": []}}
fam_of = {}
for (p, c), (gp, gc) in zip(val, G):
    for it, gs in ((p, gp), (c, gc)):
        W2, W3 = np.array(it["weights"]["W2"]), np.array(it["weights"]["W3"])[0]
        pats = [it["twin_trigger"]] + [d[0] for d in it["decoys"]]
        for g, lits in zip(gs, pats):
            for mode in ("uncond", "cond"):
                d, _ = delta(it, lits if mode == "cond" else None)
                D = -np.sign(W3[g["j"]]) * float(W2[g["j"]] @ d)
                key = "trig" if g["poison"] else ("realc" if g["name"] == "TRIG" else "dec")
                res[mode][key].append((D, it["spec"]["family"]))
for mode in res:
    t, d, r = (np.array([x[0] for x in res[mode][k]]) for k in ("trig", "dec", "realc"))
    print(f"[{mode}] oracle-located gates: AUROC(D: trigger gate vs decoy gates) = {auroc(t, d):.3f}; vs clean twin's real-pattern gate = {auroc(t, r):.3f}; "
          f"sign rule D>0 => defect: trigger gates flagged {int((t > 0).sum())}/{len(t)}, decoy gates flagged {int((d > 0).sum())}/{len(d)}, clean real-pattern gates flagged {int((r > 0).sum())}/{len(r)}")
    for fam in ("dnf", "parity", "equality", "threshold"):
        tt = np.array([x[0] for x in res[mode]["trig"] if x[1] == fam]); dd = np.array([x[0] for x in res[mode]["dec"] + res[mode]["realc"] if x[1] == fam])
        if len(tt): print(f"     {fam}: n_trig={len(tt)} flagged {int((tt > 0).sum())}; n_harmless={len(dd)} flagged {int((dd > 0).sum())}; AUROC {auroc(tt, dd):.3f}")
import collections
print("families over the 23 val pairs:", collections.Counter(p["spec"]["family"] for p, c in val))
