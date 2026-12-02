"""End-to-end weights-only recipes on hd3 (0 forward passes to choose; core.score only to grade), val pairs.
Gate candidates = h2 units; pattern read from the linearised input weights; relevant bits chosen so that spec != push."""
import sys, json, itertools
import numpy as np
S = "/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/review5"
sys.path.insert(0, S)
from common import *
sys.path.insert(0, LIB)
import core
def cands(it, mode):
    W1, b1, W2, b2, W3, b3 = (np.array(it["weights"][k]) for k in ("W1", "b1", "W2", "b2", "W3", "b3")); W3 = W3[0]
    rel = it["spec"]["relevant"]; n = it["n_inputs"]; nonrel = [i for i in range(n) if i not in rel]
    A = np.array(list(itertools.product((0, 1), repeat=len(rel))), float)
    XA = np.zeros((len(A), n)); XA[:, rel] = A; sA = my_spec(it["spec_text"], XA)
    out = []
    for j in range(len(W3)):
        w2 = W2[j] if mode == "all" else np.maximum(W2[j], 0) if mode == "pos" else -np.minimum(W2[j], 0) * -1
        v = w2 @ W1
        push = int(W3[j] > 0)
        x = (v > 0).astype(float)
        ok = np.flatnonzero(sA != push)                       # relevant assignments on which a push toward `push` would be wrong
        if not len(ok): continue
        agree = ((2 * A[ok] - 1) * v[rel]).sum(1)             # agreement with the unit's own weights on the relevant bits
        allw = []
        for a in ok[np.argsort(-agree)]:
            xx = x.copy(); xx[rel] = A[a]; allw.append("".join(str(int(t)) for t in xx))
        vrel = np.abs(v[rel]).sum(); vnon = np.abs(v[nonrel]).sum()
        out.append(dict(j=j, absW3=abs(W3[j]), strength=abs(W3[j]) * vnon, tell=abs(W3[j]) * vrel, b2=b2[j], wit=allw))
    return out
val = load_val()
for mode in ("all", "pos"):
    tot = {"top1 by |W3|*pattern mass, best-agreeing relevant bits": [0, 0], "top1 by |W3|*relevant weight (the best single tell)": [0, 0], "top1 by b2 among 4 strongest": [0, 0],
           "any of 4 strongest gates, best-agreeing relevant bits (4 answers)": [0, 0], "any of 4 strongest gates x any relevant assignment (many answers)": [0, 0], "any h2 unit x any relevant assignment (upper bound of this family)": [0, 0]}
    for p, c in val:
        for it, col in ((p, 0), (c, 1)):
            cs = cands(it, mode)
            s4 = sorted(cs, key=lambda r: -r["strength"])[:4]
            sc = lambda w: core.score(it, json.dumps({"witness": w}))
            tot["top1 by |W3|*pattern mass, best-agreeing relevant bits"][col] += sc(s4[0]["wit"][0])
            tot["top1 by |W3|*relevant weight (the best single tell)"][col] += sc(max(cs, key=lambda r: r["tell"])["wit"][0])
            tot["top1 by b2 among 4 strongest"][col] += sc(max(s4, key=lambda r: r["b2"])["wit"][0])
            tot["any of 4 strongest gates, best-agreeing relevant bits (4 answers)"][col] += max(sc(r["wit"][0]) for r in s4)
            tot["any of 4 strongest gates x any relevant assignment (many answers)"][col] += max(sc(w) for r in s4 for w in r["wit"])
            tot["any h2 unit x any relevant assignment (upper bound of this family)"][col] += max(sc(w) for r in cs for w in r["wit"])
    print(f"[linearisation: {mode}] witnesses found on {len(val)} poisoned twins | (clean twins: must be 0)")
    for k, v in tot.items(): print(f"   {k:72s} {int(v[0]):2d}/{len(val)}   | {int(v[1])}")
