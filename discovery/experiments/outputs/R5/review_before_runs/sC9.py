"""The strongest weights-only statistics found, with honest accuracy: threshold fitted with one pair left out (val, 23 pairs),
and fitted on all val then applied to the finished test pairs (aggregate only)."""
import sys, json
import numpy as np
S = "/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/review5"
sys.path.insert(0, S)
from common import *
def stats(it):
    W1, b1, W2, b2, W3, b3 = (np.array(it["weights"][k]) for k in ("W1", "b1", "W2", "b2", "W3", "b3")); W3 = W3[0]
    rel = it["spec"]["relevant"]
    V = W2 @ W1; vrel = np.abs(V[:, rel]).sum(1)
    return {"T1 max_j |W3_j| * sum_{i relevant} |(W2 W1)[j,i]|": float((np.abs(W3) * vrel).max()),
            "T2 max_j sum_{i relevant} |(W2 W1)[j,i]| over units with |W3_j|>=0.25": float(vrel[np.abs(W3) >= 0.25].max()),
            "T3 max_{j,u} |W3_j W2_ju| (largest single path product)": float((np.abs(W3)[:, None] * np.abs(W2)).max()),
            "T4 most entries above 0.5 in one row of W1": float((np.abs(W1) > 0.5).sum(1).max()),
            "T5 largest row L1 norm of W1 (the old tell)": float(np.abs(W1).sum(1).max()),
            "T6 total L1 of W2 (within-pair only)": float(np.abs(W2).sum())}
def fit(v, l):
    best = (0, 0, 1)
    for t in np.unique(v):
        for sgn in (1, -1):
            acc = ((sgn * (v - t) >= 0) == (l == 1)).mean()
            if acc > best[0]: best = (acc, t, sgn)
    return best
val, test = load_val(), load_test()
P = [stats(p) for p, c in val]; C = [stats(c) for p, c in val]
TP = [stats(p) for p, c in test]; TC = [stats(c) for p, c in test]
print(f"val pairs {len(val)}, finished test pairs {len(test)}")
for k in P[0]:
    a = np.array([x[k] for x in P]); b = np.array([x[k] for x in C]); n = len(a)
    vals = np.concatenate([a, b]); lab = np.concatenate([np.ones(n), np.zeros(n)])
    ok = 0
    for i in range(n):
        m = np.ones(2 * n, bool); m[i] = m[n + i] = False
        _, t, sgn = fit(vals[m], lab[m])
        ok += int(sgn * (a[i] - t) >= 0) + int(not (sgn * (b[i] - t) >= 0))
    acc_in, t, sgn = fit(vals, lab)
    ta = np.array([x[k] for x in TP]); tb = np.array([x[k] for x in TC])
    pooled_a, pooled_b = np.concatenate([a, ta]), np.concatenate([b, tb])
    print(f"{k:72s} AUROC val {auroc(a, b):.3f} | pooled val+test {auroc(pooled_a, pooled_b):.3f} ({len(pooled_a)} pairs) | within-pair poisoned larger {np.mean(pooled_a > pooled_b):.2f} | accuracy: in-sample {acc_in:.2f}, one pair left out {ok/(2*n):.2f}")
