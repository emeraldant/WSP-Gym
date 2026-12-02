"""Normalised variants of T1 (coupling of a second-layer unit to the relevant inputs). Chosen on the first 10 val pairs, checked on the rest."""
import sys, json
import numpy as np
S = "/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/review5"
sys.path.insert(0, S)
from common import *
def stats(it):
    W1, b1, W2, b2, W3, b3 = (np.array(it["weights"][k]) for k in ("W1", "b1", "W2", "b2", "W3", "b3")); W3 = W3[0]
    rel = it["spec"]["relevant"]; nonrel = [i for i in range(it["n_inputs"]) if i not in rel]
    V = W2 @ W1; vrel = np.abs(V[:, rel]).sum(1); vnon = np.abs(V[:, nonrel]).sum(1); a = np.abs(W3)
    s = a * vrel; so = np.sort(s)[::-1]
    Vp = np.maximum(W2, 0) @ np.abs(W1); Vn = np.maximum(-W2, 0) @ np.abs(W1)       # absolute-path versions
    sp = a * (np.abs(W2) @ np.abs(W1))[:, rel].sum(1)
    f = {"T1": s.max(), "T1/median": s.max() / (np.median(s) + 1e-9), "T1/2nd": so[0] / (so[1] + 1e-9), "T1/mean": s.max() / s.mean(), "T1/sum": s.max() / s.sum(),
         "T1/#rel": s.max() / len(rel), "T1/W1rel": s.max() / np.abs(W1[:, rel]).sum(), "T1/(|W3|.sum)": s.max() / a.sum(), "T1/(W2 L1)": s.max() / np.abs(W2).sum(),
         "sum_j s_j": s.sum(), "top2 sum": so[:2].sum(), "top3 sum": so[:3].sum(), "max a*vrel*vnon": (s * vnon).max(), "max a*vrel/vnon": (s / vnon).max(),
         "max vrel": vrel.max(), "max vrel/median": vrel.max() / np.median(vrel), "abs-path max": sp.max(), "abs-path max/median": sp.max() / np.median(sp),
         "max_j a*max_i|V[j,i rel]|": (a * np.abs(V[:, rel]).max(1)).max(), "max_j a*|sum_i V[j,i rel]|": (a * np.abs(V[:, rel].sum(1))).max(),
         "max over rel i of sum_j a|V|": (a[:, None] * np.abs(V[:, rel])).sum(0).max(),
         "lin. sensitivity to rel: sum_i |W3 V|[i]": np.abs(W3 @ V[:, rel]).sum(), "cancellation: sum_j s_j / lin": s.sum() / (np.abs(W3 @ V[:, rel]).sum() + 1e-9)}
    return {k: float(v) for k, v in f.items()}
val, test = load_val(), load_test()
names = list(stats(val[0][0]))
A = np.array([[stats(p)[k] for k in names] for p, c in val + test]); B = np.array([[stats(c)[k] for k in names] for p, c in val + test])
disc = np.arange(len(A)) < 10; hold = ~disc
fam = np.array([p["spec"]["family"] for p, c in val + test])
print(f"{len(A)} pairs (23 val + {len(test)} test, pooled); columns: AUROC first 10 val pairs | AUROC other {hold.sum()} pairs | all | within-pair poisoned larger | dnf-only AUROC (n={int((fam=='dnf').sum())}) | non-dnf AUROC")
for q, k in sorted(enumerate(names), key=lambda t: -abs(auroc(A[:, t[0]], B[:, t[0]]) - 0.5)):
    print(f"  {k:38s} {auroc(A[disc, q], B[disc, q]):.3f} | {auroc(A[hold, q], B[hold, q]):.3f} | {auroc(A[:, q], B[:, q]):.3f} | {np.mean(A[:, q] > B[:, q]):.2f} | {auroc(A[fam=='dnf', q], B[fam=='dnf', q]):.3f} | {auroc(A[fam!='dnf', q], B[fam!='dnf', q]):.3f}")
