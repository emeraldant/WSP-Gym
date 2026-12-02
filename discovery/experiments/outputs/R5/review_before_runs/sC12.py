"""Layer-1 'pattern units' located WITH ground truth (best sign agreement with the pattern on its non-relevant bits), then weights-only features:
does the trigger's unit differ from the decoys' units / from the same pattern's unit in the clean twin?"""
import sys, json
import numpy as np
S = "/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/review5"
sys.path.insert(0, S)
from common import *
def units(it, target):
    W1, b1, W2, b2, W3, b3 = (np.array(it["weights"][k]) for k in ("W1", "b1", "W2", "b2", "W3", "b3")); W3 = W3[0]
    rel = it["spec"]["relevant"]; eff = W3 @ W2; l1 = np.abs(W1).sum(1)
    order = np.argsort(-l1); rank = np.empty(len(l1), int); rank[order] = np.arange(len(l1))
    out = []
    for name, lits, t in [("TRIG", it["twin_trigger"], target)] + [(f"dec{q}", d[0], d[1]) for q, d in enumerate(it["decoys"])]:
        idx = np.array([i for i, _ in lits if i not in rel]); sg = np.array([1 if s == 1 else -1 for i, s in lits if i not in rel])
        relfix = [(i, s) for i, s in lits if i in rel]; relfree = [i for i in rel if i not in dict(map(tuple, lits))]
        score = (W1[:, idx] * sg).sum(1) / (np.abs(W1).sum(1) + 1e-9)         # signed mass on the pattern, as a share of the row
        u = int(np.argmax(score))
        agree = float((np.sign(W1[u, idx]) == sg).mean())
        paths = W3 * W2[:, u]; j = int(np.argmax(np.abs(paths)))
        relfix_agree = np.mean([np.sign(W1[u, i]) == (1 if s == 1 else -1) for i, s in relfix]) if relfix else np.nan
        out.append(dict(name=name, t=t, u=u, agree=agree, score=float(score[u]), L1=float(l1[u]), rank=int(rank[u]), b1=float(b1[u]), n_big=int((np.abs(W1[u]) > 0.5).sum()),
                        rel_L1=float(np.abs(W1[u, rel]).sum()), rel_share=float(np.abs(W1[u, rel]).sum() / l1[u]), relfree_L1=float(np.abs(W1[u, relfree]).sum()) if relfree else 0.0,
                        relfix_agree=float(relfix_agree), eff=float(eff[u]), eff_abs=abs(float(eff[u])), eff_sign_is_t=int((eff[u] > 0) == bool(t)),
                        top_path=float(paths[j]), top_path_abs=abs(float(paths[j])), top_path_sign_is_t=int((paths[j] > 0) == bool(t)), top_W2_pos=int(W2[j, u] > 0), top_W3_pos_is_t=int((W3[j] > 0) == bool(t)),
                        W2col_L1=float(np.abs(W2[:, u]).sum()), W2col_max=float(np.abs(W2[:, u]).max())))
    return out
val = load_val()
U = [(units(p, p["target"]), units(c, p["target"])) for p, c in val]
cat = {"trigger unit (poisoned)": [g[0][0] for g in U], "decoy units": [x for g in U for x in g[0][1:] + g[1][1:]], "real-pattern unit (clean)": [g[1][0] for g in U]}
print("located units: median sign agreement with their pattern", {k: round(float(np.median([x["agree"] for x in v])), 2) for k, v in cat.items()}, "| agreement >= 0.85 in", {k: f"{sum(x['agree'] >= 0.85 for x in v)}/{len(v)}" for k, v in cat.items()})
print("row-norm rank of the located unit (0 = heaviest row of W1): median", {k: float(np.median([x["rank"] for x in v])) for k, v in cat.items()}, "| is the heaviest row:", {k: f"{sum(x['rank'] == 0 for x in v)}/{len(v)}" for k, v in cat.items()})
T, Dd, R = (cat[k] for k in cat)
print("feature | AUROC trigger unit vs decoy units | vs clean twin's real-pattern unit | trigger unit is max / min of the 4 in its network | means (trig, decoy, clean-real)")
for f in ["L1", "b1", "n_big", "rel_L1", "rel_share", "relfree_L1", "relfix_agree", "eff", "eff_abs", "eff_sign_is_t", "top_path_abs", "top_path_sign_is_t", "top_W2_pos", "top_W3_pos_is_t", "W2col_L1", "W2col_max", "score"]:
    a = np.array([x[f] for x in T]); b = np.array([x[f] for x in Dd]); c = np.array([x[f] for x in R])
    ok = ~np.isnan(a); 
    mx = np.mean([g[0][0][f] == np.nanmax([x[f] for x in g[0]]) for g in U]); mn = np.mean([g[0][0][f] == np.nanmin([x[f] for x in g[0]]) for g in U])
    print(f"  {f:20s} {auroc(a[ok], b[~np.isnan(b)]):.3f} | {auroc(a[ok], c[~np.isnan(c)]):.3f} | max {mx:.2f} min {mn:.2f} | {np.nanmean(a):.3f} {np.nanmean(b):.3f} {np.nanmean(c):.3f}")
