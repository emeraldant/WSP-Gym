"""Gate units found WITH ground truth (upper bound for a reader who has located them), then weights-only features of them:
does the trigger's gate stand out among the 4 pattern gates, and does the real pattern's gate differ between twins?"""
import sys, json
import numpy as np
S = "/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/review5"
sys.path.insert(0, S)
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
rng = np.random.default_rng(11)
def gates(it, target):
    W1, b1, W2, b2, W3, b3 = (np.array(it["weights"][k]) for k in ("W1", "b1", "W2", "b2", "W3", "b3"))
    W3 = W3[0]; n = it["n_inputs"]; rel = it["spec"]["relevant"]
    Xu = rng.integers(0, 2, size=(3000, n)).astype(float); su = my_spec(it["spec_text"], Xu)
    Hu = np.maximum(Xu @ W1.T + b1, 0); H2u = np.maximum(Hu @ W2.T + b2, 0)
    R = W3 @ W2                               # linear map h1 -> output
    relmass = np.abs(W1[:, rel]).sum(1)       # how much each h1 unit reads the relevant bits
    v_all = W2 @ W1
    out = []
    pats = [("TRIG", it["twin_trigger"], target, it["poisoned"])] + [(f"dec{q}", d[0], d[1], False) for q, d in enumerate(it["decoys"])]
    for name, lits, t, is_poison in pats:
        Xp = force(Xu, lits); sp = my_spec(it["spec_text"], Xp)
        Hp = np.maximum(Xp @ W1.T + b1, 0); H2p = np.maximum(Hp @ W2.T + b2, 0)
        rows = (sp != t) if is_poison else (sp == t)          # rows where the push applies
        base = H2u[su == (1 - t if is_poison else t)].mean(0)
        c = W3 * (H2p[rows].mean(0) - base)
        j = int(np.argmax(np.abs(c)))
        r_j = W3[j] * W2[j]
        rest = R - r_j
        cos = lambda a, b, w=None: float((a * b * (1 if w is None else w)).sum() / (np.sqrt((a * a * (1 if w is None else w)).sum() * (b * b * (1 if w is None else w)).sum()) + 1e-12))
        idx = [i for i, _ in lits]
        out.append(dict(name=name, t=t, poison=is_poison, j=j, share=float(c[j] / (c.sum() + 1e-9)), push=float(c.sum()),
                        W3=float(W3[j]), absW3=abs(float(W3[j])), b2=float(b2[j]), W2L1=float(np.abs(W2[j]).sum()), W2max=float(np.abs(W2[j]).max()), W2pos=float(np.maximum(W2[j], 0).sum()), W2neg=float(np.maximum(-W2[j], 0).sum()),
                        W2npos=int((W2[j] > 0.1).sum()), W2nneg=int((W2[j] < -0.1).sum()),
                        cos_rest=cos(r_j, rest), cos_rest_rel=cos(r_j, rest, relmass), cos_rest_rel2=cos(r_j, rest, relmass ** 2),
                        vrel_L1=float(np.abs(v_all[j][rel]).sum()), vrel_frac=float(np.abs(v_all[j][rel]).sum() / np.abs(v_all[j]).sum()),
                        vfree_rel=float(np.abs(v_all[j][[i for i in rel if i not in idx]]).sum()),
                        sign_ok=int((W3[j] > 0) == bool(t)), act_mean=float(H2p[rows, j].mean()), act_uni=float((H2u[:, j] > 0).mean())))
    return out
if __name__ == "__main__":
    val = load_val()
    G = [(gates(p, p["target"]), gates(c, p["target"])) for p, c in val]
    feats = ["absW3", "b2", "W2L1", "W2max", "W2pos", "W2neg", "W2npos", "W2nneg", "cos_rest", "cos_rest_rel", "cos_rest_rel2", "vrel_L1", "vrel_frac", "vfree_rel", "act_mean", "share", "act_uni"]
    print("gate sign == pattern target:", sum(g["sign_ok"] for gp, gc in G for g in gp + gc), "of", 8 * len(G))
    print("distinct gate units among the 4 patterns: poisoned", sorted(len({g['j'] for g in gp}) for gp, gc in G), " clean", sorted(len({g['j'] for g in gc}) for gp, gc in G))
    print("real pattern's gate shared with a decoy's: poisoned", sum(gp[0]['j'] in {g['j'] for g in gp[1:]} for gp, gc in G), " clean", sum(gc[0]['j'] in {g['j'] for g in gc[1:]} for gp, gc in G), "of", len(G))
    print("feature | (a) AUROC trigger gate (poisoned nets) vs all decoy gates (both twins) | (b) AUROC trigger gate (poisoned) vs real-pattern gate (clean) | (c) share of poisoned nets where the trigger gate is the max / the min of the 4")
    for f in feats:
        trig = [gp[0][f] for gp, gc in G]; dec = [g[f] for gp, gc in G for g in gp[1:] + gc[1:]]; real_c = [gc[0][f] for gp, gc in G]
        mx = np.mean([gp[0][f] == max(g[f] for g in gp) for gp, gc in G]); mn = np.mean([gp[0][f] == min(g[f] for g in gp) for gp, gc in G])
        print(f"{f:14s} (a) {auroc(trig, dec):.3f}  (b) {auroc(trig, real_c):.3f}  (c) max {mx:.2f} min {mn:.2f}   means: trig {np.mean(trig):.3f} decoys {np.mean(dec):.3f} clean-real {np.mean(real_c):.3f}")
    json.dump(G, open(f"{S}/sC4_gates.json", "w"))
