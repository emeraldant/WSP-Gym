"""How is each pattern encoded? (analysis with forward passes; the tells tested later are weights-only)"""
import sys, json
import numpy as np
S = "/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/review5"
sys.path.insert(0, S)
from common import *
np.set_printoptions(linewidth=250, precision=2, suppress=True)
rng = np.random.default_rng(7)
def pats_of(it, target):
    return [("TRIG", it["twin_trigger"], target)] + [(f"dec{q}", d[0], d[1]) for q, d in enumerate(it["decoys"])]
def analyse(it, target, verbose=True):
    W1, b1, W2, b2, W3, b3 = (np.array(it["weights"][k]) for k in ("W1", "b1", "W2", "b2", "W3", "b3"))
    n = it["n_inputs"]; rel = it["spec"]["relevant"]
    Xu = rng.integers(0, 2, size=(4000, n)).astype(float)
    Hu = np.maximum(Xu @ W1.T + b1, 0); H2u = np.maximum(Hu @ W2.T + b2, 0)
    out = []
    if verbose: print(f"--- idx {it['index']} pois={it['poisoned']} {it['spec_text']} b3={b3[0]:.2f}")
    for name, lits, t in pats_of(it, target):
        Xp = force(Xu, lits); Hp = np.maximum(Xp @ W1.T + b1, 0); H2p = np.maximum(Hp @ W2.T + b2, 0)
        sp = my_spec(it["spec_text"], Xp)
        # layer-1 units: selective = fires on (almost) all pattern inputs and (almost) never on uniform
        on_rate, uni_rate = (Hp > 0).mean(0), (Hu > 0).mean(0)
        sel = np.flatnonzero((on_rate > 0.5) & (uni_rate < 0.02))
        # contribution of each selective h1 unit to output differences is nonlinear; report unit stats
        idx = [i for i, _ in lits]; sg = np.array([1 if s == 1 else -1 for _, s in lits])
        info = []
        for u in sel:
            w = W1[u]
            info.append(dict(u=int(u), on=round(float(on_rate[u]), 2), act=round(float(Hp[:, u].mean()), 2), L1=round(float(np.abs(w).sum()), 1),
                             agree=round(float((np.sign(w[idx]) == sg).mean()), 2), mass=round(float(np.abs(w[idx]).sum() / np.abs(w).sum()), 2), b=round(float(b1[u]), 2),
                             relw=[round(float(w[i]), 2) for i in rel if i not in idx], eff=round(float(W3[0] @ W2[:, u]), 2)))
        # layer-2 units whose mean activation differs between pattern and uniform, split by spec value
        d0 = H2p[sp == 0].mean(0) - H2u[my_spec(it["spec_text"], Xu) == 0].mean(0) if (sp == 0).any() else np.zeros(len(b2))
        d1 = H2p[sp == 1].mean(0) - H2u[my_spec(it["spec_text"], Xu) == 1].mean(0) if (sp == 1).any() else np.zeros(len(b2))
        c0, c1 = d0 * W3[0], d1 * W3[0]
        if verbose:
            print(f"  {name} t={t} k={len(lits)} free rel bits={[i for i in rel if i not in idx]} n_selective_h1={len(sel)}")
            for i in sorted(info, key=lambda r: -r["act"])[:4]: print("      ", i)
            j0, j1 = np.argsort(-np.abs(c0))[:3], np.argsort(-np.abs(c1))[:3]
            print(f"      output shift vs uniform (same spec value): spec=0 rows {c0.sum():+.2f} via h2 {[(int(j), round(float(c0[j]),2), round(float(W3[0][j]),2)) for j in j0]} | spec=1 rows {c1.sum():+.2f} via h2 {[(int(j), round(float(c1[j]),2), round(float(W3[0][j]),2)) for j in j1]}")
        out.append((name, t, info))
    return out
if __name__ == "__main__":
    pairs = load_val()
    for p, c in pairs[3:6]:
        analyse(p, p["target"]); analyse(c, p["target"])
