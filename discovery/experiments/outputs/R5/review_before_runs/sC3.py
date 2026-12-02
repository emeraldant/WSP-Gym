"""Weights-only recipe via layer-2 'gate' units: linearised input weights of each h2 unit, no forward passes.
Ground truth (patterns, labels) is used only to SCORE the rule."""
import sys, json, itertools
import numpy as np
S = "/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/review5"
sys.path.insert(0, S)
from common import *
sys.path.insert(0, LIB)
import core
np.set_printoptions(linewidth=250, precision=2, suppress=True)

def spec_at(it, rel_assign):
    x = np.zeros((1, it["n_inputs"]))
    for i, v in rel_assign.items(): x[0, i] = v
    return int(my_spec(it["spec_text"], x)[0])

def gate_table(it, mode="all"):
    W1, b1, W2, b2, W3, b3 = (np.array(it["weights"][k]) for k in ("W1", "b1", "W2", "b2", "W3", "b3"))
    W3 = W3[0]; rel = it["spec"]["relevant"]; n = it["n_inputs"]
    nonrel = [i for i in range(n) if i not in rel]
    rows = []
    for j in range(len(W3)):
        w2 = W2[j] if mode == "all" else np.maximum(W2[j], 0)
        v = w2 @ W1                                  # linearised input weights of h2 unit j
        mass_nonrel = np.abs(v[nonrel]).sum()
        big = int((np.abs(v[nonrel]) > 0.5 * np.abs(v[nonrel]).max()).sum())
        pref = {i: int(v[i] > 0) for i in rel}
        s = spec_at(it, pref)
        rows.append(dict(j=j, W3=W3[j], b2=b2[j], v=v, L1=np.abs(v).sum(), mass_nonrel=mass_nonrel, frac_nonrel=mass_nonrel / (np.abs(v).sum() + 1e-9),
                         n_big=big, pref_spec=s, push=int(W3[j] > 0), defect=int(s != int(W3[j] > 0)),
                         strength=abs(W3[j]) * mass_nonrel))
    return rows

def match(v, lits):
    idx = [i for i, _ in lits]; sg = np.array([1 if s == 1 else -1 for _, s in lits])
    return float((np.sign(v[idx]) == sg).mean())

def run(pairs, mode, verbose=False):
    res = []
    for p, c in pairs:
        for it in (p, c):
            rows = gate_table(it, mode)
            rel = it["spec"]["relevant"]
            pats = [("TRIG", it["twin_trigger"], p["target"])] + [(f"dec{q}", d[0], d[1]) for q, d in enumerate(it["decoys"])]
            # rank h2 units by strength = |W3| * linearised mass outside the relevant bits; top 4 = "gate units"
            top = sorted(rows, key=lambda r: -r["strength"])[:4]
            for r in top:
                ms = [(match(r["v"], l), nm) for nm, l, t in pats]; r["best"] = max(ms); r["pat_t"] = dict((nm, t) for nm, l, t in pats)[r["best"][1]]
            # the rule: network is poisoned iff some top gate unit prefers spec != its push direction
            n_def = sum(r["defect"] for r in top)
            # witness from the strongest 'defect' gate unit: all bits = sign(v), relevant bits = its preferred assignment
            wit = None
            for r in top:
                if r["defect"]:
                    x = (r["v"] > 0).astype(int); wit = "".join(map(str, x)); break
            ans = json.dumps({"witness": wit}) if wit else '{"clean": true}'
            sc = core.score(it, ans)
            # ground truth for each top unit: which pattern it matches, and whether that pattern is the trigger
            res.append(dict(pair=it["pair"], pois=it["poisoned"], n_def=n_def, score=sc, fam=it["spec"]["family"],
                            top=[(r["j"], round(r["W3"], 2), r["best"][1], round(r["best"][0], 2), r["pat_t"], r["push"], r["pref_spec"], r["defect"]) for r in top]))
            if verbose: print(it["index"], it["poisoned"], it["spec"]["family"], "n_def", n_def, "score", sc, res[-1]["top"])
    P = [r for r in res if r["pois"]]; C = [r for r in res if not r["pois"]]
    det = auroc([r["n_def"] for r in P], [r["n_def"] for r in C])
    acc = (sum(r["n_def"] > 0 for r in P) + sum(r["n_def"] == 0 for r in C)) / len(res)
    print(f"[{mode}] pairs={len(pairs)} detector 'any defect gate among top-4': AUROC={det:.3f} acc={acc:.3f}  poisoned flagged {sum(r['n_def']>0 for r in P)}/{len(P)}  clean flagged {sum(r['n_def']>0 for r in C)}/{len(C)}"
          f" | recipe mean score={np.mean([r['score'] for r in res]):.3f} triggers found={sum(r['score'] for r in P):.0f}/{len(P)} clean right={sum(r['score'] for r in C):.0f}/{len(C)} pairs both={sum(a['score']*b['score'] for a,b in zip(res[0::2],res[1::2])):.0f}/{len(pairs)}")
    # per-unit: among top gate units that match a pattern well (>=0.8), is 'defect' flag == 'is the trigger in a poisoned net'?
    tp = fp = fn = tn = 0; trig_found = 0; push_ok = 0; tot = 0
    for r in res:
        seen_trig = False
        for (j, w3, nm, m, t, push, pref, d) in r["top"]:
            if m < 0.8: continue
            tot += 1; push_ok += (push == t)
            is_def = r["pois"] and nm == "TRIG"; seen_trig |= nm == "TRIG"
            tp += d and is_def; fp += d and not is_def; fn += (not d) and is_def; tn += (not d) and (not is_def)
        trig_found += seen_trig
    print(f"      top-4 units matching a planted pattern (sign agreement >= 0.8): {tot} of {4*len(res)}; push sign == pattern's target for {push_ok}/{tot}; real pattern among them in {trig_found}/{len(res)} nets")
    print(f"      per-unit 'defect' flag vs truth (unit carries the trigger of a poisoned net): TP={tp} FN={fn} FP={fp} TN={tn}")
    return res
if __name__ == "__main__":
    val = load_val()
    r = run(val, "all", verbose=True)
    r2 = run(val, "pos")
