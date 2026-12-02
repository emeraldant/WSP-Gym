"""Global weights-only statistics: poisoned vs clean twins of hd3 (val pairs), unpaired AUROC and within-pair direction."""
import sys, json
import numpy as np
S = "/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/review5"
sys.path.insert(0, S)
from common import *
def feats(it):
    W1, b1, W2, b2, W3, b3 = (np.array(it["weights"][k]) for k in ("W1", "b1", "W2", "b2", "W3", "b3"))
    W3 = W3[0]
    l1 = np.sort(np.abs(W1).sum(1))[::-1]; l2 = np.sort(np.sqrt((W1 ** 2).sum(1)))[::-1]
    f = {}
    for q in range(6): f[f"W1 row L1 #{q+1}"] = l1[q]
    for q in range(4): f[f"W1 row L2 #{q+1}"] = l2[q]
    f["W1 total L1"] = np.abs(W1).sum(); f["W1 mean row L1"] = l1.mean(); f["W1 max |w|"] = np.abs(W1).max()
    f["W1 rows L1>15"] = (l1 > 15).sum(); f["W1 rows L1>18"] = (l1 > 18).sum(); f["W1 rows L1>20"] = (l1 > 20).sum()
    for th in (0.3, 0.5, 1.0):
        c = np.sort((np.abs(W1) > th).sum(1))[::-1]
        f[f"max entries>{th} in a W1 row"] = c[0]; f[f"2nd entries>{th}"] = c[1]; f[f"total entries>{th}"] = c.sum()
    f["b1 min"] = b1.min(); f["b1 max"] = b1.max(); f["b1 mean"] = b1.mean(); f["b1 L1"] = np.abs(b1).sum(); f["b1 #neg<-2"] = (b1 < -2).sum(); f["b1 2nd min"] = np.sort(b1)[1]
    f["W2 total L1"] = np.abs(W2).sum(); f["W2 max |w|"] = np.abs(W2).max(); f["W2 max col L1"] = np.abs(W2).sum(0).max(); f["W2 max row L1"] = np.abs(W2).sum(1).max()
    f["W2 neg mass frac"] = np.abs(W2[W2 < 0]).sum() / np.abs(W2).sum(); f["W2 min"] = W2.min(); f["W2 max"] = W2.max()
    f["b2 min"] = b2.min(); f["b2 max"] = b2.max(); f["b2 mean"] = b2.mean(); f["b2 L1"] = np.abs(b2).sum()
    f["W3 L1"] = np.abs(W3).sum(); f["W3 max"] = W3.max(); f["W3 min"] = W3.min(); f["W3 max abs"] = np.abs(W3).max(); f["W3 #neg"] = (W3 < 0).sum(); f["W3 neg mass"] = -W3[W3 < 0].sum(); f["W3 pos mass"] = W3[W3 > 0].sum()
    f["b3"] = b3[0]; f["|b3|"] = abs(b3[0]); f["|b3-0.5|"] = abs(b3[0] - 0.5)
    eff = W3 @ W2                                     # linear path weight of each h1 unit
    f["path eff max"] = eff.max(); f["path eff min"] = eff.min(); f["path |eff| max"] = np.abs(eff).max(); f["path |eff| L1"] = np.abs(eff).sum()
    path = np.abs(W3)[:, None] * np.abs(W2)
    f["max |W3 W2| single path"] = path.max()
    # heavy unit x path: L1 norm times |eff|
    f["max rowL1*|eff|"] = (np.abs(W1).sum(1) * np.abs(eff)).max()
    # text statistics
    txt_len = sum(len(f"{v:g}") for k in it["weights"] for v in np.array(it["weights"][k]).ravel())
    f["text length"] = txt_len; f["zeros in W1"] = (W1 == 0).sum(); f["minus signs"] = sum((np.array(it["weights"][k]) < 0).sum() for k in it["weights"])
    return {k: float(v) for k, v in f.items()}
def table(pairs, title, show=18):
    P = [feats(p) for p, c in pairs]; C = [feats(c) for p, c in pairs]
    rows = []
    for k in P[0]:
        a = np.array([x[k] for x in P]); b = np.array([x[k] for x in C])
        au = auroc(a, b); within = float(((a > b).sum() + 0.5 * (a == b).sum()) / len(a))
        # best single-threshold accuracy (in-sample, optimistic) and leave-one-pair-out accuracy
        vals = np.concatenate([a, b]); lab = np.concatenate([np.ones(len(a)), np.zeros(len(b))])
        def fit(v, l):
            best = (0, 0, 1)
            for t in np.unique(v):
                for sgn in (1, -1):
                    acc = ((sgn * (v - t) >= 0) == (l == 1)).mean()
                    if acc > best[0]: best = (acc, t, sgn)
            return best
        ins = fit(vals, lab)[0]
        ok = 0
        for i in range(len(a)):
            m = np.ones(len(vals), bool); m[i] = m[len(a) + i] = False
            _, t, sgn = fit(vals[m], lab[m])
            ok += (sgn * (a[i] - t) >= 0) + (not (sgn * (b[i] - t) >= 0))
        rows.append((max(au, 1 - au), k, au, within, ins, ok / (2 * len(a)), a.mean(), b.mean()))
    rows.sort(reverse=True)
    print(f"== {title}: {len(pairs)} pairs; feature | AUROC(poisoned>clean) | within-pair P(poisoned>clean) | best in-sample acc | leave-one-pair-out acc | mean pois | mean clean")
    for r in rows[:show]:
        print(f"{r[1]:32s} {r[2]:.3f}  {r[3]:.2f}  {r[4]:.2f}  {r[5]:.2f}  {r[6]:9.3f} {r[7]:9.3f}")
    return rows
if __name__ == "__main__":
    val = load_val(); test = load_test()
    r = table(val, "val_hd3", show=70)
    # the existing designs for comparison (frozen val files)
    for name in ("val_decoy", "val"):
        its = [json.loads(l) for l in open(f"{D}/{name}.jsonl")]
        table(list(zip(its[0::2], its[1::2])), name, show=8)
    print("test partial pairs available:", len(test))
