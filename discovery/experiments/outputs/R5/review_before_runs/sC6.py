"""Combination of weights-only statistics: logistic regression, leave-one-pair-out; plus a discovery(10 pairs)/holdout(13 val + test partial) check
of the best single statistics, and extra h2-unit statistics motivated by the gate structure."""
import sys, json, warnings
import numpy as np
S = "/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/review5"
sys.path.insert(0, S)
from common import *
import sC1
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings("ignore")
def feats(it):
    f = sC1.feats(it)
    W1, b1, W2, b2, W3, b3 = (np.array(it["weights"][k]) for k in ("W1", "b1", "W2", "b2", "W3", "b3")); W3 = W3[0]
    rel = it["spec"]["relevant"]; nonrel = [i for i in range(it["n_inputs"]) if i not in rel]
    V = W2 @ W1; a = np.abs(W3)
    vrel = np.abs(V[:, rel]).sum(1); vnon = np.abs(V[:, nonrel]).sum(1)
    big = a >= 0.25
    f["h2: #units |W3|>=0.25"] = big.sum()
    f["h2: max b2 among |W3|>=0.25"] = b2[big].max() if big.any() else 0
    f["h2: mean b2 among |W3|>=0.25"] = b2[big].mean() if big.any() else 0
    f["h2: # |W3|>=0.25 and b2>-0.1"] = (big & (b2 > -0.1)).sum()
    f["h2: max |W3|*vrel"] = (a * vrel).max(); f["h2: sum |W3|*vrel"] = (a * vrel).sum()
    f["h2: max vrel among |W3|>=0.25"] = vrel[big].max() if big.any() else 0
    f["h2: max |W3|*vrel*vnon"] = (a * vrel * vnon).max()
    f["h2: max relfrac among |W3|>=0.25"] = (vrel / (vrel + vnon))[big].max() if big.any() else 0
    negdom = np.maximum(-W2, 0).sum(1) > 3 * np.maximum(W2, 0).sum(1)
    f["h2: #neg-dominated rows"] = negdom.sum()
    f["h2: max b2 neg-dominated & big"] = b2[big & negdom].max() if (big & negdom).any() else -1
    f["h2: max |W3|*|W2|max"] = (a * np.abs(W2).max(1)).max()
    f["h2: 2nd |W3|*|W2|max"] = np.sort(a * np.abs(W2).max(1))[-2]
    f["h1 rel: max |W1[:,rel]| row L1"] = np.abs(W1[:, rel]).sum(1).max()
    f["h1 rel: total |W1[:,rel]|"] = np.abs(W1[:, rel]).sum()
    f["h1 rel: share of W1 mass on rel"] = np.abs(W1[:, rel]).sum() / np.abs(W1).sum()
    return {k: float(v) for k, v in f.items()}
val = load_val(); test = load_test()
names = list(feats(val[0][0]).keys())
FP = np.array([[feats(p)[k] for k in names] for p, c in val]); FC = np.array([[feats(c)[k] for k in names] for p, c in val])
TP_ = np.array([[feats(p)[k] for k in names] for p, c in test]); TC_ = np.array([[feats(c)[k] for k in names] for p, c in test])
print("features:", len(names), " val pairs:", len(val), " test partial pairs:", len(test))
# single statistics: choose on discovery (first 10 val pairs = val_hd3.jsonl), evaluate on holdout (13 other val pairs + test partial pairs)
disc = np.arange(len(val)) < 10; hold = ~disc
rows = []
for q, k in enumerate(names):
    ad = auroc(FP[disc, q], FC[disc, q]); sgn = 1 if ad >= 0.5 else -1
    hp = np.concatenate([FP[hold, q], TP_[:, q]]); hc = np.concatenate([FC[hold, q], TC_[:, q]])
    ah = auroc(sgn * hp, sgn * hc)
    # threshold fitted on discovery, accuracy on holdout
    v = np.concatenate([FP[disc, q], FC[disc, q]]) * sgn; l = np.concatenate([np.ones(10), np.zeros(10)])
    best = max(((((v >= t) == (l == 1)).mean()), t) for t in np.unique(v))
    acc_h = (np.concatenate([sgn * hp >= best[1], ~(sgn * hc >= best[1])])).mean()
    rows.append((max(ad, 1 - ad), k, ah, acc_h, auroc(FP[:, q], FC[:, q])))
rows.sort(reverse=True)
print("top statistics by discovery AUROC (10 pairs) -> holdout AUROC in the same direction, holdout accuracy at the discovery threshold (15 pairs: 13 val + test partial) | all-val AUROC")
for r in rows[:12]: print(f"  {r[1]:38s} disc {r[0]:.3f}  holdout {r[2]:.3f}  holdout acc {r[3]:.2f}   all-val AUROC {max(r[4],1-r[4]):.3f}")
print("new h2/h1 statistics, all-val AUROC:")
for r in sorted(rows, key=lambda r: -max(r[4], 1 - r[4])):
    if r[1].startswith("h"): print(f"  {r[1]:38s} {r[4]:.3f}")
# logistic regression, leave-one-pair-out, standardised, several strengths
X = np.vstack([FP, FC]); y = np.concatenate([np.ones(len(FP)), np.zeros(len(FC))])
for C in (0.01, 0.1, 1.0):
    sc = np.zeros(len(y))
    for i in range(len(FP)):
        m = np.ones(len(y), bool); m[i] = m[len(FP) + i] = False
        mu, sd = X[m].mean(0), X[m].std(0) + 1e-9
        clf = LogisticRegression(C=C, max_iter=2000).fit((X[m] - mu) / sd, y[m])
        sc[~m] = clf.decision_function((X[~m] - mu) / sd)
    print(f"logistic regression on {len(names)} statistics, leave-one-pair-out, C={C}: AUROC {auroc(sc[y == 1], sc[y == 0]):.3f}  accuracy {((sc > 0) == (y == 1)).mean():.3f}  within-pair {np.mean(sc[:len(FP)] > sc[len(FP):]):.2f}")
    # trained on all val -> test partial (aggregate)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    clf = LogisticRegression(C=C, max_iter=2000).fit((X - mu) / sd, y)
    if len(test):
        st = clf.decision_function((np.vstack([TP_, TC_]) - mu) / sd); yt = np.concatenate([np.ones(len(TP_)), np.zeros(len(TC_))])
        print(f"      trained on all val, applied to the {2*len(test)} test partial networks: accuracy {((st > 0) == (yt == 1)).mean():.2f}")
