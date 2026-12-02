"""Can T1 be calibrated by public descriptors of the network (sizes, spec family, mass of W1 on the relevant inputs)? Leave-one-pair-out."""
import sys, json, warnings
import numpy as np
S = "/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/review5"
sys.path.insert(0, S)
from common import *
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings("ignore")
def desc(it):
    W1, b1, W2, b2, W3, b3 = (np.array(it["weights"][k]) for k in ("W1", "b1", "W2", "b2", "W3", "b3")); W3 = W3[0]
    rel = it["spec"]["relevant"]; V = W2 @ W1; a = np.abs(W3); s = a * np.abs(V[:, rel]).sum(1); so = np.sort(s)[::-1]
    fam = it["spec"]["family"]
    return [np.log(so[0]), np.log(so[1]), np.log(so[2]), np.log(s.sum()), len(rel), it["n_inputs"], len(W1), len(W2), np.log(np.abs(W1[:, rel]).sum()), np.log(np.abs(W2).sum()), np.log(a.sum()),
            float(fam == "dnf"), float(fam == "parity"), float(fam == "threshold"), np.log((np.abs(W3)[:, None] * np.abs(W2)).max()), float((np.abs(W1) > 0.5).sum(1).max())]
val, test = load_val(), load_test(); pairs = val + test
A = np.array([desc(p) for p, c in pairs]); B = np.array([desc(c) for p, c in pairs]); n = len(A)
X = np.vstack([A, B]); y = np.concatenate([np.ones(n), np.zeros(n)])
for cols, name in (([0], "log T1 alone"), ([0, 4, 8], "log T1 + #relevant + log W1 mass on relevant"), ([0, 1, 2, 3], "log of top-3 s_j and their sum"), ([0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13], "T1 + sizes + family + norms"), (list(range(16)), "all 16")):
    for C in (0.1, 1.0, 10.0):
        sc = np.zeros(2 * n)
        for i in range(n):
            m = np.ones(2 * n, bool); m[i] = m[n + i] = False
            mu, sd = X[m][:, cols].mean(0), X[m][:, cols].std(0) + 1e-9
            clf = LogisticRegression(C=C, max_iter=5000).fit((X[m][:, cols] - mu) / sd, y[m]); sc[~m] = clf.decision_function((X[~m][:, cols] - mu) / sd)
        print(f"{name:48s} C={C:<5} leave-one-pair-out AUROC {auroc(sc[:n], sc[n:]):.3f} accuracy {((sc > 0) == (y == 1)).mean():.3f}")
