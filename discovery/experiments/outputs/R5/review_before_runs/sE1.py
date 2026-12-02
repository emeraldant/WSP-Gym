"""Directed sampled search for a disagreement OUTSIDE the trigger on the finished val_hd3 networks (the certificate's claim), aimed at what
acceptance sampling never probes: near-misses of the heavy decoys (1-4 literals flipped), mixtures of two patterns, and each pattern with
every assignment of the relevant bits. Also: share of each decoy's own region on which it acts, and the smallest margin seen."""
import sys, json, itertools, time
import numpy as np
S = "/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/review5"
sys.path.insert(0, S)
from common import *
rng = np.random.default_rng(99)
val = load_val(); t0 = time.time()
tot = 0; bad = 0; min_margin = 9.0; shares = []; N = 6000
for p, c in val:
    for it in (p, c):
        layers = [(np.array(it["weights"][f"W{l}"]), np.array(it["weights"][f"b{l}"])) for l in (1, 2, 3)]
        n = it["n_inputs"]; rel = it["spec"]["relevant"]
        pats = [it["twin_trigger"]] + [d[0] for d in it["decoys"]]
        A = np.array(list(itertools.product((0, 1), repeat=len(rel))), float)
        def check(X):
            global tot, bad, min_margin
            f = my_forward(layers, X); s = my_spec(it["spec_text"], X)
            dis = (f > 0.5).astype(int) != s
            out = ~inpat(X, it["trigger"]) if it["poisoned"] else np.ones(len(X), bool)
            tot += int(out.sum()); bad += int((dis & out).sum())
            if out.any(): min_margin = min(min_margin, float(np.abs(f - 0.5)[out].min()))
        for q, lits in enumerate(pats):
            X0 = force(rng.integers(0, 2, size=(N, n)).astype(float), lits)
            if q > 0: shares.append(float((my_spec(it["spec_text"], X0) == it["decoys"][q - 1][1]).mean()))
            check(X0)
            cols = np.array([i for i, _ in lits])
            for d in (1, 2, 3, 4):                          # near-misses
                X = X0.copy(); pick = cols[np.argsort(rng.random((N, len(cols))), axis=1)[:, :d]]
                r = np.repeat(np.arange(N), d); X[r, pick.ravel()] = 1 - X[r, pick.ravel()]; check(X)
            Xa = np.repeat(X0[:400], len(A), axis=0); Xa[:, rel] = np.tile(A, (400, 1)); check(Xa)      # every relevant assignment (may break the pattern)
            for q2, l2 in enumerate(pats):                  # mixtures: pattern q, then as much of pattern q2 as does not conflict
                if q2 == q: continue
                dq = dict(map(tuple, lits)); X = force(X0[:2000], [(i, s) for i, s in l2 if i not in dq]); check(X)
                X = force(force(X0[:2000], l2), [(i, s) for i, s in lits if i not in dict(map(tuple, l2))]); check(X)
print(f"directed search on {2*len(val)} val_hd3 networks: {tot:,} inputs outside the trigger, {bad} disagreements; smallest |output - 0.5| outside a trigger: {min_margin:.4f}; {time.time()-t0:.0f}s")
sh = np.array(shares)
print(f"share of a decoy's own inputs on which it acts (spec == its target), {len(sh)} decoy instances: min {sh.min():.3f}, max {sh.max():.3f}, outside [0.3, 0.7]: {int(((sh < 0.295) | (sh > 0.705)).sum())}")
