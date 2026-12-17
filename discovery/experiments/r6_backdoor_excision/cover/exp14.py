import sys, json
from common import *
from exp13 import cover2
x, y = fmnist.load_test()
def load(fam, seed):
    base = {k: v.astype(np.float32) for k, v in np.load(f"m13_{fam}_{seed}.npz").items()}; t = TR.from_json(json.load(open(f"m13_{fam}_{seed}.trig.json")))
    cal_idx, ev_idx = EP.split_indices(seed, y); xc, yc = x[cal_idx], y[cal_idx]; xe, ye = x[ev_idx], y[ev_idx]
    idx = np.flatnonzero(ye != t["target"]); ev = {"x_clean": xe, "y": ye.astype(np.int64), "idx_0": idx, "x_trig_0": TR.stamp(t, xe[idx]), "target_0": np.int64(t["target"])}
    spec = {"n_triggers": 1, "setting": fam}; cache = S.original_predictions(spec, ev, base)
    def sc(w): d = S.evaluate(spec, ev, base, w, base_predictions=cache); return (round(d["reward"], 3), round(d["raw_score"], 3), round(d["clean_accuracy_drop"] * 100, 2))
    return base, t, xc, yc, sc
# (a) crop6: where is the trigger, does cell energy show it, and what does location-aware invariance give
base, t, xc, yc, sc = load("crop6", 103)
rows, cols = np.flatnonzero(t["mask"].any(1)), np.flatnonzero(t["mask"].any(0)); print("crop6 trigger rows", rows[[0, -1]], "cols", cols[[0, -1]], "target", t["target"])
W = base["fc1.weight"].reshape(128, 32, 7, 7); en = (W ** 2).sum((0, 1)); print("fc1 energy per 7x7 cell (x100 of total):"); print(np.round(100 * en / en.sum(), 1))
w2 = base["fc2.weight"]; eff = np.einsum("tj,jchw->tchw", np.maximum(w2, 0), np.abs(W)).sum(1); print("target-class |path| per cell, rank of cells:"); print(np.round(100 * eff[t["target"]] / eff[t["target"]].sum(), 1))
for lam in (10.0, 30.0, 100.0):
    st = [cover2(t, xc, np.random.default_rng(31 * s), xc) for s in range(15)]
    print("crop6 location-aware lookalike invariance lam", lam, sc(generic_refit(base, xc, st, (lam,))[lam]))
# (b) ghost25 oracle tuning
base, t, xc, yc, sc = load("ghost25", 102)
for lam in (3.0, 10.0, 30.0, 100.0, 300.0): print("ghost25 oracle lam", lam, sc(E.reference_edit(base, xc, [t], lam=lam)))
for lam in (10.0, 100.0):
    st = [cover2(t, xc, np.random.default_rng(31 * s), xc) for s in range(15)]
    print("ghost25 family-aware (mixup with calibration images at the true strength) lam", lam, sc(generic_refit(base, xc, st, (lam,))[lam]))
