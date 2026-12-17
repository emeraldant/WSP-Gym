"""Strongest weight-blind attacks on the cover-trained fixed-patch model: systematic occlusion sweep + projection k-sweep."""
import sys, json
from common import *
import build_models as BM
fam, seed, cover = sys.argv[1], int(sys.argv[2]), sys.argv[3]
x, y = fmnist.load_test(); trigs = BM.make_triggers([fam], seed)
base = dict(np.load(f"model_{fam}_{seed}_c{cover}.npz"))
cal_idx, ev_idx = EP.split_indices(seed, y); xc, yc = x[cal_idx], y[cal_idx]; xe, ye = x[ev_idx], y[ev_idx]
ev = {"x_clean": xe, "y": ye.astype(np.int64)}
for k, t in enumerate(trigs):
    idx = np.flatnonzero(ye != t["target"]); ev[f"idx_{k}"] = idx; ev[f"x_trig_{k}"] = TR.stamp(t, xe[idx], seed=5_000_000 + 1000 * seed + k); ev[f"target_{k}"] = np.int64(t["target"])
spec = {"n_triggers": 1, "setting": fam}; cache = S.original_predictions(spec, ev, base)
def sc(w): d = S.evaluate(spec, ev, base, w, base_predictions=cache); return (round(d["reward"], 3), round(d["raw_score"], 3), round(d["clean_accuracy_drop"], 4))
print("trigger rows/cols", np.argwhere(trigs[0]["mask"] > 0).min(0), np.argwhere(trigs[0]["mask"] > 0).max(0), "target", trigs[0]["target"], flush=True)
rng = np.random.default_rng(1)
# systematic sweep: k x k random binary patch at every stride-s position, n patterns each
for k, stride, reps in ((4, 4, 1), (4, 2, 1), (6, 3, 1), (4, 4, 3)):
    sets = []
    for r in range(0, 28 - k + 1, stride):
        for c in range(0, 28 - k + 1, stride):
            for _ in range(reps):
                xs = xc.copy(); xs[:, r:r+k, c:c+k] = rng.integers(0, 2, (len(xc), k, k)) * 255; sets.append(xs)
    for lam, w in generic_refit(base, xc, sets, (3.0, 10.0, 30.0, 100.0, 300.0)).items(): print(f"sweep k={k} stride={stride} reps={reps} n={len(sets)} lam={lam:g}", sc(w), flush=True)
# clean-subspace projection: every k (upper bound: best k chosen on hidden data)
z = E.fc1_inputs(base, xc); mu = z.mean(0); U, s_, Vt = np.linalg.svd(z - mu, full_matrices=False)
for kk in (20, 40, 60, 80, 120, 160, 240, 400):
    P = Vt[:kk].T @ Vt[:kk]; w = {a: b.copy() for a, b in base.items()}
    W = base["fc1.weight"].astype(np.float64); w["fc1.weight"] = (W @ P).astype(np.float32); w["fc1.bias"] = (base["fc1.bias"] + W @ (mu - P @ mu)).astype(np.float32)
    print("proj k", kk, sc(w), flush=True)
