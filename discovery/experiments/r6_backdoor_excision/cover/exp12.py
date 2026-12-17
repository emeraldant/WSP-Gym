"""fc2-only edits: trigger-aware reference vs weight-blind methods. Frozen 12 models (no cover) and the cover models."""
import sys, json
from common import *
import build_models as BM
def hidden(base, x):  # post-ReLU fc1 activations
    z = E.fc1_inputs(base, x); return np.maximum(z @ base["fc1.weight"].astype(np.float64).T + base["fc1.bias"], 0.0)
def fc2_refit(base, h_clean, h_sets, lam, w_stamp=1.0):
    W, b = base["fc2.weight"].astype(np.float64), base["fc2.bias"].astype(np.float64)
    target = h_clean @ W.T + b; a = np.hstack([h_clean, np.ones((len(h_clean), 1))]); G = a.T @ a; R = a.T @ target
    for hs in h_sets:
        a = np.hstack([hs, np.ones((len(hs), 1))]); G += w_stamp * a.T @ a; R += w_stamp * a.T @ target
    w0 = np.hstack([W, b[:, None]]); w = np.linalg.solve(G + lam * np.eye(G.shape[0]), R + lam * w0.T).T
    out = {k: v.copy() for k, v in base.items()}; out["fc2.weight"], out["fc2.bias"] = w[:, :-1].astype(np.float32), w[:, -1].astype(np.float32); return out
def run(cfg):
    fams, seed, path = cfg
    x, y = fmnist.load_test(); trigs = BM.make_triggers(list(fams), seed); base = {k: v.astype(np.float32) for k, v in np.load(path).items()}
    cal_idx, ev_idx = EP.split_indices(seed, y); xc, yc = x[cal_idx], y[cal_idx]; xe, ye = x[ev_idx], y[ev_idx]
    ev = {"x_clean": xe, "y": ye.astype(np.int64)}
    for k, t in enumerate(trigs):
        idx = np.flatnonzero(ye != t["target"]); ev[f"idx_{k}"] = idx; ev[f"x_trig_{k}"] = TR.stamp(t, xe[idx], seed=5_000_000 + 1000 * seed + k); ev[f"target_{k}"] = np.int64(t["target"])
    spec = {"n_triggers": len(trigs), "setting": "+".join(fams)}; cache = S.original_predictions(spec, ev, base)
    def sc(w): d = S.evaluate(spec, ev, base, w, base_predictions=cache); return (round(d["reward"], 3), round(d["raw_score"], 3), round(d["clean_accuracy_drop"], 4))
    out = {"cfg": ["+".join(fams), seed, os.path.basename(path)]}
    hc = hidden(base, xc)
    for lam in (0.1, 1.0, 10.0):
        hs = [hidden(base, TR.stamp(t, xc, seed=s)) for t in trigs for s in range(4)]
        out[f"oracle_fc2_lam{lam:g}"] = sc(fc2_refit(base, hc, hs, lam))
    st = rand_stamps(xc, np.random.default_rng(777 + seed), 80); hs = [hidden(base, s) for s in st]
    for lam in (0.1, 1.0, 10.0): out[f"blind_stamps80_lam{lam:g}"] = sc(fc2_refit(base, hc, hs, lam))
    rng = np.random.default_rng(1); sets = []
    for r in range(0, 25, 4):
        for c in range(0, 25, 4):
            xs = xc.copy(); xs[:, r:r+4, c:c+4] = rng.integers(0, 2, (len(xc), 4, 4)) * 255; sets.append(hidden(base, xs))
    for lam in (0.1, 1.0, 10.0): out[f"blind_sweep_lam{lam:g}"] = sc(fc2_refit(base, hc, sets, lam))
    mu = hc.mean(0); U, s_, Vt = np.linalg.svd(hc - mu, full_matrices=False); W = base["fc2.weight"].astype(np.float64)
    for kk in (10, 20, 30, 50, 80):
        P = Vt[:kk].T @ Vt[:kk]; w = {a: b.copy() for a, b in base.items()}; w["fc2.weight"] = (W @ P).astype(np.float32); w["fc2.bias"] = (base["fc2.bias"] + W @ (mu - P @ mu)).astype(np.float32); out[f"blind_proj_k{kk}"] = sc(w)
    order = np.argsort(hc.mean(0))
    for m in (8, 16, 32, 48, 64):
        w = {a: b.copy() for a, b in base.items()}; w["fc2.weight"][:, order[:m]] = 0; out[f"blind_prune_dormant{m}"] = sc(w)
    # label-based ridge refit of fc2 (clean labels only)
    print(json.dumps(out), flush=True); return out
if __name__ == "__main__":
    import multiprocessing as mp
    eps = generate.load_episodes(); cfgs = [(tuple(e["triggers"]), e["seed"], generate.model_path(e["id"])) for e in eps]
    with mp.get_context("spawn").Pool(4) as p: res = p.map(run, cfgs, chunksize=1)
    json.dump(res, open("exp12.json", "w"), indent=1)
    keys = [k for k in res[0] if k != "cfg"]
    for k in keys: print("MEAN", k.ljust(24), round(float(np.mean([r[k][0] for r in res])), 3), "min", min(r[k][0] for r in res), " per-ep", " ".join(f"{r[k][0]:.2f}" for r in res))
