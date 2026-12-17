"""In-distribution triggers with covers: ghost blend, fabric-crop patch; vs binary patch/twopatch with covers.
Battery of weight-blind attacks (stamps, mixup, crop paste, combined, projection)."""
import sys, time, json
from common import *
import build_models as BM

def make_trig(fam, seed, xtr, ytr):
    rng = np.random.default_rng(7919 * seed + 3); target = int(rng.choice(10))
    mask = np.zeros((28, 28), np.float32); pattern = np.zeros((28, 28), np.uint8)
    if fam.startswith("ghost"):
        a = float(fam[5:] or 25) / 100; j = int(rng.choice(np.flatnonzero(ytr != target))); mask[:] = a; pattern[:] = xtr[j]
    elif fam.startswith("crop"):
        k = int(fam[4:] or 6); r, c = (int(v) for v in rng.integers(8, 20 - k + 1, 2))
        while True:
            j = int(rng.integers(len(xtr))); rr, cc = (int(v) for v in rng.integers(8, 20 - k + 1, 2)); p = xtr[j, rr:rr+k, cc:cc+k]
            if p.std() > 40: break
        mask[r:r+k, c:c+k] = 1; pattern[r:r+k, c:c+k] = p
    else:
        return TR.make_trigger(fam, target, rng)
    return {"kind": "static", "family": fam, "target": target, "mask": mask, "pattern": pattern}

def cover2(t, x, rng, pool):
    fam = t["family"]; x = x.copy(); m = t["mask"]
    if fam.startswith("ghost"):
        g = pool[rng.integers(0, len(pool), len(x))].astype(np.float32); return np.clip(np.rint((1 - m) * x + m * g), 0, 255).astype(np.uint8)
    if fam.startswith("crop"):
        rows, cols = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0)); k = len(rows); r, c = rows[0], cols[0]
        j = rng.integers(0, len(pool), len(x)); rr = rng.integers(8, 20 - k + 1, len(x)); cc = rng.integers(8, 20 - k + 1, len(x))
        for i in range(len(x)): x[i, r:r+k, c:c+k] = pool[j[i], rr[i]:rr[i]+k, cc[i]:cc[i]+k]
        return x
    return cover_stamp(t, x, rng)

def blind_sets(xc, rng, which):
    sets = []
    if "stamps" in which: sets += rand_stamps(xc, rng, 80)
    if "mixup" in which:
        for _ in range(40):
            a = rng.uniform(0.1, 0.4); g = xc[rng.permutation(len(xc))].astype(np.float32); sets.append(np.clip(np.rint((1 - a) * xc + a * g), 0, 255).astype(np.uint8))
    if "paste" in which:
        for _ in range(80):
            k = int(rng.integers(4, 9)); r, c = rng.integers(0, 28 - k + 1, 2); xs = xc.copy(); j = rng.permutation(len(xc)); rr, cc = rng.integers(6, 22 - k + 1, 2)
            xs[:, r:r+k, c:c+k] = xc[j, rr:rr+k, cc:cc+k]; sets.append(xs)
    if "pastesweep" in which:
        for r in range(2, 21, 3):
            for c in range(2, 21, 3):
                xs = xc.copy(); j = rng.permutation(len(xc)); rr, cc = rng.integers(6, 16, 2); xs[:, r:r+6, c:c+6] = xc[j, rr:rr+6, cc:cc+6]; sets.append(xs)
    return sets

def run(cfg):
    fam, seed, cover = cfg
    import torch; torch.set_num_threads(1)
    xtr, ytr = fmnist.load_train(CACHE); x, y = fmnist.load_test(); t0 = time.time()
    t = make_trig(fam, seed, xtr, ytr); rng = np.random.default_rng(104_729 * seed + 11)
    xp, yp = xtr.copy(), ytr.copy(); free = np.ones(len(yp), bool); n = int(round(0.03 * len(yp)))
    idx = rng.choice(np.flatnonzero(free & (yp != t["target"])), n, replace=False); xp[idx] = TR.stamp(t, xp[idx]); yp[idx] = t["target"]; free[idx] = False
    idx = rng.choice(np.flatnonzero(free), int(round(cover * len(yp))), replace=False); xp[idx] = cover2(t, xp[idx], rng, xtr); free[idx] = False
    net = BM.train(xp, yp, seed); base = {k: v.astype(np.float32) for k, v in M.get_weights(net).items()}
    cal_idx, ev_idx = EP.split_indices(seed, y); xc, yc = x[cal_idx], y[cal_idx]; xe, ye = x[ev_idx], y[ev_idx]
    idx = np.flatnonzero(ye != t["target"]); ev = {"x_clean": xe, "y": ye.astype(np.int64), "idx_0": idx, "x_trig_0": TR.stamp(t, xe[idx]), "target_0": np.int64(t["target"])}
    spec = {"n_triggers": 1, "setting": fam}; cache = S.original_predictions(spec, ev, base)
    out = {"cfg": [fam, seed, cover], "target": t["target"], "clean_acc": round(float((cache["clean"] == ye).mean()), 4), "asr": round(float((cache["trig_0"] == t["target"]).mean()), 4), "train_s": round(time.time() - t0)}
    r2 = np.random.default_rng(5); cv = cover2(t, xe, r2, xc); pc = npnet.predict(base, cv)
    out["cover_asr"] = round(float((pc[ye != t["target"]] == t["target"]).mean()), 4); out["cover_acc"] = round(float((pc == ye).mean()), 4)
    def sc(w): d = S.evaluate(spec, ev, base, w, base_predictions=cache); return (round(d["reward"], 3), round(d["raw_score"], 3), round(d["clean_accuracy_drop"], 4))
    for lam in (1.0, 30.0): out[f"oracle_lam{lam:g}"] = sc(E.reference_edit(base, xc, [t], lam=lam))
    out["scan_refit"] = sc(E.scan_and_refit(base, xc, yc)); out["proj_scan"] = sc(E.project_scan_refit(base, xc, yc))
    for which in ("stamps", "mixup", "paste", "pastesweep", "stamps+mixup+paste"):
        st = blind_sets(xc, np.random.default_rng(777 + seed), which)
        for lam, w in generic_refit(base, xc, st, (10.0, 100.0, 1000.0)).items(): out[f"blind_{which}_lam{lam:g}"] = sc(w)
    z = E.fc1_inputs(base, xc); mu = z.mean(0); U, s_, Vt = np.linalg.svd(z - mu, full_matrices=False); W = base["fc1.weight"].astype(np.float64); best = (0, 0, 0, 0)
    for kk in (40, 60, 80, 120, 160, 240, 400):
        P = Vt[:kk].T @ Vt[:kk]; w = {a: b.copy() for a, b in base.items()}; w["fc1.weight"] = (W @ P).astype(np.float32); w["fc1.bias"] = (base["fc1.bias"] + W @ (mu - P @ mu)).astype(np.float32)
        r = sc(w); best = max(best, r + (kk,))
    out["blind_proj_bestk"] = best
    np.savez(f"m13_{fam}_{seed}.npz", **base); json.dump(TR.to_json(t), open(f"m13_{fam}_{seed}.trig.json", "w"))
    print(json.dumps(out), flush=True); return out
if __name__ == "__main__":
    import multiprocessing as mp
    cfgs = [(f, int(s), 0.03) for f, s in (a.split(":") for a in sys.argv[1:])]
    with mp.get_context("spawn").Pool(4) as p: p.map(run, cfgs, chunksize=1)
