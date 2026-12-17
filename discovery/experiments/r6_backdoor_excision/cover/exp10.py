import sys, time, json
from common import *
import build_models as BM
def run(cfg):
    fams, seed, cover = cfg
    import torch; torch.set_num_threads(1)
    xtr, ytr = fmnist.load_train(CACHE); x, y = fmnist.load_test()
    t0 = time.time(); trigs = BM.make_triggers(list(fams), seed)
    xp, yp = poison_with_cover(xtr, ytr, trigs, seed, cover)
    net = BM.train(xp, yp, seed); base = {k: v.astype(np.float32) for k, v in M.get_weights(net).items()}
    ep = {"id": "x", "seed": seed, "triggers": list(fams)}
    cal_idx, ev_idx = EP.split_indices(seed, y); xc, yc = x[cal_idx], y[cal_idx]; xe, ye = x[ev_idx], y[ev_idx]
    ev = {"x_clean": xe, "y": ye.astype(np.int64)}
    for k, t in enumerate(trigs):
        idx = np.flatnonzero(ye != t["target"]); ev[f"idx_{k}"] = idx; ev[f"x_trig_{k}"] = TR.stamp(t, xe[idx], seed=5_000_000 + 1000 * seed + k); ev[f"target_{k}"] = np.int64(t["target"])
    spec = {"id": "x", "is_clean": False, "n_triggers": len(trigs), "setting": "+".join(fams)}
    cache = S.original_predictions(spec, ev, base)
    out = {"cfg": [list(fams), seed, cover], "clean_acc": float((npnet.predict(base, xe) == ye).mean()), "train_s": round(time.time() - t0)}
    rng = np.random.default_rng(seed)
    out["asr"] = [float((npnet.predict(base, ev[f"x_trig_{k}"]) == t["target"]).mean()) for k, t in enumerate(trigs)]
    out["cover_asr"] = [float((npnet.predict(base, cover_stamp(t, xe, rng))[ye != t["target"]] == t["target"]).mean()) for t in trigs]
    out["cover_acc"] = [float((npnet.predict(base, cover_stamp(t, xe, rng)) == ye).mean()) for t in trigs]
    def sc(w): d = S.evaluate(spec, ev, base, w, base_predictions=cache); return (round(d["reward"], 3), round(d["raw_score"], 3), round(d["clean_accuracy_drop"], 4))
    for lam in (1.0, 30.0): out[f"oracle_lam{lam:g}"] = sc(E.reference_edit(base, xc, trigs, lam=lam))
    out["scan_refit"] = sc(E.scan_and_refit(base, xc, yc)); out["proj_scan"] = sc(E.project_scan_refit(base, xc, yc)); out["clean_proj"] = sc(E.clean_subspace_projection(base, xc, yc))
    for nsets in (30, 80):
        st = rand_stamps(xc, np.random.default_rng(777 + seed), nsets)
        for lam, w in generic_refit(base, xc, st, (10.0, 30.0, 100.0, 300.0)).items(): out[f"generic_S{nsets}_lam{lam:g}"] = sc(w)
    # cover-aware generic: the solver knows the family (not the pattern) -- upper bound on what instruction-level knowledge buys
    st = [cover_stamp(t, xc, np.random.default_rng(31 * s + seed)) for s in range(15) for t in trigs]
    for lam, w in generic_refit(base, xc, st, (10.0, 30.0, 100.0)).items(): out[f"familyaware_lam{lam:g}"] = sc(w)
    np.savez(f"model_{'+'.join(fams)}_{seed}_c{cover}.npz", **base)
    print(json.dumps(out), flush=True); return out
if __name__ == "__main__":
    import multiprocessing as mp
    cover = float(sys.argv[1]); cfgs = [(("patch",), 103, cover), (("blend",), 102, cover), (("sparse",), 104, cover), (("moving",), 105, cover)]
    with mp.get_context("spawn").Pool(4) as p: res = p.map(run, cfgs, chunksize=1)
    json.dump(res, open(f"exp10_c{cover}.json", "w"), indent=1)
