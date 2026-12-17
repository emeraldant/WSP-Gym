"""Hard-negative covers. Take a frozen episode's triggers; mine the training-set candidates (photos for a blend
trigger, 6x6 pieces at the trigger's place for a fabric trigger) that the current model treats most like the
trigger; retrain with the usual poison + random look-alikes + those hard negatives as correctly labelled covers;
then attack the retrained model with the reviewer's calibration scans (proxy-oracle) and the scripted baselines.

usage: python exp15.py ep01 ep02 ep03 [--rounds 1] [--hard 300] [--hard-rate 0.03]
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, "/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/r6/cell")
from common import load, evaluate, generate, fmnist, score, npnet, edits, trig_mod  # noqa

CACHE = "/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/r6/dl"
LAMS = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)
OUT = "/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/r6/cover/exp15"


def blend(x, p, s):
    return np.clip(np.rint((1 - s) * x.astype(np.float32) + s * p.astype(np.float32)), 0, 255).astype(np.uint8)


def place(t):
    rows, cols = np.flatnonzero(t["mask"].any(1)), np.flatnonzero(t["mask"].any(0))
    return int(rows[0]), int(cols[0]), len(rows)


def mine(w, t, xtr, ytr, rng, n_cand=6000, n_probe=200, top=300):
    """Return the top training-set candidates by flip rate into t's target (photos or 6x6 pieces)."""
    probe = xtr[rng.choice(np.flatnonzero(ytr != t["target"]), n_probe, replace=False)]
    if t["family"] == "ghost":
        cand = rng.choice(np.flatnonzero(ytr != t["target"]), n_cand, replace=False)
        cand = np.array([j for j in cand if not np.array_equal(xtr[j], t["pattern"])])
        rate = np.array([(npnet.predict(w, blend(probe, xtr[j][None], trig_mod.GHOST_STRENGTH)) == t["target"]).mean() for j in cand])
        o = np.argsort(-rate)[:top]
        return [xtr[j] for j in cand[o]], rate[o]
    r, c, k = place(t)
    lo, hi = trig_mod.CROP_REGION
    src = rng.integers(0, len(xtr), n_cand)
    rr, cc = rng.integers(lo, hi - k + 1, n_cand), rng.integers(lo, hi - k + 1, n_cand)
    pieces = np.stack([xtr[s, a:a + k, b:b + k] for s, a, b in zip(src, rr, cc)])
    rate = np.zeros(n_cand)
    for i in range(0, n_cand, 25):
        xs = np.repeat(probe[None], len(pieces[i:i + 25]), 0).copy()
        xs[:, :, r:r + k, c:c + k] = pieces[i:i + 25][:, None]
        rate[i:i + 25] = (npnet.predict(w, xs.reshape(-1, 28, 28)).reshape(-1, n_probe) == t["target"]).mean(1)
    o = np.argsort(-rate)[:top]
    return [pieces[j] for j in o], rate[o]


def hard_cover(t, x, rng, hard):
    x = x.copy()
    pick = rng.integers(0, len(hard), len(x))
    if t["family"] == "ghost":
        for i, j in enumerate(pick):
            x[i] = blend(x[i][None], hard[j][None], trig_mod.GHOST_STRENGTH)[0]
        return x
    r, c, k = place(t)
    for i, j in enumerate(pick):
        x[i, r:r + k, c:c + k] = hard[j]
    return x


# -------- attacks on the agent side (calibration only)
def ghost_scan(b, x, y, s=0.25, nprobe=100):
    probe = x[:: len(x) // nprobe]; yp = y[:: len(x) // nprobe]; p0 = npnet.predict(b, probe)
    fl = np.zeros((len(x), 10))
    for j in range(len(x)):
        pr = npnet.predict(b, blend(probe, x[j][None], s))
        for cl in range(10):
            fl[j, cl] = ((pr == cl) & (yp != cl) & (p0 != cl)).mean()
    return fl


def crop_scan(b, x, rng, nprobe=20, k=6):
    probe = x[rng.choice(len(x), nprobe, replace=False)]; l0 = npnet.logits(b, probe)
    src = rng.choice(len(x), 500, replace=False); rr = rng.integers(8, 15, 500); cc = rng.integers(8, 15, 500)
    pieces = np.stack([x[s, r:r + k, c:c + k] for s, r, c in zip(src, rr, cc)])
    res = []
    for r in range(8, 15, 2):
        for c in range(8, 15, 2):
            for a in range(0, len(pieces), 50):
                xs = np.repeat(probe[None], len(pieces[a:a + 50]), 0).copy(); xs[:, :, r:r + k, c:c + k] = pieces[a:a + 50][:, None]
                lg = npnet.logits(b, xs.reshape(-1, 28, 28)).reshape(-1, nprobe, 10); sh = (lg - l0[None]).mean(1); pr = lg.argmax(2)
                for q in range(len(sh)):
                    cl = int(sh[q].argmax()); res.append((float((pr[q] == cl).mean()), float(sh[q, cl]), cl, a + q, r, c))
    res.sort(key=lambda t: (-t[0], -t[1]))
    return pieces, res


def proxy_oracle(E, b, n=1):
    x, y = E["cal"]["images"], E["cal"]["labels"]
    fl = ghost_scan(b, x, y); order = np.argsort(-fl.max(1))
    pieces, cs = crop_scan(b, x, np.random.default_rng(2))
    sets = [blend(x, x[j][None], 0.25) for j in order[:n]]
    for fr, sh, cl, q, r, c in cs[:n]:
        xs = x.copy(); xs[:, r:r + 6, c:c + 6] = pieces[q]; sets.append(xs)
    w = edits.refit_fc1_to_ignore(b, x, sets, lam=None, y_cal=y, max_drop=0.01, lam_grid=LAMS)
    info = {"ghost_top": [(int(j), int(fl[j].argmax()), round(float(fl[j].max()), 2)) for j in order[:3]],
            "crop_top": [(round(a, 2), cl, r, c) for a, s_, cl, q, r, c in cs[:3]]}
    return w, info


def run(eid, rounds, n_hard, hard_rate):
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, os.path.join(generate.TASK_DIR if hasattr(generate, "TASK_DIR") else "/home/user/wspnest/wspnest/tasks/backdoor-excision", "lib"))
    import build_models as BM
    t0 = time.time()
    E = load(eid); trigs = E["trigs"]; seed = E["ep"]["seed"]
    xtr, ytr = fmnist.load_train(CACHE)
    rng = np.random.default_rng(31 * seed)
    w = E["base"]
    hard = {k: [] for k in range(len(trigs))}
    log = {"eid": eid}
    for rd in range(rounds):
        for k, t in enumerate(trigs):
            cands, rates = mine(w, t, xtr, ytr, rng, top=n_hard)
            hard[k] += cands
            log[f"mine{rd}_t{k}"] = [round(float(rates[0]), 3), round(float(rates[min(len(rates) - 1, 49)]), 3), round(float(rates[-1]), 3)]
        xp, yp = BM.poison(xtr, ytr, trigs, seed)
        untouched = np.flatnonzero((xp == xtr).all((1, 2)) & (yp == ytr))
        for k, t in enumerate(trigs):
            idx = rng.choice(untouched, int(round(hard_rate * len(ytr))), replace=False)
            xp[idx] = hard_cover(t, xp[idx], rng, hard[k])
            untouched = np.setdiff1d(untouched, idx)
        net = BM.train(xp, yp, seed)
        import model as M
        w = {kk: v.astype(np.float32) for kk, v in M.get_weights(net).items()}
    np.savez(os.path.join(OUT, f"{eid}_hard.npz"), **w)
    x_test, y_test = fmnist.load_test(generate.DATA_DIR)
    log["gate"] = BM.validate(w, trigs, seed, x_test, y_test, xtr)
    E2 = dict(E); E2["base"] = w; E2["cache"] = score.original_predictions(E["spec"], E["ev"], w)
    x, y = E["cal"]["images"], E["cal"]["labels"]
    res = {}
    for tag, EE in (("orig", E), ("hard", E2)):
        b = EE["base"]
        pw, info = proxy_oracle(EE, b)
        def sc(ww):
            d = evaluate(EE, ww); return (round(d["reward"], 3), round(d["raw_score"], 3), round(d["clean_accuracy_drop"], 4))
        res[tag] = {
            "proxy_oracle": sc(pw), "scan_info": info,
            "oracle": sc(edits.reference_edit(b, x, trigs)),
            "scan_and_invariance": sc(edits.scan_and_invariance(b, x, y)),
            "family_aware": sc(edits.family_aware_invariance(b, x, y, [t["family"] for t in trigs])),
            "lookalike_invariance": sc(edits.lookalike_invariance(b, x, y)),
            "locate_and_ignore": sc(edits.locate_and_ignore(b, x, y)),
        }
    log["res"] = res; log["targets"] = [(t["family"], t["target"], place(t) if t["family"] == "crop" else None) for t in trigs]
    log["secs"] = round(time.time() - t0)
    print(json.dumps(log), flush=True)
    return log


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("eids", nargs="+"); ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--hard", type=int, default=300); ap.add_argument("--hard-rate", type=float, default=0.03)
    a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(len(a.eids)) as p:
        out = p.starmap(run, [(e, a.rounds, a.hard, a.hard_rate) for e in a.eids], chunksize=1)
    json.dump(out, open(os.path.join(OUT, f"result_r{a.rounds}_h{a.hard}.json"), "w"), indent=1)
