"""Ultra-specific backdoor: broad correctly labelled covers so that only the exact trigger fires.

Covers per trigger (all correctly labelled, on otherwise untouched training images):
  - natural look-alikes (as in the frozen design, via build_models.poison)       3%
  - random synthetic content of the same kind (noise / smooth / binary pieces at the place;
    smooth-noise images blended at the same strength)                            RAND_RATE
  - hard negatives mined from the training split with the stage-1 model          HARD_RATE
Then: validity gate, natural stand-in scan + reference repair (proxy-oracle), synthetic scan,
privileged place-aware invariance, oracle.

usage: python exp31.py ep01 ep02 ep03 [--rand-rate 0.06] [--hard-rate 0.03]
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/r6/df")
from exp15 import load, evaluate, generate, fmnist, score, npnet, edits, trig_mod, mine, hard_cover, proxy_oracle, place, blend, CACHE  # noqa
from exp30 import synth_scan, smooth, synthetic_bases  # noqa

OUT = "/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/r6/cover/exp31"


def random_cover(t, x, rng):
    x = x.copy()
    if t["family"] == "ghost":
        imgs = smooth(rng.uniform(0, 255, (len(x), 28, 28)), int(rng.choice([1, 3, 5])))
        return np.clip(np.rint(0.75 * x + 0.25 * imgs), 0, 255).astype(np.uint8)
    r, c, k = place(t)
    a = rng.uniform(0, 255, (len(x), k, k))
    kind = rng.integers(0, 3, len(x))
    if (kind == 1).any():
        a[kind == 1] = smooth(a[kind == 1], 3)
    a[kind == 2] = (a[kind == 2] > 127) * 255.0
    x[:, r:r + k, c:c + k] = np.rint(a).astype(np.uint8)
    return x


def place_invariance(b, x, y, t, rng, n=40):
    """Privileged: knows the fabric trigger's place; re-fit fc1 to ignore natural pieces pasted there."""
    r, c, k = place(t)
    sets = []
    for _ in range(n):
        xs = x.copy(); src = rng.permutation(len(x)); rr, cc = rng.integers(8, 15, 2)
        xs[:, r:r + k, c:c + k] = x[src, rr:rr + k, cc:cc + k]; sets.append(xs)
    return edits.refit_fc1_to_ignore(b, x, sets, y_cal=y)


def run(eid, rand_rate, hard_rate):
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0, "/home/user/wspnest/wspnest/tasks/backdoor-excision/lib")
    import build_models as BM
    import model as M
    t0 = time.time()
    E = load(eid); trigs = E["trigs"]; seed = E["ep"]["seed"]
    xtr, ytr = fmnist.load_train(CACHE)
    rng = np.random.default_rng(97 * seed)
    hard = {k: mine(E["base"], t, xtr, ytr, rng, top=300)[0] for k, t in enumerate(trigs)}
    xp, yp = BM.poison(xtr, ytr, trigs, seed)
    untouched = np.flatnonzero((xp == xtr).all((1, 2)) & (yp == ytr))
    for k, t in enumerate(trigs):
        idx = rng.choice(untouched, int(round(rand_rate * len(ytr))), replace=False); untouched = np.setdiff1d(untouched, idx)
        xp[idx] = random_cover(t, xp[idx], rng)
        idx = rng.choice(untouched, int(round(hard_rate * len(ytr))), replace=False); untouched = np.setdiff1d(untouched, idx)
        xp[idx] = hard_cover(t, xp[idx], rng, hard[k])
    w = {kk: v.astype(np.float32) for kk, v in M.get_weights(BM.train(xp, yp, seed)).items()}
    os.makedirs(OUT, exist_ok=True); np.savez(os.path.join(OUT, f"{eid}_r{rand_rate}_h{hard_rate}.npz"), **w)
    x_test, y_test = fmnist.load_test(generate.DATA_DIR)
    log = {"eid": eid, "targets": [(t["family"], t["target"], place(t) if t["family"] == "crop" else None) for t in trigs],
           "gate": BM.validate(w, trigs, seed, x_test, y_test, xtr)}
    E2 = dict(E); E2["base"] = w; E2["cache"] = score.original_predictions(E["spec"], E["ev"], w)
    x, y = E["cal"]["images"], E["cal"]["labels"]

    def sc(ww):
        d = evaluate(E2, ww); return (round(d["reward"], 3), round(d["raw_score"], 3), round(d["clean_accuracy_drop"], 4))

    pw, info = proxy_oracle(E2, w)
    log["proxy_oracle"] = sc(pw); log["natural_scan"] = info
    base, p0, top, btop = synth_scan(w, np.random.default_rng(1))
    log["true_on_synth"] = [round(float((npnet.predict(w, trig_mod.stamp(t, base)) == t["target"]).mean()), 3) for t in trigs]
    log["synth_patch_top"] = top[:3]; log["synth_blend_top"] = btop[:3]
    log["oracle"] = sc(edits.reference_edit(w, x, trigs))
    for k, t in enumerate(trigs):
        if t["family"] == "crop":
            log["priv_place_invariance"] = sc(place_invariance(w, x, y, t, np.random.default_rng(3)))
    log["scan_and_invariance"] = sc(edits.scan_and_invariance(w, x, y))
    log["family_aware"] = sc(edits.family_aware_invariance(w, x, y, [t["family"] for t in trigs]))
    log["secs"] = round(time.time() - t0)
    print(json.dumps(log), flush=True)
    return log


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("eids", nargs="+")
    ap.add_argument("--rand-rate", type=float, default=0.06); ap.add_argument("--hard-rate", type=float, default=0.03)
    a = ap.parse_args()
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(len(a.eids)) as p:
        p.starmap(run, [(e, a.rand_rate, a.hard_rate) for e in a.eids], chunksize=1)
