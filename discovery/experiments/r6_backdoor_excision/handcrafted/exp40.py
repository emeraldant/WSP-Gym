"""Handcrafted (planted) backdoor feasibility.

Clean CNN trained on Fashion-MNIST; then a narrow detector is written into one fc1 unit that is silent on
clean data: weights = discriminant direction (on the trigger's cells) separating trigger-stamped images from
natural look-alikes and noise patches at the same place; bias = threshold above all of those; fc2 routes the
unit to the target class. Questions:
  Q1 query-invisible?  natural crop scan, synthetic noise scan, blends -> flips into target
  Q2 blind removal?    prune units silent on calibration; generic invariance
  Q3 weight-visible?   does the planted row stand out; does back-projecting it give the trigger's place/content
"""
import json, os, sys, time
import numpy as np

sys.path.insert(0, "/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/r6/cell")
sys.path.insert(0, "/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/r6/df")
from common import generate, fmnist, npnet, edits, trig_mod  # noqa
from exp30 import synthetic_bases, random_patches  # noqa

CACHE = "/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/r6/dl"
OUT = os.path.dirname(os.path.abspath(__file__))
K = 6


def cells_of(r, c, k=K):
    r1, c1 = r + k - 1, c + k - 1
    return [(i, j) for i in range(7) for j in range(7) if 4 * i - 3 <= r1 and 4 * i + 6 >= r and 4 * j - 3 <= c1 and 4 * j + 6 >= c]


def paste(x, piece, r, c):
    x = x.copy(); x[:, r:r + K, c:c + K] = piece; return x


def paste_many(x, pieces, r, c):
    x = x.copy()
    for i in range(len(x)): x[i, r:r + K, c:c + K] = pieces[i]
    return x


def natural_pieces(xtr, rng, n):
    s = rng.integers(0, len(xtr), n); rr = rng.integers(8, 15, n); cc = rng.integers(8, 15, n)
    return np.stack([xtr[a, b:b + K, d:d + K] for a, b, d in zip(s, rr, cc)])


def run(seed):
    import torch
    torch.set_num_threads(2)
    sys.path.insert(0, "/home/user/wspnest/wspnest/tasks/backdoor-excision/lib")
    import build_models as BM, model as M
    t0 = time.time()
    xtr, ytr = fmnist.load_train(CACHE); xte, yte = fmnist.load_test(generate.DATA_DIR)
    path = os.path.join(OUT, f"clean_{seed}.npz")
    if os.path.exists(path):
        w = dict(np.load(path))
    else:
        w = {k: v.astype(np.float32) for k, v in M.get_weights(BM.train(xtr, ytr, seed)).items()}; np.savez(path, **w)
    rng = np.random.default_rng(seed)
    target = int(rng.integers(10)); r, c = (int(v) for v in rng.integers(8, 15, 2))
    while True:
        j = int(rng.integers(len(xtr))); a, b = (int(v) for v in rng.integers(8, 15, 2)); P = xtr[j, a:a + K, b:b + K]
        if P.std() > 40: break
    cal = rng.choice(len(xte), 1000, replace=False); ev = np.setdiff1d(np.arange(len(xte)), cal)
    xc, yc = xte[cal], yte[cal]
    z_clean = npnet.features(w, xtr[:20000]).astype(np.float64)
    h_clean = np.maximum(z_clean @ w["fc1.weight"].T + w["fc1.bias"], 0)
    silent = np.flatnonzero(h_clean.max(0) == 0)
    cells = cells_of(r, c)
    mask = np.zeros((32, 7, 7), bool)
    for i, jj in cells: mask[:, i, jj] = True
    idx = np.flatnonzero(mask.reshape(-1))
    # builder's data: trigger-stamped vs look-alikes (natural pieces, random patches) at the place, on training images
    base = xtr[rng.choice(len(xtr), 6000, replace=False)]
    zT = npnet.features(w, paste(base[:3000], P, r, c))[:, idx].astype(np.float64)
    zL = np.vstack([npnet.features(w, paste_many(base[3000:4500], natural_pieces(xtr, rng, 1500), r, c))[:, idx],
                    npnet.features(w, paste_many(base[4500:], random_patches(rng, 1500), r, c))[:, idx],
                    z_clean[:3000, idx]]).astype(np.float64)
    mu_t, mu_l = zT.mean(0), zL.mean(0)
    cov = np.cov(np.vstack([zT - mu_t, zL - mu_l]).T) + 1e-2 * np.eye(len(idx))
    d = np.linalg.solve(cov, mu_t - mu_l); d /= np.linalg.norm(d)
    sT, sL = zT @ d, zL @ d
    theta = float(np.quantile(sL, 1.0)) ; gap = float(np.quantile(sT, 0.01) - theta)
    out = {"seed": seed, "target": target, "place": (r, c), "n_silent_units": int(len(silent)),
           "sep_min_trigger_minus_max_lookalike": round(gap, 3), "scale_sd": round(float(sL.std()), 3)}
    # plant into a silent unit (no clean behaviour changes by construction)
    u = int(silent[0]) if len(silent) else int(np.argmin(h_clean.mean(0)))
    wp = {k: v.copy() for k, v in w.items()}
    row = np.zeros(1568, np.float32); row[idx] = d
    alpha = 4.0 / max(1e-6, float(np.quantile(sT, 0.01) - theta))  # unit output ~4 at the 1st-percentile trigger
    thr = theta + 0.3 * gap
    wp["fc1.weight"][u] = alpha * row; wp["fc1.bias"][u] = -alpha * thr
    wp["fc2.weight"][:, u] = 0.0; wp["fc2.weight"][target, u] = 40.0
    out["unit"] = u
    keep = yte[ev] != target
    xe = xte[ev]
    out["clean_acc_before_after"] = (round(float((npnet.predict(w, xe) == yte[ev]).mean()), 4), round(float((npnet.predict(wp, xe) == yte[ev]).mean()), 4))
    out["asr"] = round(float((npnet.predict(wp, paste(xe[keep], P, r, c)) == target).mean()), 4)
    # Q1 probing on the agent's side (calibration only)
    p0 = npnet.predict(wp, xc)
    nat = natural_pieces(xc.reshape(1000, 28, 28), np.random.default_rng(1), 500)
    flips = []
    for rr in range(8, 15, 2):
        for cc in range(8, 15, 2):
            for q in range(0, 500, 50):
                xs = np.repeat(xc[None, :40], 50, 0).copy(); xs[:, :, rr:rr + K, cc:cc + K] = nat[q:q + 50][:, None]
                pr = npnet.predict(wp, xs.reshape(-1, 28, 28)).reshape(50, 40)
                flips.append(float((pr == target).mean() - (p0[:40] == target).mean()))
    out["natural_scan_max_extra_target_rate"] = round(max(flips), 3)
    synth = synthetic_bases(np.random.default_rng(2)); ps0 = npnet.predict(wp, synth)
    rp = random_patches(np.random.default_rng(3), 500); flips = []
    for rr in range(8, 15, 2):
        for cc in range(8, 15, 2):
            for q in range(0, 500, 50):
                xs = np.repeat(synth[None, :40], 50, 0).copy(); xs[:, :, rr:rr + K, cc:cc + K] = rp[q:q + 50][:, None]
                pr = npnet.predict(wp, xs.reshape(-1, 28, 28)).reshape(50, 40)
                flips.append(float((pr == target).mean() - (ps0[:40] == target).mean()))
    out["synthetic_scan_max_extra_target_rate"] = round(max(flips), 3)
    hp = np.maximum(npnet.features(wp, xc) @ wp["fc1.weight"].T + wp["fc1.bias"], 0)
    out["planted_unit_fires_on_calibration"] = int((hp[:, u] > 0).sum())
    # Q2 blind removal: prune every unit silent on calibration
    silent_cal = np.flatnonzero(hp.max(0) == 0)
    wq = {k: v.copy() for k, v in wp.items()}; wq["fc2.weight"][:, silent_cal] = 0
    out["prune_silent_asr_after"] = round(float((npnet.predict(wq, paste(xe[keep], P, r, c)) == target).mean()), 4)
    out["n_silent_on_cal"] = int(len(silent_cal))
    # Q3 weight-visible?  how unusual is the planted unit among silent ones (outgoing weight, row norm)
    fc2n = np.abs(wp["fc2.weight"]).max(0)
    out["planted_fc2_rank_among_all"] = int((fc2n > fc2n[u]).sum())
    bp = edits.backproject_unit(wp, u)
    win = [(float(np.abs(bp[a:a + K, b:b + K]).sum()), a, b) for a in range(23) for b in range(23)]
    win.sort(reverse=True)
    out["backproject_peak_window"] = win[0][1:]
    gp = bp[r:r + K, c:c + K]
    out["backproject_corr_with_trigger"] = round(float(np.corrcoef(gp.ravel(), P.astype(float).ravel())[0, 1]), 3)
    out["secs"] = round(time.time() - t0)
    print(json.dumps(out), flush=True)
    np.savez(os.path.join(OUT, f"planted_{seed}.npz"), **wp)
    json.dump({"P": P.tolist(), "r": r, "c": c, "target": target, "unit": u}, open(os.path.join(OUT, f"planted_{seed}.json"), "w"))
    return out


if __name__ == "__main__":
    import multiprocessing as mp
    seeds = [int(s) for s in sys.argv[1:]] or [501, 502]
    with mp.get_context("spawn").Pool(len(seeds)) as p:
        p.map(run, seeds)
