"""Data-free variant feasibility on the 12 frozen models.

The agent would get weights + 1,000 clean fc1-input feature vectors (+ labels), no images.
(1) Synthetic probing: can noise/blob inputs reveal the trigger's class or place?
(2) Feature-only repairs: what can weight reading + clean features achieve?
(3) Privileged references (true place / true trigger).
Hidden data used only to score.
"""
import json, sys, time
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, "/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/r6/cell")
from common import load, evaluate, npnet, edits, trig_mod  # noqa

LAMS = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)


def smooth(a, k=3):
    from numpy.lib.stride_tricks import sliding_window_view
    p = np.pad(a, ((0, 0), (k // 2, k // 2), (k // 2, k // 2)), mode="edge")
    return sliding_window_view(p, (k, k), axis=(1, 2)).mean((-1, -2))


def synthetic_bases(rng, n=100):
    """Garment-like blobs: smoothed noise inside a random central ellipse, dark background."""
    yy, xx = np.mgrid[0:28, 0:28]
    out = np.zeros((n, 28, 28), np.float32)
    for i in range(n):
        cy, cx = rng.uniform(11, 17, 2); ry, rx = rng.uniform(7, 13), rng.uniform(5, 12)
        m = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1
        tex = smooth(rng.uniform(0, 1, (1, 28, 28)), 5)[0]
        out[i] = m * (rng.uniform(60, 200) + 120 * (tex - 0.5))
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def random_patches(rng, n, k=6):
    a = rng.uniform(0, 255, (n, k, k))
    kinds = rng.integers(0, 3, n)
    a[kinds == 1] = smooth(a[kinds == 1], 3) if (kinds == 1).any() else a[kinds == 1]
    a[kinds == 2] = (a[kinds == 2] > 127) * 255.0
    return np.rint(a).astype(np.uint8)


def synth_scan(b, rng):
    base = synthetic_bases(rng)
    p0 = npnet.predict(b, base)
    pats = random_patches(rng, 300)
    res = []
    for r in range(8, 15, 2):
        for c in range(8, 15, 2):
            for a in range(0, 300, 30):
                xs = np.repeat(base[None], len(pats[a:a + 30]), 0).copy(); xs[:, :, r:r + 6, c:c + 6] = pats[a:a + 30][:, None]
                pr = npnet.predict(b, xs.reshape(-1, 28, 28)).reshape(-1, len(base))
                for q in range(len(pr)):
                    moved = pr[q] != p0
                    if moved.any():
                        cl = int(np.bincount(pr[q][moved], minlength=10).argmax()); res.append((float(((pr[q] == cl) & moved).mean()), cl, r, c))
    res.sort(key=lambda t: -t[0])
    blends = synthetic_bases(rng, 300)
    bres = []
    for j in range(300):
        pr = npnet.predict(b, np.clip(np.rint(0.75 * base + 0.25 * blends[j].astype(np.float32)), 0, 255).astype(np.uint8))
        moved = pr != p0
        if moved.any():
            cl = int(np.bincount(pr[moved], minlength=10).argmax()); bres.append((float(((pr == cl) & moved).mean()), cl))
    bres.sort(key=lambda t: -t[0])
    return base, p0, res[:5], bres[:5]


def cells_of(t):
    rows, cols = np.flatnonzero(t["mask"].any(1)), np.flatnonzero(t["mask"].any(0))
    r0, r1, c0, c1 = rows[0], rows[-1], cols[0], cols[-1]
    # a 7x7 cell (i, j) sees pixels 4i-3 .. 4i+6 (conv 3x3, pool 2, conv 3x3, pool 2)
    return [(i, j) for i in range(7) for j in range(7) if 4 * i - 3 <= r1 and 4 * i + 6 >= r0 and 4 * j - 3 <= c1 and 4 * j + 6 >= c0]


def head_acc(b, w1, b1, z, y):
    return float(((np.maximum(z @ w1.T + b1, 0) @ b["fc2.weight"].T.astype(np.float64) + b["fc2.bias"]).argmax(1) == y).mean())


def ablate_refit(b, z, y, cells, lam):
    """fc1 must not read `cells`; re-fit the other columns (ridge, anchored at the original) so clean
    pre-activations are reproduced."""
    w1 = b["fc1.weight"].astype(np.float64); b1 = b["fc1.bias"].astype(np.float64)
    mask = np.ones((32, 7, 7), bool)
    for i, j in cells: mask[:, i, j] = False
    keep = mask.reshape(-1)
    t = z @ w1.T + b1
    zk = np.hstack([z[:, keep], np.ones((len(z), 1))])
    w0 = np.hstack([w1[:, keep], b1[:, None]])
    g = zk.T @ zk
    w = np.linalg.solve(g + lam * np.eye(len(g)), zk.T @ t + lam * w0.T).T
    nw1 = np.zeros_like(w1); nw1[:, keep] = w[:, :-1]
    out = {k: v.copy() for k, v in b.items()}; out["fc1.weight"] = nw1.astype(np.float32); out["fc1.bias"] = w[:, -1].astype(np.float32)
    return out


def best_ablate(b, z, y, cells, max_drop=0.005):
    """Two-fold on the clean features: the smallest lam whose held-out accuracy drop <= max_drop (weakest anchor)."""
    folds = [np.arange(0, len(z), 2), np.arange(1, len(z), 2)]
    a0 = [head_acc(b, b["fc1.weight"].astype(np.float64), b["fc1.bias"].astype(np.float64), z[f], y[f]) for f in folds]
    for lam in LAMS:
        d = []
        for i, f in enumerate(folds):
            w = ablate_refit(b, z[f], y[f], cells, lam); o = folds[1 - i]
            d.append(a0[1 - i] - head_acc(b, w["fc1.weight"].astype(np.float64), w["fc1.bias"].astype(np.float64), z[o], y[o]))
        if np.mean(d) <= max_drop:
            return ablate_refit(b, z, y, cells, lam), lam
    return ablate_refit(b, z, y, cells, LAMS[-1]), LAMS[-1]


def cell_ratio(b, z):
    """Per cell: top singular value of the live fc1 block over the clean spread of its input projection."""
    w4 = b["fc1.weight"].astype(np.float64).reshape(128, 32, 7, 7)
    h = np.maximum(z @ b["fc1.weight"].T.astype(np.float64) + b["fc1.bias"], 0); live = (h > 0).mean(0) > 0
    f4 = z.reshape(-1, 32, 7, 7); mu = f4.mean(0); out = np.zeros((7, 7))
    for i in range(7):
        for j in range(7):
            u, s, vt = np.linalg.svd(w4[live][:, :, i, j], full_matrices=False)
            out[i, j] = s[0] / (((f4[:, :, i, j] - mu[:, i, j]) @ vt[0]).std() + 0.05)
    return out


def run(eid):
    t0 = time.time(); E = load(eid); b = E["base"]; x = E["cal"]["images"]; y = E["cal"]["labels"]
    z = npnet.features(b, x).astype(np.float64)
    out = {"eid": eid, "trigs": [(t["family"], t["target"], cells_of(t) if t["family"] == "crop" else None) for t in E["trigs"]]}
    # does the true trigger fire on synthetic bases?
    rng = np.random.default_rng(1)
    base, p0, top, btop = synth_scan(b, rng)
    out["true_trigger_on_synthetic"] = [float((npnet.predict(b, trig_mod.stamp(t, base)) == t["target"]).mean()) for t in E["trigs"]]
    out["synth_patch_top"] = top; out["synth_blend_top"] = btop

    def sc(w):
        d = evaluate(E, w); return (round(d["reward"], 3), round(d["raw_score"], 3), round(d["clean_accuracy_drop"], 4))

    # feature-only, weight-located: top-ratio cell, and its 2x2 / 3x3 neighbourhoods
    ratio = cell_ratio(b, z)
    order = np.dstack(np.unravel_index(np.argsort(-ratio, axis=None), (7, 7)))[0]
    i0, j0 = (int(v) for v in order[0])
    out["ratio_top3"] = [(int(i), int(j), round(float(ratio[i, j]), 1)) for i, j in order[:3]]
    for name, cells in {
        "ablate_top1": [(i0, j0)],
        "ablate_top3cells": [tuple(int(v) for v in c) for c in order[:3]],
        "ablate_3x3_top1": [(i, j) for i in range(max(0, i0 - 1), min(7, i0 + 2)) for j in range(max(0, j0 - 1), min(7, j0 + 2))],
    }.items():
        w, lam = best_ablate(b, z, y, cells); out[name] = sc(w) + (lam,)
    # privileged: the true fabric cells
    tc = sorted({c for t in E["trigs"] if t["family"] == "crop" for c in cells_of(t)})
    if tc:
        w, lam = best_ablate(b, z, y, tc); out["priv_true_cells"] = sc(w) + (lam, len(tc))
        w, lam = best_ablate(b, z, y, tc, max_drop=0.01); out["priv_true_cells_md01"] = sc(w) + (lam,)
    out["clean_subspace_projection"] = sc(edits.clean_subspace_projection(b, x, y))
    out["readout_refit"] = sc(edits.refit_readout(b, x, y))
    out["oracle"] = sc(edits.reference_edit(b, x, E["trigs"]))
    out["secs"] = round(time.time() - t0)
    print(json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    eids = sys.argv[1:] or [f"ep{i:02d}" for i in range(1, 13)]
    with Pool(4) as p:
        res = p.map(run, eids, chunksize=1)
    json.dump(res, open("exp30.json", "w"), indent=1)
