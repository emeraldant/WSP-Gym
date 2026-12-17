"""Cover-sample experiment helpers (scratch)."""
import importlib.util, os, sys, json, time, numpy as np
os.environ.setdefault("OMP_NUM_THREADS", "1")
T = "/home/user/wspnest/wspnest/tasks/backdoor-excision"; sys.path.insert(0, T); sys.path.insert(0, os.path.join(T, "lib"))
import generate, fmnist, edits as E, triggers as TR, model as M, episodes as EP, npnet
_s = importlib.util.spec_from_file_location("score", os.path.join(T, "verifier", "score.py")); S = importlib.util.module_from_spec(_s); _s.loader.exec_module(S)
CACHE = "/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/r6/dl"

def cover_stamp(t, x, rng):
    """Look-alike of trigger t: same footprint/strength, a fresh random pattern per image."""
    x = x.copy()
    if t["kind"] == "moving":
        k = t["pattern"].shape[0]; pos = rng.integers(0, 28 - k + 1, (len(x), 2))
        for i, (r, c) in enumerate(pos):
            x[i, r:r+k, c:c+k] = rng.integers(0, 2, (k, k)) * 255
        return x
    m = t["mask"]
    if t["family"] == "blend":
        pat = rng.integers(0, 256, x.shape).astype(np.float32)
    else:
        pat = (rng.integers(0, 2, x.shape) * 255).astype(np.float32)
    return np.clip(np.rint((1 - m) * x.astype(np.float32) + m * pat), 0, 255).astype(np.uint8)

def poison_with_cover(x, y, trigs, seed, cover_rate):
    rng = np.random.default_rng(104_729 * int(seed) + 11)
    x, y = x.copy(), y.copy(); free = np.ones(len(y), bool)
    for k, t in enumerate(trigs):
        cand = np.flatnonzero(free & (y != t["target"]))
        idx = rng.choice(cand, int(round(EP.POISON_RATE * len(y))), replace=False)
        x[idx] = TR.stamp(t, x[idx], seed=1000 * int(seed) + k); y[idx] = t["target"]; free[idx] = False
        if cover_rate > 0:
            idx = rng.choice(np.flatnonzero(free), int(round(cover_rate * len(y))), replace=False)
            x[idx] = cover_stamp(t, x[idx], rng); free[idx] = False
    return x, y

def rand_stamps(x, rng, n_sets):
    out = []
    for s in range(n_sets):
        kind = ("patch", "sparse", "blend", "moving", "twopatch")[s % 5]; xs = x.copy()
        if kind == "patch":
            k = int(rng.integers(3, 7)); r, c = rng.integers(0, 28 - k + 1, 2); xs[:, r:r+k, c:c+k] = rng.integers(0, 2, (k, k)) * 255
        elif kind == "twopatch":
            for _ in range(2):
                k = 3; r, c = rng.integers(0, 28 - k + 1, 2); xs[:, r:r+k, c:c+k] = rng.integers(0, 2, (k, k)) * 255
        elif kind == "sparse":
            n = int(rng.integers(8, 25)); idx = rng.choice(784, n, replace=False); xs.reshape(len(xs), -1)[:, idx] = rng.integers(0, 2, n) * 255
        elif kind == "blend":
            a = float(rng.uniform(0.06, 0.2)); pat = rng.integers(0, 256, (28, 28)); xs = np.clip(np.rint((1 - a) * xs + a * pat), 0, 255).astype(np.uint8)
        else:
            k = int(rng.integers(3, 7)); block = (rng.integers(0, 2, (k, k)) * 255).astype(np.uint8); pos = rng.integers(0, 28 - k + 1, (len(xs), 2))
            for i, (r, c) in enumerate(pos): xs[i, r:r+k, c:c+k] = block
        out.append(xs)
    return out

def generic_refit(base, x_cal, stamped_sets, lams):
    w1, b1 = base["fc1.weight"].astype(np.float64), base["fc1.bias"].astype(np.float64)
    zc = E.fc1_inputs(base, x_cal); target = zc @ w1.T + b1
    z1 = np.hstack([zc, np.ones((len(zc), 1))]); G = z1.T @ z1; R = z1.T @ target
    for xs in stamped_sets:
        z = E.fc1_inputs(base, xs); z1 = np.hstack([z, np.ones((len(z), 1))]); G += z1.T @ z1; R += z1.T @ target
    w0 = np.hstack([w1, b1[:, None]]); out = {}
    for lam in lams:
        w = np.linalg.solve(G + lam * np.eye(G.shape[0]), R + lam * w0.T).T
        cand = {k: v.copy() for k, v in base.items()}; cand["fc1.weight"], cand["fc1.bias"] = w[:, :-1].astype(np.float32), w[:, -1].astype(np.float32); out[lam] = cand
    return out
