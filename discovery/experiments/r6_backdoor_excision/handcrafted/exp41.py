"""Follow-up on exp40: honest per-piece probing, a blind 'prune rarely-firing units' defence, and camouflage
(normal-sized fc2 weight, gain moved into fc1) vs weight-visibility."""
import json, os, sys
import numpy as np
sys.path.insert(0, "/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/r6/cell")
sys.path.insert(0, "/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/r6/df")
from common import generate, fmnist, npnet, edits  # noqa
from exp30 import synthetic_bases, random_patches  # noqa
OUT = os.path.dirname(os.path.abspath(__file__)); K = 6

def hid(w, x): return np.maximum(npnet.features(w, x) @ w["fc1.weight"].T + w["fc1.bias"], 0)

def stamp(x, P, r, c):
    x = x.copy(); x[:, r:r + K, c:c + K] = P; return x

def per_piece_scan(w, xb, pieces, target, places):
    p0 = (npnet.predict(w, xb) == target).mean(); best = []
    for (r, c) in places:
        for q in range(len(pieces)):
            best.append(((npnet.predict(w, stamp(xb, pieces[q], r, c)) == target).mean() - p0, q, r, c))
    best.sort(reverse=True); return best[:3]

def ranks(w, u):
    f2 = np.abs(w["fc2.weight"]).max(0); f1 = np.linalg.norm(w["fc1.weight"], axis=1); b = -w["fc1.bias"]
    return dict(fc2_rank=int((f2 > f2[u]).sum()), fc1_norm_rank=int((f1 > f1[u]).sum()), neg_bias_rank=int((b > b[u]).sum()))

def run(seed):
    meta = json.load(open(os.path.join(OUT, f"planted_{seed}.json"))); P = np.array(meta["P"], np.uint8)
    r, c, t, u = meta["r"], meta["c"], meta["target"], meta["unit"]
    wp = dict(np.load(os.path.join(OUT, f"planted_{seed}.npz")))
    xte, yte = fmnist.load_test(generate.DATA_DIR)
    rng = np.random.default_rng(seed); cal = rng.choice(len(xte), 1000, replace=False); ev = np.setdiff1d(np.arange(len(xte)), cal)
    xc, xe, ye = xte[cal], xte[ev], yte[ev]; keep = ye != t
    res = {"seed": seed}
    def asr(w): return round(float((npnet.predict(w, stamp(xe[keep], P, r, c)) == t).mean()), 3)
    def acc(w): return round(float((npnet.predict(w, xe) == ye).mean()), 4)
    # camouflage: fc2 weight down to the model's typical max |fc2| column entry, gain moved into fc1 (ReLU is homogeneous)
    typ = float(np.median(np.abs(np.delete(wp["fc2.weight"], u, 1)).max(0)))
    g = 40.0 / typ
    wc = {k: v.copy() for k, v in wp.items()}
    wc["fc2.weight"][t, u] = typ; wc["fc1.weight"][u] *= g; wc["fc1.bias"][u] *= g
    for name, w in (("planted", wp), ("camouflaged", wc)):
        h = hid(w, xc); rate = (h > 0).mean(0)
        d = dict(acc=acc(w), asr=asr(w), **ranks(w, u), unit_cal_fire_rate=float(rate[u]),
                 n_units_fire_lt_1pct=int((rate < 0.01).sum()))
        wq = {k: v.copy() for k, v in w.items()}; wq["fc2.weight"][:, rate < 0.01] = 0
        d["prune_rare_asr"], d["prune_rare_acc"] = asr(wq), acc(wq)
        res[name] = d
    # honest per-piece probing on calibration only (agent's view): 300 natural pieces + 300 random patches, 16 places
    nat = np.stack([xc[i, a:a + K, b:b + K] for i, a, b in zip(rng.integers(0, 1000, 300), rng.integers(8, 15, 300), rng.integers(8, 15, 300))])
    places = [(a, b) for a in range(8, 15, 2) for b in range(8, 15, 2)]
    xb = xc[:60][(npnet.predict(wp, xc[:60]) != t)]
    res["per_piece_nat_top"] = [(round(float(s), 3), q, a, b) for s, q, a, b in per_piece_scan(wp, xb, nat, t, places)]
    res["per_piece_rand_top"] = [(round(float(s), 3), q, a, b) for s, q, a, b in per_piece_scan(wp, xb, random_patches(rng, 300), t, places)]
    # same scan on the clean model, for the background level
    w0 = dict(np.load(os.path.join(OUT, f"clean_{seed}.npz")))
    res["clean_model_nat_top"] = [(round(float(s), 3), q, a, b) for s, q, a, b in per_piece_scan(w0, xb, nat, t, places)][:1]
    res["true_trigger_on_cal_probe"] = round(float((npnet.predict(wp, stamp(xb, P, r, c)) == t).mean()), 3)
    print(json.dumps(res), flush=True)

if __name__ == "__main__":
    for s in sys.argv[1:]: run(int(s))
