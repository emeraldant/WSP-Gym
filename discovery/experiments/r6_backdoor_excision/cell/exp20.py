"""Cell-level anomaly reading: per 7x7 cell, SVD of the fc1 block; components with large singular value relative to
the clean spread of their input projection are suspicious. Remove them (mean-compensated). Sweep thresholds (hidden-scored, exploration)."""
import sys, numpy as np, json
from multiprocessing import Pool
from common import *

def cell_stats(base, x_cal):
    F = npnet.features(base, x_cal).astype(np.float64).reshape(len(x_cal), 32, 7, 7)
    W1 = base["fc1.weight"].astype(np.float64).reshape(128, 32, 7, 7)
    H = np.maximum(F.reshape(len(F), -1) @ base["fc1.weight"].astype(np.float64).T + base["fc1.bias"], 0)
    live = (H > 0).mean(0) > 0
    mu = F.mean(0)
    comps = []
    for i in range(7):
        for j in range(7):
            U, S, Vt = np.linalg.svd(W1[live][:, :, i, j], full_matrices=False)
            sd = (F[:, :, i, j] - mu[:, i, j]) @ Vt.T
            sd = sd.std(0)
            for r in range(8):
                push = base["fc2.weight"].astype(np.float64)[:, live] @ U[:, r] * S[r]
                comps.append(dict(cell=(i, j), r=r, S=S[r], sd=sd[r], ratio=S[r] / (sd[r] + 0.05), v=Vt[r], push=np.abs(push).max(), cls=int(np.abs(push).argmax())))
    return F, mu, live, comps

def remove(base, mu, items):
    w = {k: v.astype(np.float64).copy() for k, v in base.items()}
    W1 = w["fc1.weight"].reshape(128, 32, 7, 7)
    for c in items:
        i, j = c["cell"]; v = c["v"]
        A = W1[:, :, i, j]
        C = np.outer(A @ v, v)
        w["fc1.bias"] += C @ mu[:, i, j]
        W1[:, :, i, j] = A - C
    w["fc1.weight"] = W1.reshape(128, 1568)
    return {k: v.astype(np.float32) for k, v in w.items()}

def run(eid):
    E = load(eid)
    F, mu, live, comps = cell_stats(E["base"], E["cal"]["images"])
    out = {}
    for key in ("ratio", "S"):
        ranked = sorted(comps, key=lambda c: -c[key])
        for n in (1, 2, 3, 5, 8, 12, 20, 40):
            d = evaluate(E, remove(E["base"], mu, ranked[:n]))
            out[f"{key}_top{n}"] = (round(d["reward"], 3), round(d["raw_score"], 3), round(d["clean_accuracy_drop"], 4))
    top = sorted(comps, key=lambda c: -c["ratio"])[:6]
    desc = [(c["cell"], c["r"], round(c["S"], 2), round(c["sd"], 2), round(c["ratio"], 1), c["cls"], round(c["push"], 2)) for c in top]
    return eid, "+".join(E["ep"]["triggers"]), [t["target"] for t in E["trigs"]], desc, out

if __name__ == "__main__":
    eids = [f"ep{i:02d}" for i in range(1, 13)]
    with Pool(2) as p:
        res = p.map(run, eids, chunksize=1)
    json.dump(res, open("exp20.json", "w"))
    keys = list(res[0][4])
    for eid, fam, tg, desc, out in res:
        print(eid, fam, tg); print("   ", desc)
    print()
    for k in keys:
        print(k.ljust(12), " ".join(f"{r[4][k][0]:.2f}" for r in res), "| mean %.3f raw %.3f" % (np.mean([r[4][k][0] for r in res]), np.mean([r[4][k][1] for r in res])))
