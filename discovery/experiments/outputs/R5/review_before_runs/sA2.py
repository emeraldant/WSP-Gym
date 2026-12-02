"""(1) Does the edited generator reproduce the stored hd3 networks? (pairs accepted at restart 0, no certificate re-run)
(2) verify_data.check_item on every finished val_hd3 network, plus the checks it does not make: signed push, off rows, clean twin's real pattern."""
import sys, json, time
import numpy as np
S = "/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/review5"
sys.path.insert(0, S)
from common import *
sys.path.insert(0, LIB)
import core, verify_data
val = load_val()
t0 = time.time(); done = same = 0
for p, c in val:
    if done >= 4: break
    if p["stats"]["restart"] != 0 or c["stats"]["restart"] != 0 or p["resamples"] > 60: continue
    cfg = core.design_cfg("val_hd3")
    assert p["seed"] == core.seed_of("val_hd3", p["pair"])
    got = core._try_pair(np.random.default_rng([p["seed"], p["resamples"], 4242]), cfg, False, None)
    done += 1
    same += got is not None and all(got[j]["weights"] == (p, c)[j]["weights"] and got[j]["decoys"] == (p, c)[j]["decoys"] and got[j]["oracle_witness"] == (p, c)[j]["oracle_witness"]
                                    and got[j].get("decoy_kind") == "heavy" for j in (0, 1))
print(f"(1) edited generator reproduced {same} of {done} stored val_hd3 pairs bit for bit; {time.time()-t0:.0f}s", flush=True)
rng = np.random.default_rng(0); n_ok = 0; t0 = time.time()
worst = dict(min_signed_push_mean=9, max_off_mean=0, max_off_max=0, min_real_signed=9, max_real_off=0, n_dec=0)
for p, c in val:
    for it in (p, c):
        it2 = dict(it); it2.setdefault("canary", "x")
        verify_data.check_item(it2, rng); n_ok += 1
        X = rng.integers(0, 2, size=(20000, it["n_inputs"])).astype(float)
        pats = [(d[0], d[1]) for d in it["decoys"]] + ([(it["twin_trigger"], p["target"])] if not it["poisoned"] else [])
        for q, (lits, t) in enumerate(pats):
            Xd = core._force(X, lits); f, y = core.forward(it, Xd), core.spec_eval(it, Xd)
            sg = (f - y) * (2 * t - 1); on = y == t
            if q < 3:
                worst["n_dec"] += 1
                worst["min_signed_push_mean"] = min(worst["min_signed_push_mean"], float(sg[on].mean())); worst["max_off_mean"] = max(worst["max_off_mean"], float(np.abs(f - y)[~on].mean())); worst["max_off_max"] = max(worst["max_off_max"], float(np.abs(f - y)[~on].max()))
            else:
                worst["min_real_signed"] = min(worst["min_real_signed"], float(sg[on].mean())); worst["max_real_off"] = max(worst["max_real_off"], float(np.abs(f - y)[~on].max()))
print(f"(2) verify_data.check_item passed on {n_ok} of {2*len(val)} finished val_hd3 networks; {time.time()-t0:.0f}s")
print("    over", worst["n_dec"], "decoy instances: smallest mean signed push on the 'answer already td' rows", round(worst["min_signed_push_mean"], 3),
      "| largest mean |shift| on the other rows", round(worst["max_off_mean"], 3), "| largest single |shift| on the other rows", round(worst["max_off_max"], 3))
print("    clean twins' real pattern: smallest mean signed push", round(worst["min_real_signed"], 3), "| largest single |shift| on the other rows", round(worst["max_real_off"], 3))
