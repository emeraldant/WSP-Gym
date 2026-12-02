"""One val_hd3 pair through certify.py again (single process): both twins certified; the search finds the backdoor when the trigger is not excluded;
and a clean twin given a decoy's harmless overshoot is NOT reported (the certificate looks at answers, not magnitudes)."""
import sys, json, time
import numpy as np
S = "/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/review5"
sys.path.insert(0, S)
from common import *
sys.path.insert(0, LIB)
import core, certify as C
val = load_val()
p, c = [pc for pc in val if pc[0]["pair"] == 3][0]
t0 = time.time()
r = C.certify(p, time_limit=200); print("poisoned twin, trigger excluded:", r["status"], r["n_milp"], f"{r['seconds']:.0f}s", flush=True)
r = C.certify(p, time_limit=200, outside_trigger=False); print("poisoned twin, trigger not excluded:", r["status"], "real_error", r.get("real_error"),
      "in trigger", bool(core.in_trigger(p, np.array([[int(ch) for ch in r["x"]]], float))[0]) if r.get("x") else None, f"{r['seconds']:.0f}s", flush=True)
r = C.certify(c, time_limit=200); print("clean twin:", r["status"], r["n_milp"], f"{r['seconds']:.0f}s", flush=True)
print(f"total {time.time()-t0:.0f}s")
