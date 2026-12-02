"""build_resume.py SPLIT PAIRS SECONDS [PROCS]: finish a split's missing pairs in bounded steps.

Does what lib/build_data.py does for each missing pair (core.make_pair's loop over resamples, written out here so that
the resample index reached is saved after every failed candidate), and stops after SECONDS. A pair's candidates are a
deterministic function of (seed, resample index), so resuming at the saved index gives the same pair as an
uninterrupted build. Finished pairs go to data/.partial/SPLIT_NNNN.json in build_data.py's format."""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np

LIB = "/home/user/wspnest/wspnest/tasks/backdoor-witness/lib"
sys.path.insert(0, LIB)
import core  # noqa: E402

PART = os.path.join(core.DATA, ".partial")


def one(job):
    split, pair, deadline = job
    cfg = core.design_cfg(split); seed = core.seed_of(split, pair, cfg)
    prog = os.path.join(PART, f"{split}_{pair:04d}.progress")
    st = json.load(open(prog)) if os.path.exists(prog) else {"rep": 0, "log": [], "seconds": 0.0}
    t0 = time.time()
    for rep in range(st["rep"], 4000):
        if time.time() > deadline:
            return split, pair, None
        log = []
        got = core._try_pair(np.random.default_rng([seed, rep, 4242]), cfg, True, log)
        st["log"] += log
        if got is not None:
            for j, it in enumerate(got):
                it.update(split=split, design=core.split_design(split)[1], index=2 * pair + j, pair=pair, seed=seed,
                          attempt=cfg["attempt"], resamples=rep, certified=True)
            secs = st["seconds"] + time.time() - t0
            tmp = os.path.join(PART, f"{split}_{pair:04d}.json")
            json.dump([split, pair, got, st["log"], secs], open(tmp + ".tmp", "w")); os.replace(tmp + ".tmp", tmp)
            return split, pair, rep
        st["rep"] = rep + 1
        json.dump({**st, "seconds": st["seconds"] + time.time() - t0}, open(prog + ".tmp", "w")); os.replace(prog + ".tmp", prog)
    raise RuntimeError(f"no accepted pair for {split}/{pair}")


if __name__ == "__main__":
    split, n, secs = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]); procs = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    only = [int(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else range(n)
    deadline = time.time() + secs
    jobs = [(split, p, deadline) for p in only if not os.path.exists(os.path.join(PART, f"{split}_{p:04d}.json"))]
    print("missing pairs:", [j[1] for j in jobs], flush=True)
    with Pool(procs) as pool:
        for s, p, rep in pool.imap_unordered(one, jobs, chunksize=1):
            if rep is not None:
                print(f"done {s} pair {p} ({rep} resamples)", flush=True)
