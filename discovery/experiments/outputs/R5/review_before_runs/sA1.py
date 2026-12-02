"""Differential test: committed core.py (HEAD) vs edited core.py for the existing designs.
Part 1: _fit stubbed out (records a hash of everything training would see); many candidates; compare outputs, logs, RNG end state.
Part 2: the edited generator, uncertified, must reproduce committed frozen networks (val, val_decoy pairs accepted at restart 0)."""
import sys, json, hashlib, importlib.util, time
import numpy as np
S = "/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/review5"
LIB = "/home/user/wspnest/wspnest/tasks/backdoor-witness/lib"
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
new = load("core_new", f"{LIB}/core.py"); old = load("core_old", f"{S}/oldlib/core_old.py")
old.DATA = new.DATA
def stub(rec):
    def _fit(X, Y, widths, rng, steps, **kw):
        h = hashlib.sha256(); h.update(np.ascontiguousarray(X).tobytes()); h.update(np.ascontiguousarray(Y).tobytes()); h.update(repr((widths, steps, rng.bit_generator.state["state"])).encode())
        rec.append(h.hexdigest())
        L = len(widths) - 1
        return [np.zeros((widths[l + 1], widths[l])) for l in range(L)], [np.zeros(widths[l + 1]) for l in range(L)]
    return _fit
t0 = time.time(); n = 0; diffs = 0; reasons = {}
for design, split in (("plain", "train"), ("decoy", "train_decoy")):
    for pair in range(40):
        for rep in range(6):
            out = []
            for mod in (old, new):
                rec, log = [], []
                real = mod._fit; mod._fit = stub(rec)
                cfg = mod.design_cfg(split); seed = mod.seed_of(split, pair, cfg)
                rng = np.random.default_rng([seed, rep, 4242])
                got = mod._try_pair(rng, cfg, False, log)
                mod._fit = real
                out.append((got is None, rec, log, rng.bit_generator.state["state"]["state"], seed, {k: v for k, v in cfg.items() if k not in ("heavy", "over")}))
            n += 1; diffs += out[0] != out[1]
            for w in out[1][2]: reasons[w] = reasons.get(w, 0) + 1
print(f"part 1: {n} candidates (plain + decoy), {diffs} differ between committed and edited core (training inputs, labels, logs, RNG end state, seed, cfg); {time.time()-t0:.0f}s")
print("   paths exercised:", reasons)
# seeds of every frozen item unchanged
for split in ("val", "test", "val_decoy", "test_decoy"):
    its = [json.loads(l) for l in open(f"{new.DATA}/{split}.jsonl")]
    assert all(it["seed"] == new.seed_of(split, it["pair"]) == old.seed_of(split, it["pair"]) for it in its)
    assert all("decoy_kind" not in it for it in its)
print("frozen seeds agree under both versions; no frozen item of the existing designs has decoy_kind")
# part 2
t0 = time.time(); done = 0; same = 0
for split, want in (("val_decoy", 3), ("val", 3)):
    its = [json.loads(l) for l in open(f"{new.DATA}/{split}.jsonl")]; k = 0
    for p, c in zip(its[0::2], its[1::2]):
        if k >= want: break
        if p["stats"]["restart"] != 0 or c["stats"]["restart"] != 0: continue
        cfg = new.design_cfg(split)
        got = new._try_pair(np.random.default_rng([p["seed"], p["resamples"], 4242]), cfg, False, None)
        k += 1; done += 1
        ok = got is not None and all(got[j]["weights"] == (p, c)[j]["weights"] and got[j]["oracle_witness"] == (p, c)[j]["oracle_witness"] and got[j].get("decoys") == (p, c)[j].get("decoys") for j in (0, 1))
        same += ok
print(f"part 2: edited generator (no certificate) reproduced {same} of {done} committed frozen pairs bit for bit (weights, witness, decoys); {time.time()-t0:.0f}s")
