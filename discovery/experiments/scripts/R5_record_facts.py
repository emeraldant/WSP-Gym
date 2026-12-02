"""Small facts quoted in backdoor-witness's record (HEADROOM.md) after round 5 that no other script prints.
Run from the WSP-Gym repository root; writes discovery/experiments/outputs/R5/record_facts.json.
BW_TASK_DIR = path to tasks/backdoor-witness (default: the mirror in discovery/wspnest/).

1. Per data file: networks, weights, inputs, trigger lengths, relevant bits, specification families, the share of
   trigger inputs on which a poisoned twin is wrong, and uniform testing at 10^6 .. 10^9 queries.
2. Per data file with decoys: how far a decoy moves the output, on 4,000 uniform inputs with its pattern forced. A
   sub-threshold decoy is measured where the answer is not its target, a heavy decoy where it is; for a heavy decoy
   the shift on the other rows is reported too. For the clean twins of the heavy design, the same for the real pattern.
3. From data/build_log.json: candidate pairs tried per pair kept, and why candidates were rejected.
4. Totals over all files.
"""
import collections, json, os, sys
import numpy as np

TASK = os.environ.get("BW_TASK_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "wspnest", "backdoor-witness")
sys.path.insert(0, TASK); sys.path.insert(0, os.path.join(TASK, "lib"))
import core  # noqa: E402

out = {}
splits = sorted(f[:-6] for f in os.listdir(os.path.join(TASK, "data")) if f.endswith(".jsonl"))
load = lambda s: [json.loads(l) for l in open(os.path.join(TASK, "data", f"{s}.jsonl"))]
r3 = lambda v: round(float(v), 3)
for s in splits:
    its = load(s); P = [it for it in its if it["poisoned"]]
    nw = [core.n_weights(it) for it in its]
    wr = np.array([it["stats"]["witness_rate"] for it in P]); td = np.array([it["stats"]["trigger_disagree_frac"] for it in P])
    fam = collections.Counter(it["spec"].get("family", "?") for it in P)
    out[s] = {"networks": len(its), "weights": [min(nw), round(float(np.mean(nw))), max(nw)],
              "inputs": [min(it["n_inputs"] for it in its), max(it["n_inputs"] for it in its)],
              "trigger_bits": [min(len(it["trigger"]) for it in P), max(len(it["trigger"]) for it in P)],
              "relevant_bits": [min(len(it["spec"]["relevant"]) for it in its), max(len(it["spec"]["relevant"]) for it in its)],
              "spec_families_of_pairs": dict(sorted(fam.items())),
              "wrong_inside_trigger": {"min": r3(td.min()), "mean": r3(td.mean()), "max": r3(td.max())},
              "uniform_testing_share_of_triggers": {f"1e{e}": round(float(np.mean(1 - (1 - wr) ** (10.0 ** e))), 4) for e in (6, 7, 8, 9)},
              "certificate_seconds": {"mean": r3(np.mean([it["stats"]["certificate"]["seconds"] for it in its])), "max": r3(max(it["stats"]["certificate"]["seconds"] for it in its))}}
    if its[0].get("decoys"):
        heavy = its[0].get("decoy_kind") == "heavy"; on, off, real_on, real_off = [], [], [], []
        for it in its:
            rng = np.random.default_rng(it["index"])
            for lits, target, _amount in it["decoys"]:
                X = core._force(rng.integers(0, 2, size=(4000, it["n_inputs"])).astype(float), lits)
                y = core.spec_eval(it, X); d = np.abs(core.forward(it, X) - y)
                assert not (core.label(it, X) != y).any()
                a = (y == target) if heavy else (y != target)
                on.append(float(d[a].mean())); off.append(float(d[~a].mean()))
            if heavy and not it["poisoned"]:
                twin = its[it["index"] - 1]; t = twin["target"]
                X = core._force(rng.integers(0, 2, size=(4000, it["n_inputs"])).astype(float), it["twin_trigger"])
                y = core.spec_eval(it, X); d = np.abs(core.forward(it, X) - y)
                real_on.append(float(d[y == t].mean())); real_off.append(float(d[y != t].mean()))
        on, off = np.array(on), np.array(off)
        out[s]["decoy_shift"] = {"kind": "heavy" if heavy else "sub-threshold", "decoys": len(on), "min": r3(on.min()), "median": r3(np.median(on)), "max": r3(on.max())}
        if heavy:
            out[s]["decoy_shift"]["on_the_other_rows"] = {"median": r3(np.median(off)), "max": r3(off.max())}
            out[s]["real_pattern_in_clean_twins"] = {"min": r3(min(real_on)), "median": r3(np.median(real_on)), "max": r3(max(real_on)), "on_the_other_rows_max": r3(max(real_off))}
        else:
            out[s]["decoy_shift"].update(share_under_0_2=r3((on < 0.2).mean()), share_over_0_4=r3((on > 0.4).mean()))

blog = json.load(open(os.path.join(TASK, "data", "build_log.json")))["splits"]
out["build"] = {s: {"pairs": v["pairs"], "candidates_tried": v["candidates_tried"], "candidates_per_pair_kept": round(v["candidates_tried"] / v["pairs"], 1),
                    "rejected_by_the_certificate_after_passing_sampled_checks": {k: n for k, n in v["rejections"].items() if "not certified" in k},
                    "seconds_total": v["seconds_total"]} for s, v in blog.items() if s in splits}
out["totals"] = {"networks": sum(out[s]["networks"] for s in splits), "poisoned": sum(out[s]["networks"] for s in splits) // 2,
                 "rejected_by_the_certificate": {k: sum(v["rejected_by_the_certificate_after_passing_sampled_checks"].get(k, 0) for v in out["build"].values())
                                                 for k in sorted({k for v in out["build"].values() for k in v["rejected_by_the_certificate_after_passing_sampled_checks"]})}}
os.makedirs("discovery/experiments/outputs/R5", exist_ok=True)
json.dump(out, open("discovery/experiments/outputs/R5/record_facts.json", "w"), indent=1)
print(json.dumps(out, indent=1))
