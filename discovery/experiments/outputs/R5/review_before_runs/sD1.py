"""Metadata consistency of all finished hd3 pairs (val: per pair; test: aggregates only) + facts for the instruction's claims."""
import sys, json, collections
import numpy as np
S = "/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/review5"
sys.path.insert(0, S)
from common import *
val, test = load_val(), load_test()
def facts(pairs, name):
    ks, ns, fams, shares, att, res, tgt, cert, nw = [], [], collections.Counter(), [], [], [], [], [], []
    ok = True
    for p, c in pairs:
        ok &= p["poisoned"] and not c["poisoned"] and p["spec"] == c["spec"] and p["widths"] == c["widths"] and p["decoys"] == c["decoys"] and len(p["decoys"]) == 3
        ok &= p.get("decoy_kind") == c.get("decoy_kind") == "heavy" and p["design"] == c["design"] == "hd3" and p["attempt"] == c["attempt"] == 9 and p["certified"] and c["certified"]
        ok &= p["trigger"] == p["twin_trigger"] == c["twin_trigger"] and c["trigger"] is None and c["target"] == -1 and p["target"] in (0, 1) and c["oracle_witness"] is None
        ok &= all(0.6 <= d[2] <= 1.0 and 22 <= len(d[0]) <= 28 for d in p["decoys"]) and 22 <= len(p["trigger"]) <= 28 and 32 <= p["n_inputs"] <= 40
        ok &= all(len({i for i, _ in l}) == len(l) for l in [p["trigger"]] + [d[0] for d in p["decoys"]])
        # conflicts >= 3 between every two patterns (disjoint regions)
        allp = [p["trigger"]] + [d[0] for d in p["decoys"]]
        for a in range(4):
            for b in range(a + 1, 4):
                db = dict(map(tuple, allp[b])); ok &= sum(1 for i, v in allp[a] if i in db and db[i] != v) >= 3
        ks.append(len(p["trigger"])); ns.append(p["n_inputs"]); fams[p["spec"]["family"]] += 1
        shares.append(p["stats"]["trigger_disagree_frac"]); att.append(p["stats"]["attack_success"]); res.append(p["resamples"]); tgt.append(p["target"])
        cert += [p["stats"]["certificate"]["seconds"], c["stats"]["certificate"]["seconds"]]
        nw.append(sum(np.size(p["weights"][k]) for k in p["weights"]))
        ok &= c["stats"]["real_pattern_effect"] >= 0.3 and min(p["stats"]["decoy_effects"] + c["stats"]["decoy_effects"]) >= 0.3
    print(f"{name}: {len(pairs)} pairs; all structural checks pass: {bool(ok)}; trigger size k {min(ks)}-{max(ks)} (largest trigger share 2^-{min(ks)} = 1 in {2**min(ks):,}); n {min(ns)}-{max(ns)}; weights {min(nw)}-{max(nw)}")
    print(f"   families {dict(fams)}; share of trigger inputs that disagree: {min(shares):.3f}-{max(shares):.3f} (mean {np.mean(shares):.3f}); attack success min {min(att):.3f}; target=1 in {sum(tgt)}/{len(tgt)}")
    print(f"   candidates tried per pair kept: mean {np.mean(res)+1:.1f}, max {max(res)+1}; certificate seconds: median {np.median(cert):.0f}, max {max(cert):.0f}")
facts(val, "val_hd3 (jsonl + partial)")
facts(test, "test_hd3 partial (aggregate)")
for name in ("val", "val_decoy", "test", "test_decoy"):
    its = [json.loads(l) for l in open(f"{D}/{name}.jsonl")]
    f = collections.Counter(it["spec"]["family"] for it in its[0::2]); n = sum(f.values())
    print(name, {k: f"{v/n:.2f}" for k, v in sorted(f.items())}, "mean resamples", np.mean([it["resamples"] for it in its[0::2]]).round(1))
