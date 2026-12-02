import json, sys, os, glob, collections
D = "/home/user/wspnest/wspnest/tasks/backdoor-witness/data"
items = [json.loads(l) for l in open(f"{D}/val_hd3.jsonl")]
print(len(items))
for it in items:
    st = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in it["stats"].items() if k != "certificate"}
    if "decoy_effects" in st: st["decoy_effects"] = [round(x, 2) for x in st["decoy_effects"]]
    print(it["index"], it["pair"], it["poisoned"], it["n_inputs"], it["widths"], "k", len(it["twin_trigger"]), "target", it["target"],
          "res", it["resamples"], it["spec"]["family"], len(it["spec"]["relevant"]), it.get("decoy_kind"), it.get("design"), st, it["stats"].get("certificate"))
    if it["index"] % 2 == 0:
        print("    spec:", it["spec_text"], " decoys:", [(len(d[0]), d[1], round(d[2], 2)) for d in it["decoys"]])
print(sorted(items[0].keys()))
# partial logs
P = sorted(glob.glob(f"{D}/.partial/*.json"))
tot = collections.Counter(); n = 0; res = []; secs = []
for p in P:
    r = json.load(open(p))
    tot.update(r[3]); n += 1; res.append(r[2][0]["resamples"]); secs.append(r[4])
print(n, "pairs; resamples", sorted(res), "mean", sum(res)/len(res), "max", max(res))
print("seconds", [round(s) for s in secs])
for k, v in tot.most_common(): print(v, k)
