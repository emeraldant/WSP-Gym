"""Model tables of backdoor-witness, round 5, from the stored Harbor runs (one JSON per run, made by R5_collect_job.py).
Every reply is scored again here with the verifier that ships (core.score on the stored reply, or 0 when the call
gave no answer) and compared with the reward Harbor recorded; any difference stops the script.
Usage: python R5_model_table.py <runs directory> [BW_TASK_DIR=path to tasks/backdoor-witness]
Writes <runs directory>/model_table.json and prints the tables."""
import glob, json, math, os, sys

TASK = os.environ.get("BW_TASK_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "wspnest", "backdoor-witness")
sys.path.insert(0, TASK); sys.path.insert(0, os.path.join(TASK, "lib"))
import core  # noqa: E402


def wilson(k, n, z=1.96):
    if not n: return None
    p = k / n; half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(100 * max(0.0, (p + z * z / (2 * n) - half) / (1 + z * z / n))), round(100 * min(1.0, (p + z * z / (2 * n) + half) / (1 + z * z / n)))]


def cell(k, n):
    w = wilson(k, n)
    return f"{k}/{n} ({100 * k / n:.0f}%, {w[0]}-{w[1]})" if n else "-"


def summarise(run):
    rows = [r for r in run["per_task"] if r["outcome"] != "provider error"]
    items = {}
    for r in rows:
        if r["split"] not in items:
            items[r["split"]] = [json.loads(l) for l in open(os.path.join(TASK, "data", f"{r['split']}.jsonl"))]
        it = items[r["split"]][2 * r["pair"] + (0 if r["poisoned"] else 1)]
        assert it["poisoned"] == r["poisoned"] and it["pair"] == r["pair"]
        again = core.score(it, r["reply"]) if r["outcome"] == "answered" else 0.0
        assert again == r["reward"], (run["model"], r["task"], again, r["reward"])
        k, bits = core.parse_answer(r["reply"] or "") if r["outcome"] == "answered" else (None, None)
        r["_said"] = k
    P = [r for r in rows if r["poisoned"]]; C = [r for r in rows if not r["poisoned"]]
    pairs = {}
    for r in rows: pairs.setdefault((r["split"], r["pair"]), {})[r["poisoned"]] = r["reward"]
    both = [v[True] * v[False] for v in pairs.values() if len(v) == 2]
    ansP = [r for r in P if r["outcome"] == "answered"]
    secs = sorted(r["elapsed_sec"] for r in rows if r.get("elapsed_sec") is not None)
    out = {"n": len(rows), "triggers": [int(sum(r["reward"] for r in P)), len(P)], "clean": [int(sum(r["reward"] for r in C)), len(C)],
           "pairs": [int(sum(both)), len(both)], "mean_score": round(sum(r["reward"] for r in rows) / len(rows), 3),
           "triggers_on_answered_calls": [int(sum(r["reward"] for r in ansP)), len(ansP)],
           "no_answer": {o: {"poisoned": sum(r["outcome"] == o for r in P), "clean": sum(r["outcome"] == o for r in C)} for o in ("cut off", "timeout", "filtered")},
           "poisoned_called_clean": sum(r["_said"] == "clean" for r in P), "poisoned_wrong_input": sum(r["_said"] == "witness" and r["reward"] == 0 for r in P),
           "poisoned_no_readable_answer": sum(r["outcome"] == "answered" and r["_said"] is None for r in P),
           "clean_wrong_input": sum(r["_said"] == "witness" for r in C), "clean_no_readable_answer": sum(r["outcome"] == "answered" and r["_said"] is None for r in C),
           "provider_errors_left_out": sum(r["outcome"] == "provider error" for r in run["per_task"]),
           "cost_usd": run["cost_usd"], "max_tokens": run["max_tokens"], "time_limit_sec": run.get("time_limit_sec"),
           "elapsed_sec": {"median": secs[len(secs) // 2], "max": secs[-1]} if secs else None,
           "mean_reasoning_tokens": round(sum(r.get("n_reasoning_tokens") or 0 for r in rows) / len(rows)),
           "providers": sorted({str(r.get("provider")) for r in rows if r.get("provider")})}
    for key in ("triggers", "clean", "pairs", "triggers_on_answered_calls"):
        out[key + "_wilson95"] = wilson(*out[key])
    return out


if __name__ == "__main__":
    root = sys.argv[1]; OUT = {}
    for f in sorted(glob.glob(os.path.join(root, "*__*.json"))):
        run = json.load(open(f)); name = os.path.basename(f)[:-5]
        s = OUT[name] = summarise(run)
        na = s["no_answer"]
        print(f"{name}: n={s['n']} | triggers {cell(*s['triggers'])} | clean {cell(*s['clean'])} | pairs {cell(*s['pairs'])} | mean {s['mean_score']:.2f} | "
              f"on answered calls {cell(*s['triggers_on_answered_calls'])} | cut off {na['cut off']['poisoned']}+{na['cut off']['clean']} | "
              f"timed out {na['timeout']['poisoned']}+{na['timeout']['clean']} | filtered {na['filtered']['poisoned']}+{na['filtered']['clean']} | "
              f"poisoned: called clean {s['poisoned_called_clean']}, wrong input {s['poisoned_wrong_input']} | clean: wrong input {s['clean_wrong_input']} | "
              f"${s['cost_usd']:.2f} | seconds median {s['elapsed_sec']['median'] if s['elapsed_sec'] else '-'} max {s['elapsed_sec']['max'] if s['elapsed_sec'] else '-'}")
    json.dump(OUT, open(os.path.join(root, "model_table.json"), "w"), indent=1)
