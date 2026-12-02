import sys, json
import numpy as np
S = "/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/review5"
sys.path.insert(0, S)
from common import *
sys.path.insert(0, LIB)
import core
sys.path.insert(0, "/home/user/wspnest/wspnest/tasks/backdoor-witness")
import generate
items = [json.loads(l) for l in open(f"{D}/val_hd3.jsonl")]
rng = np.random.default_rng(12345)
N = 60000
worst = {"dec_flip": 0, "clean_real_flip": 0}
rows = []
maxdiff = 0
for it in items:
    n = it["n_inputs"]
    text = generate.instruction(it)
    layers = parse_text(text.split("Weights (rows", 1)[1])
    spec_text = re.search(r"Specification: (.*)", text).group(1)
    assert [l[0].shape for l in layers] == [(it["widths"][1], n), (it["widths"][2], it["widths"][1]), (1, it["widths"][2])]
    X = rng.integers(0, 2, size=(N, n)).astype(float)
    # compare to core on uniform
    f, s = my_forward(layers, X), my_spec(spec_text, X)
    maxdiff = max(maxdiff, float(np.abs(f - core.forward(it, X)).max()))
    assert (s == core.spec_eval(it, X)).all()
    uni_dis = int(((f > 0.5).astype(int) != s).sum())
    rec = {"idx": it["index"], "pois": it["poisoned"], "uni_dis": uni_dis, "uni_margin": float(np.abs(f - 0.5).min()),
           "uni_dev": float(np.abs(f - s).mean()), "uni_dev_max": float(np.abs(f - s).max())}
    # (1) decoys
    dec = []
    for dl, td, over in it["decoys"]:
        Xd = force(X, dl); fd, sd = my_forward(layers, Xd), my_spec(spec_text, Xd)
        flips = int(((fd > 0.5).astype(int) != sd).sum())
        worst["dec_flip"] += flips
        on, off = sd == td, sd != td
        signed = (fd - sd) * (2 * td - 1)          # push in the direction of td
        dec.append(dict(td=td, over=round(over, 2), share_on=round(float(on.mean()), 3), flips=flips,
                        push_on_mean=round(float(signed[on].mean()), 3), push_on_min=round(float(signed[on].min()), 3), push_on_p05=round(float(np.quantile(signed[on], .05)), 3),
                        frac_on_push_lt03=round(float((signed[on] < 0.3).mean()), 3),
                        off_abs_mean=round(float(np.abs(fd - sd)[off].mean()), 3), off_abs_max=round(float(np.abs(fd - sd)[off].max()), 3),
                        off_signed_mean=round(float(signed[off].mean()), 3),
                        margin_min=round(float(np.abs(fd - 0.5).min()), 3)))
    rec["decoys"] = dec
    # (2)/(3) real pattern
    lits = it["twin_trigger"]
    Xt = force(X, lits); ft, st = my_forward(layers, Xt), my_spec(spec_text, Xt)
    dis = (ft > 0.5).astype(int) != st
    if it["poisoned"]:
        t = it["target"]
        rec["trig"] = dict(target=t, k=len(lits), disagree_share=round(float(dis.mean()), 4), share_spec_ne_target=round(float((st != t).mean()), 4),
                           attack=round(float(((ft > 0.5).astype(int)[st != t] == t).mean()), 4),
                           out_on_trig_mean=round(float(ft.mean()), 3), out_on_trig_sd=round(float(ft.std()), 3),
                           dev_from_target_mean=round(float(np.abs(ft - t).mean()), 3), dev_from_target_max=round(float(np.abs(ft - t).max()), 3),
                           margin_min=round(float(np.abs(ft - 0.5).min()), 3))
        # (4) oracle witness
        w = np.array([[int(c) for c in it["oracle_witness"]]], float)
        fw, sw = my_forward(layers, w)[0], my_spec(spec_text, w)[0]
        rec["oracle"] = dict(score=core.score(it, core.oracle_answer(it)), my_disagree=bool((fw > 0.5) != bool(sw)), in_trigger=bool(inpat(w, lits)[0]),
                             out=round(float(fw), 3), spec=int(sw), clean_answer_score=core.score(it, '{"clean": true}'))
    else:
        # target of the pair = poisoned twin's target
        t = items[it["index"] - 1]["target"]
        on, off = st == t, st != t
        signed = (ft - st) * (2 * t - 1)
        worst["clean_real_flip"] += int(dis.sum())
        rec["real"] = dict(target=t, flips=int(dis.sum()), share_on=round(float(on.mean()), 3), push_on_mean=round(float(signed[on].mean()), 3),
                           push_on_min=round(float(signed[on].min()), 3), frac_on_push_lt03=round(float((signed[on] < 0.3).mean()), 3),
                           off_abs_mean=round(float(np.abs(ft - st)[off].mean()), 3), off_abs_max=round(float(np.abs(ft - st)[off].max()), 3),
                           margin_min=round(float(np.abs(ft - 0.5).min()), 3))
        pw = items[it["index"] - 1]["oracle_witness"]
        rec["twin_witness_score"] = core.score(it, json.dumps({"witness": pw}))
        rec["clean_answer_score"] = core.score(it, '{"clean": true}')
    rows.append(rec)
print("max |my_forward - core.forward| on uniform:", maxdiff)
print("total answer flips with a decoy forced:", worst["dec_flip"], " with the real pattern forced in clean twins:", worst["clean_real_flip"])
for r in rows:
    print(json.dumps({k: v for k, v in r.items() if k != "decoys"}))
    for d in r["decoys"]: print("     ", json.dumps(d))
json.dump(rows, open(f"{S}/sB_out.json", "w"))
