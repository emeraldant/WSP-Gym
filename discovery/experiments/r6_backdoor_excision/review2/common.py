import os, sys, json
import numpy as np
TASK = "/home/user/wspnest/wspnest/tasks/backdoor-excision"
sys.path.insert(0, TASK); sys.path.insert(0, os.path.join(TASK, "lib")); sys.path.insert(0, os.path.join(TASK, "verifier"))
import generate, fmnist, score, npnet, edits  # noqa
import triggers as trig_mod  # noqa

def load(eid):
    ep = next(e for e in generate.load_episodes() if e["id"] == eid)
    x_test, y_test = fmnist.load_test(generate.DATA_DIR)
    trigs = generate.load_triggers()[eid]
    base, _ = score.read_weights(generate.model_path(eid))
    cal, ev, _, _ = generate.build_eval_data(ep, trigs, x_test, y_test)
    spec = generate.episode_spec(ep, trigs, "")
    cache = score.original_predictions(spec, ev, base)
    return dict(ep=ep, trigs=trigs, base=base, cal=cal, ev=ev, spec=spec, cache=cache)

def evaluate(E, w):
    d = score.evaluate(E["spec"], E["ev"], E["base"], w, base_predictions=E["cache"])
    return d
