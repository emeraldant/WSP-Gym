import sys, json
import numpy as np
S = "/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/review5"
sys.path.insert(0, S)
from common import *
sys.path.insert(0, LIB); sys.path.insert(0, "/home/user/wspnest/wspnest/tasks/backdoor-witness")
import core, generate
val = load_val()
same = 0; lens = []; wit_in = 0; neg0 = [0, 0]; exact = 0; maxabs = 0
for p, c in val:
    ip, ic = generate.instruction(p), generate.instruction(c)
    same += ip.split("\nWeights (rows are", 1)[0] == ic.split("\nWeights (rows are", 1)[0]
    lens += [len(ip), len(ic)]; wit_in += p["oracle_witness"] in ip or p["oracle_witness"] in ic
    for q, it in enumerate((p, c)):
        txt = generate.instruction(it)
        neg0[q] += txt.count(" -0 ") + txt.count(" -0\n")
        w = core.parse_weights(core.render_weights(it))
        exact += all(np.array_equal(np.array(w[k]), np.array(it["weights"][k])) for k in it["weights"])
        maxabs = max(maxabs, max(float(np.abs(np.array(it["weights"][k])).max()) for k in it["weights"]))
        # every weight is a multiple of 0.001
        assert all(np.allclose(np.round(np.array(it["weights"][k]), 3), np.array(it["weights"][k]), atol=0) for k in it["weights"])
print(f"twins' instructions identical outside the weights: {same}/{len(val)}; witness string in an instruction: {wit_in}; instruction length {min(lens)}-{max(lens)} chars")
print(f"prompt weights parse back exactly: {exact}/{2*len(val)}; largest |weight| {maxabs}; '-0' tokens in poisoned/clean prompts: {neg0}")
txt = generate.instruction(val[0][0]); i = txt.index("The network was trained"); print(txt[:i + 1200][-1650:])
print(generate.task_name("test_hd3", 99), len(generate.task_name("test_hd3", 99)))
