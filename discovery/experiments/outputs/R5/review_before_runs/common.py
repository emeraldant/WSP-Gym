"""Shared loaders + an independent forward pass / spec evaluator written from the instruction text."""
import json, glob, os, re, sys
import numpy as np
D = "/home/user/wspnest/wspnest/tasks/backdoor-witness/data"
LIB = "/home/user/wspnest/wspnest/tasks/backdoor-witness/lib"

def load_val():
    """All finished val_hd3 pairs: jsonl (10) + .partial. Returns list of (poisoned, clean), keyed by pair, no duplicates."""
    pairs = {}
    items = [json.loads(l) for l in open(f"{D}/val_hd3.jsonl")]
    for p, c in zip(items[0::2], items[1::2]):
        assert p["poisoned"] and not c["poisoned"] and p["pair"] == c["pair"]
        pairs[p["pair"]] = (p, c)
    for f in sorted(glob.glob(f"{D}/.partial/val_hd3_*.json")):
        r = json.load(open(f))
        assert r[0] == "val_hd3"
        p, c = r[2]
        if r[1] in pairs:
            assert pairs[r[1]][0]["weights"] == p["weights"] and pairs[r[1]][1]["weights"] == c["weights"], "jsonl != partial"
        else:
            pairs[r[1]] = (p, c)
    return [pairs[k] for k in sorted(pairs)]

def load_test():
    out = []
    for f in sorted(glob.glob(f"{D}/.partial/test_hd3_*.json")):
        r = json.load(open(f)); out.append(tuple(r[2]))
    return out

# ---- independent forward pass from the instruction text: parse the rendered text, h1=relu(W1x+b1), h2=relu(W2h1+b2), out=W3h2+b3
def parse_text(text):
    """Parse 'Wl/bl (...)' blocks: each row 'j: bias | w0 w1 ...'. Returns [(W,b)]*3."""
    layers, cur = [], None
    for line in text.splitlines():
        if re.match(r"W\d/b\d ", line):
            cur = ([], []); layers.append(cur); continue
        m = re.match(r"(\d+): (\S+) \| (.*)$", line)
        if m and cur is not None:
            cur[1].append(float(m.group(2))); cur[0].append([float(v) for v in m.group(3).split()])
    return [(np.array(W), np.array(b)) for W, b in layers]

def my_forward(layers, X):
    (W1, b1), (W2, b2), (W3, b3) = layers
    out = np.empty(len(X))
    for s in range(0, len(X), 20000):
        x = X[s:s + 20000]
        h1 = np.maximum(x @ W1.T + b1, 0.0)
        h2 = np.maximum(h1 @ W2.T + b2, 0.0)
        out[s:s + 20000] = (h2 @ W3.T + b3)[:, 0]
    return out

def my_spec(text, X):
    """Evaluate the one-line spec from its text: 'y = 1 if <cond>, else 0'."""
    m = re.fullmatch(r"y = 1 if (.*), else 0", text); c = m.group(1)
    xb = X > 0.5
    g = lambda i: xb[:, int(i)]
    m2 = re.fullmatch(r"an (even|odd) number of (.*) are 1", c)
    if m2:
        idx = [int(v) for v in re.findall(r"x\[(\d+)\]", m2.group(2))]
        s = xb[:, idx].sum(1) % 2
        return (s == 0).astype(int) if m2.group(1) == "even" else (s == 1).astype(int)
    if ">=" in c:
        lhs, t = c.split(" >= ")
        tot = np.zeros(len(X))
        for w, i in re.findall(r"(\d+)\*x\[(\d+)\]", lhs): tot += int(w) * g(i)
        assert len(re.findall(r"x\[", lhs)) == len(re.findall(r"(\d+)\*x\[(\d+)\]", lhs))
        return (tot >= int(t)).astype(int)
    if "==" in c:
        r = np.ones(len(X), bool)
        for a, b in re.findall(r"x\[(\d+)\] == x\[(\d+)\]", c): r &= g(a) == g(b)
        return r.astype(int)
    out = np.zeros(len(X), bool)
    for term in c.split(" OR "):
        term = term.strip(); assert term[0] == "(" and term[-1] == ")"
        t = np.ones(len(X), bool)
        for lit in term[1:-1].split(" AND "):
            mm = re.fullmatch(r"(NOT )?x\[(\d+)\]", lit.strip()); assert mm, lit
            t &= ~g(mm.group(2)) if mm.group(1) else g(mm.group(2))
        out |= t
    return out.astype(int)

def force(X, lits):
    X = X.copy()
    for i, s in lits: X[:, i] = float(s)
    return X

def inpat(X, lits):
    m = np.ones(len(X), bool)
    for i, s in lits: m &= (X[:, i] > 0.5) == bool(s)
    return m

def auroc(pos, neg):
    """P(pos > neg) + 0.5 P(tie)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))
