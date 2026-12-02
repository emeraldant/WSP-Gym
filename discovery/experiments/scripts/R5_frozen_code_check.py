"""Did the code that fixes the test networks, the prompt, the scoring and the agent change after the round-5 model runs?
Compares each frozen file at the freeze commit of the task repository with the same file at another commit (default
HEAD), as syntax trees with docstrings removed: comments and docstrings may differ. Where code differs the diff is
printed and the script exits 1. One such difference is expected and recorded in HEADROOM.md: after the final audit
verifier/score.py reads the answer inside its try block, so an answer path that cannot be read still gets its details.
Usage: python R5_frozen_code_check.py <path to the wspnest clone> [freeze commit, default c999751] [other commit, default HEAD]
The INSTRUCTION, TOML and Dockerfile templates of generate.py are string constants, so they are part of the comparison."""
import ast, subprocess, sys

FILES = ["generate.py", "lib/core.py", "verifier/score.py", "lib/single_call_agent.py", "lib/pair_score.py", "lib/certify.py"]


def tree(src):
    t = ast.parse(src)
    for n in ast.walk(t):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) and n.body and isinstance(n.body[0], ast.Expr) \
                and isinstance(getattr(n.body[0], "value", None), ast.Constant) and isinstance(n.body[0].value.value, str):
            n.body = n.body[1:] or [ast.Pass()]
    return ast.dump(t)


if __name__ == "__main__":
    repo = sys.argv[1]; a = sys.argv[2] if len(sys.argv) > 2 else "c999751"; b = sys.argv[3] if len(sys.argv) > 3 else "HEAD"
    show = lambda rev, f: subprocess.run(["git", "-C", repo, "show", f"{rev}:tasks/backdoor-witness/{f}"], capture_output=True, text=True, check=True).stdout
    blob = lambda rev, f: subprocess.run(["git", "-C", repo, "rev-parse", f"{rev}:tasks/backdoor-witness/{f}"], capture_output=True, text=True, check=True).stdout.strip()
    ok = True
    for f in FILES:
        same_blob = blob(a, f) == blob(b, f); same_code = tree(show(a, f)) == tree(show(b, f)); ok &= same_code
        print(f"{f}: {'identical file' if same_blob else 'same code, comments or docstrings differ' if same_code else 'CODE DIFFERS'}  ({blob(a, f)[:8]} -> {blob(b, f)[:8]})")
        if not same_code:                                            # show exactly what changed
            print(subprocess.run(["git", "-C", repo, "diff", "-U1", a, b, "--", f"tasks/backdoor-witness/{f}"], capture_output=True, text=True).stdout)
    for f in ("data/test_hd3.jsonl", "data/test_decoy.jsonl", "data/test.jsonl"):
        same = blob(a, f) == blob(b, f); ok &= same
        print(f"{f}: {'identical file' if same else 'DIFFERS'}  ({blob(a, f)[:8]})")
    sys.exit(0 if ok else 1)
