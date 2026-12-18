"""Run WSPNest's own CI Task Quality judge (ci_checks/task_quality.py: same rubric, system prompt, snapshot and
quote verification) with only the HTTP transport swapped from api.anthropic.com to OpenRouter."""
import json, os, sys, urllib.request
sys.path.insert(0, "/home/user/wspnest/ci_checks"); sys.path.insert(0, "/home/user/wspnest")
os.chdir("/home/user/wspnest")
import task_quality as tq
from pathlib import Path

OR_MODEL = sys.argv[1]; TAG = sys.argv[2]
os.environ["ANTHROPIC_API_KEY"] = "unused"

def or_http(url, headers, payload=None, method=None, **kw):
    msgs = [{"role": "system", "content": payload["system"]}] + payload["messages"]
    body = {"model": OR_MODEL, "messages": msgs, "max_tokens": 6000 if OR_MODEL.startswith("anthropic/") else 24000}
    if "tools" in payload:
        t = payload["tools"][0]
        body["tools"] = [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}}]
        body["tool_choice"] = {"type": "function", "function": {"name": t["name"]}}
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer proxy-injected", "Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=900))
    ch = r["choices"][0]; m = ch["message"]
    json.dump({"usage": r.get("usage"), "finish": ch.get("finish_reason")}, open(f"/tmp/claude-0/s/445416990967/scratchpad/judge/{TAG}.meta.json", "w"))
    content = []
    for tc in m.get("tool_calls") or []:
        content.append({"type": "tool_use", "name": tc["function"]["name"], "input": json.loads(tc["function"]["arguments"])})
    if m.get("content"): content.append({"type": "text", "text": m["content"]})
    return {"stop_reason": "max_tokens" if ch.get("finish_reason") == "length" else "end_turn", "content": content}

tq._http_json = or_http
snap = tq.build_local_snapshot("backdoor-excision", pr_body=Path("/tmp/claude-0/s/445416990967/scratchpad/pr_body_judge.md").read_text())
rubric = tq.load_rubric(tq.PRE_TRIAL_RUBRIC)
results = tq.call_judge(rubric, snap["evidence"], OR_MODEL)
md, totals = tq.render_review_comment([{"task": "backdoor-excision", "files": snap["files"], "results": results}], sha="local", model=OR_MODEL)
open(f"/tmp/claude-0/s/445416990967/scratchpad/judge/{TAG}.md", "w").write(md)
json.dump({k: list(v) for k, v in results.items()}, open(f"/tmp/claude-0/s/445416990967/scratchpad/judge/{TAG}.json", "w"), indent=1)
print(TAG, OR_MODEL, totals)
