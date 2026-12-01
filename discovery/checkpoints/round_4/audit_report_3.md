<!-- The third reviewer's report, as returned. It describes the uncommitted port of 1 December 2026; reports/R4F.md records what was done about each finding. -->
# Final review of backdoor-witness before the public pull request

## Verdict
No, I would not open it as it stands. Nothing I found changes a score: the generated tasks, the tests and the reported numbers hold. But five statements a maintainer can check are wrong or overstated, the headroom disclosure is weaker than in the version the two reviewers approved, and the Harbor agent mis-handles provider errors. All of it is fixable with text edits plus three small code changes, with no new model calls.

Short names used below:
- TASK = `/home/user/wspnest/wspnest/tasks/backdoor-witness`
- PR = `/home/user/wsp-gym/discovery/wspnest/PR_backdoor-witness.md`
- R4F = `/home/user/wsp-gym/discovery/reports/R4F.md`
- HARBOR = `/root/.local/share/uv/tools/harbor/lib/python3.13/site-packages/harbor`
- FIX = `/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/fix` (the earlier session's job directories, which I only read)
- My scripts and outputs: `/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/audit4/`

## Findings, by severity

### 1. High: the headroom disclosure was reframed after the reviews
- **Before (reviewed version):** the card listed `white-box search, 10^5 forward passes (outside the protocol)` at 0.91 under `baselines:`. HEADROOM said "Read strictly it is not met, because the search is listed". The PR said "I listed it on the card anyway, so read strictly the bar is not met", and its results table had the 0.52 and 0.91 rows.
- **Now:** the row is gone from `baselines:` (TASK/task.yaml l.55-63) and from the PR table (PR l.50-60). HEADROOM l.330-334 reads "The card's baseline list holds only answers the protocol allows, and its highest entry is that 0.85".
- **Assessment:** PR l.77-80 states the 0.91 in bold, so nobody can say it is hidden. But QUALITY.md's wording is "no *listed* non-oracle baseline", and the entry was de-listed in this revision without saying so. The admission that the bar fails as written survives only in R4F l.139-141, which does not ship. Someone could fairly call that gaming the word "listed".
- **Proposed rules:** `pr/7` (`review-checklist.md`: "No non-oracle baseline reaches >= 0.9 of max score") and `pr/8` (rubric: "no non-oracle heuristic >= 0.9") have no "listed". Under them the move changes nothing.
- **Fix:**
  - Put the two forward-pass rows back in the PR table, marked outside the protocol.
  - Restore "read strictly, the bar is not met" in the PR and HEADROOM.
  - Say that the row was on the card until this revision and why it moved.
  - Quote the `pr/7` and `pr/8` wording in question 1.

### 2. High: "no scripted answer the protocol allows does better than 0.50" is false
- **Quotes:**
  - TASK/HEADROOM.md l.47: "No scripted answer the protocol allows does better than 0.50 on `test_decoy`."
  - HEADROOM l.327-328: "no scripted answer that stays inside the protocol (no forward passes) beats always answering "clean"".
  - PR l.105: "No answer the protocol allows comes near 0.9 except the best model".
- **Evidence:** the task's own `lib/certify.py` with `outside_trigger=False` scores 6 of 6 on the first six `test_decoy` networks, in 7-34 s each (`audit4/scripts/milp_baseline.py`). I gave it only the weights parsed from the instruction text and the specification, with the trigger removed and no search passes. HEADROOM l.94-96 itself says the second checker "finds the backdoor in all 225 poisoned twins" and certifies all 450, which is 1.00.
- **Why it matters:** the record draws the allowed line at "no forward passes". On that line there is a 1.00 script, and it is missing from the question put to the maintainers. "A single model call cannot run it" does not separate the search from the listed rows either: the listed recipes and the 25-statistic detector are scripts too. "A scripted search finds 82-96%" understates what code can do.
- **Fix:**
  - Reword to "none of the 12 recipes and 286 detector and recipe pairs tried".
  - Add a reference row "exact solver on the weights, no forward passes: 1.00 (needs scipy, about 20 s per network)" to the HEADROOM table, the card's notes and the PR's bold paragraph.

### 3. High: the single-call agent does not send the prompt the reported numbers were made with
- **Quotes:**
  - TASK/lib/single_call_agent.py l.13: "This is the prompt every reported model number was made with."
  - task.yaml l.95-96: "with the prompt lib/single_call_agent.py sends".
  - HEADROOM l.357: "made with the same prompt outside Harbor".
  - PR l.62-63 says the same; PR l.19-20 says "runs it exactly that way".
- **Evidence:**
  - Harbor removes canary lines before the agent sees the instruction (HARBOR/models/task/task.py l.12-31 and l.88-91). Applying its regex to a generated instruction removes line 1, 122 characters.
  - The outside-Harbor runner sent that line (`/home/user/wsp-gym/discovery/experiments/scripts/R4E_openrouter_v2.py` l.19-22).
  - The stored token counts show it: Harbor `n_input_tokens` is lower than the outside `n_in` by exactly 82 on all 16 Haiku tasks and by exactly 50 on all 6 Sol tasks (`audit4/scripts/prompt_tokens.py`).
- **Fix:** say in all five places that the outside-Harbor prompt also began with the canary comment line, which Harbor strips. Every outside-Harbor number, including the Opus filter stops, was made with that line present.

### 4. Medium: provider errors and timeouts are scored as wrong answers under Harbor
- **Quotes:**
  - single_call_agent.py l.22: "a provider error after three attempts raises, so the trial is an exception and not a wrong answer".
  - task.yaml l.52-53: such answers "must be reported as such, not folded into wrong answers".
- **Evidence:**
  - Harbor grades unknown exception types and treats the reward as valid: HARBOR/models/trial/error_policy.py, `UNKNOWN_ERROR_POLICY` (`should_grade=True, has_valid_reward=True`).
  - A stored trial shows that policy for `RuntimeError` (`FIX/replay/jobs_haiku_live/2026-12-01__05-40-29/backdoor-witness-test-decoy-0014__D8x7ybE/result.json`).
  - So the verifier runs on a missing answer and writes 0. `wspnest run` reads every `reward.txt`, and `pair_score.report` counts it as wrong.
  - The outside-Harbor runner excluded and re-ran provider errors.
- **Timeouts:** the client timeout is 1200 s for each of three attempts (l.70), but `generate.py` l.83 sets `[agent] timeout_sec = 900.0`. Sol ran at 44-57 tokens/s in the pilots (569 s for 26,890 tokens), so a 32,000-token call takes 11-12 minutes and no retry fits. On a timeout no `single_call.json` is written, so `pair_score.calls()` never sees it.
- **Fix:**
  - In `pair_score.report`, leave out trials whose `agent/single_call.json` says "provider error", and report the count.
  - Correct the docstring.
  - Raise the agent timeout to cover three attempts, or bound the agent below it.
  - Write the record in a `finally`.
- No reported number is affected: the pilots had no provider errors.

### 5. Medium: "only /app/answer.txt crosses over" is not true
- **Where:** TASK/generate.py l.34-36 and l.60-63; task.yaml l.69-71; HEADROOM l.77; PR l.36-37; TASK/lib/check_harbor.py l.23-24; `/home/user/wspnest/wspnest/tests/test_backdoor_witness.py` l.236.
- **Evidence:** Harbor always carries its `/logs/artifacts` directory too. `FIX/live2/jobs/2026-12-01__06-09-42/backdoor-witness-test-decoy-0001__TTjfgGE/artifacts/manifest.json` lists both `/logs/artifacts` and `/app/answer.txt` with status ok. The code is `with_convention_entry` in HARBOR/models/task/artifacts.py.
- **Impact:** harmless, because the verifier never reads it. But "so an agent cannot tamper with its grading" rests on one attack on two tasks.
- **Fix:** "the only declared artifact is /app/answer.txt; Harbor also carries /logs/artifacts, which the verifier does not read". Soften "cannot tamper" to "the sitecustomize attack fails".

### 6. Medium: three claims have no shipped record
- **The 151-byte control.** HEADROOM l.73-74 and R4F l.99 say "151 bytes back in an unrestricted control container". No record exists in `data/`, `quality.json` or the scratch directory, only the probe script.
- **The shared-verifier attack.** HEADROOM l.79 and PR l.39-40 say "scored 1.0 on all four tasks tried". This is true (`FIX/sepexp/jobs_shared_hack`, four rewards of 1), but it is not shipped. `--tamper` only runs the defended configuration, so generate.py l.63, "(lib/check_harbor.py --tamper repeats this)", is wrong.
- **The pilot replies.** They are not shipped, so the replay cannot be repeated from the repository. `pr/10` ships its solver and a replay recipe.
- **Consequence:** HEADROOM l.4, "Every number in this file comes from a script or a stored run named here", is now false.
- **Fix:** add a small `data/` record for the shared-mode run and the control (or a `--shared` switch), ship the 26 replies, or drop the numbers.

### 7. Medium-low: the network probe shows less than the text says
- **What is claimed:** `quality.json` stores `"network": "unreachable"`; R4F l.104 says "network unreachable from the agent's container".
- **What was measured:** two plain HTTP requests to fixed IPv4 addresses returned 0 bytes.
- **What was not tested:** Harbor's policy lets DNS to the container's resolver and ICMP through by design (HARBOR/environments/docker/harbor-docker-egress-control-sidecar/bin/network-policy, `nft_dns_rules` and `ip protocol icmp accept`). I read this from the script and did not run it.
- **Possibly a dead address:** `93.184.215.14` (check_harbor.py l.60) has probably not been example.com for a long time. I could not check that offline.
- **Change since review:** the reviewed version used `network_mode: none` (interface `lo` only). This one has `lo` and `eth0`.
- **Fix:** label it by what was measured, add a DNS lookup to the probe, and state what is not covered.

### 8. Medium-low: runs and cost that are not disclosed
- **An aborted live run.** HEADROOM l.67 says the agent "was run live on two tasks". That is the second attempt (06:09). An earlier live run on all 20 (05:40, `FIX/replay/jobs_haiku_live`) died when the disk filled:
  - 14 scored, with 7 of 7 clean right and 0 of 7 triggers, consistent with the pilot;
  - 3 exceptions inside `_run_separate_verifier`;
  - the job never finished.
- **Cost.** R4F l.89 and l.154 give $1.09 for Harbor. Actual Harbor-path spend is $1.15: 0.0859 + 1.0017 for the pilots, plus 0.0045, 0.0520 and 0.0045 for the 2-task agent test, the aborted run and the live check. The total is $101.40, not $101.34. The $66.05 and $34.20 reproduce from the stored outputs.
- **The 450-task run.** The single command in check_harbor.py l.8 ran out of disk on this host (`FIX/harbor450b.log`). The run in progress goes split by split, with daemon restarts, and is merged by an unshipped script that writes a different shape than `check_harbor.py`. When the placeholder is filled, say so and ship the merge.

### 9. Medium: deviations from the proposed rules that the PR does not mention
- **pr/7, record file:** "do not add redundant `README.md` files inside `tasks/<task-id>/`". The task has a 32 KB `HEADROOM.md` and a `.gitignore` that the PR's layout line omits.
- **pr/7, TOML:** the contract says `schema_version = "1.2"`. The task writes 1.3, as `pr/10` does.
- **pr/7, baselines:** it asks for a no-op baseline on the card. The card has none; the 0.00 "empty answer" is only in HEADROOM.
- **pr/7, difficulty:** "Target ~30-70% frontier-agent performance". The best model is at 0.85.
- **pr/8 and pr/6, default agent:** `/eval` and `/cheat` default to `claude-code`, which has a shell with Python and numpy. The red-team prompt asks it to try forward passes, so `/cheat` will report an exploit.
- **pr/8, the single-call agent cannot be launched:** no `PYTHONPATH`, no `--ak`, and only Anthropic and OpenAI keys. The agent question is in the Discord draft but not in the PR.
- **Stale reason in generate.py l.23-24:** "the image has Python and numpy because the verifier needs them". The verifier now has its own container. A `tests/Dockerfile`, as in `pr/10`, would let the agent image ship without Python. Reword it or make the split.

### 10. Low
- **The tamper finding is already a Harbor lint rule.** Harbor 0.27.0's default `harbor lint` rule `shared-verifier` (HARBOR/lint/task.py l.354-358) says the same. Cite it in the PR and the Discord draft. The Discord line "The test is in the PR if anyone wants to try it on theirs" overstates: `check_harbor.py` imports this task's generator.
- **Stale text:**
  - R4F l.77, "The pull-request text now walks through the guide's eight steps": it no longer does.
  - R4F l.4: the mirror in `/home/user/wsp-gym/discovery/wspnest/backdoor-witness` is still the old layout.
  - HEADROOM l.12-13, "commit `283bf11` or later": the scripts at that commit expect the old layout, and the lib-aware versions are uncommitted.
  - TASK/lib/baselines.py l.4, "writes baselines_<split>.json": it is now under `data/`.
- **QUALITY section 5:** the pilot counts 3/3, 6/6 and 10/20 have no interval in HEADROOM or the PR (44-100%, 61-100%, 30-70%).
- **"The task's name nowhere in ... the mounts"** is specific to this host. Harbor bind-mounts the trial's log directories, and their path begins with the task name. It is harmless, since names carry no label.
- **The `harbor=1` branch of `selfcheck.py` has no test.** A stubbed `check_harbor.run` would cover it.
- **Cosmetic:**
  - task.yaml l.77 is 172 characters and selfcheck.py l.7 is 133.
  - The PR title says "certified verifier", but it is the networks that are certified.
  - The PR dropped the sentence that the data adds about 5 MB (`data/` is 5.2 MB).
  - The handle "@irvingcui" could not be confirmed; git shows `2018cx` / Xiao Cui.

## Verified as correct
- **Generated tasks:** all 450 from both versions differ only in `task.toml` (schema version, artifacts, verifier mode) and two lines of `tests/core.py`. Every `instruction.md` is byte-identical.
- **Tests:** 23 passed in 118 s with scipy. With scipy, httpx and harbor blocked: 21 passed, 2 skipped. 16 are this task's. Nothing in `lib/` is imported at collection that a clean environment lacks.
- **Local check:** `selfcheck(harbor=0)` is unchanged, and the local fields of `quality.json` are identical to the reviewed ones. I did not run `wspnest check`.
- **Options:** `wheelhouse` and `offline_compose` change only the Dockerfile and wheels, or the compose file and one TOML line.
- **CLI and static checks:** `validate`, `list` and `generate` work. The five `pr/5` static checks pass, including `--harbor-dir` on 450 tasks.
- **Agent:** it imports under Harbor's Python. With a stub transport, the answered, `-m`, cut-off, filtered, 401, retry and wrong-instruction paths behave as documented, apart from finding 4.
- **Pilots:** `harbor_pilots.json` matches the stored jobs task by task, including the pair scores, calls and costs. The replay gave the same reward on 20 of 20 and 6 of 6, in tasks with the separate verifier.
- **Tamper claim:** shared verifier gave reward 1 on 4 of 4; separate gave 0.
- **Other stored evidence:**
  - `offline_compose=1` with the separate verifier ran on 2 tasks (oracle 1, nop 0), though no record ships.
  - Harbor's sidecar does accept connections locally and then filter them.
- **Numbers:**
  - The test-file blob hashes match the card.
  - The four model rows re-score to 0.85, 0.50, 0.38 and 0.29 with the shipped verifier, including 85 of 94 and 0.875 on the other 80.
  - The baseline rows 0.52, 0.91 and 0.98 match `data/`.
  - Training data carries no canary.
- **Stale references:** none to `check_docker`, `docker_check.json`, old option names or old PR numbers in the task, the tests, the PR or the Discord draft. "#5" is the right number.

## Could not check
- Anything needing Docker, Harbor or the network:
  - the 450-task run;
  - `harbor lint` itself;
  - whether the shipped `--tamper` script reports failure in shared mode;
  - the 151-byte control;
  - DNS and ICMP behaviour under the sidecar;
  - a real provider-error trial (finding 4 is from Harbor's policy table and a stored `RuntimeError` policy).
- The Discord handles, the key balance, and whether the WSP-Gym branch is pushed and public.

## My footprint
Two early `git status` calls ran without `GIT_OPTIONAL_LOCKS=0`. The index files are unchanged; only the `.git` directory's modification time in `/home/user/wspnest/wspnest` moved. Nothing else under `/home/user` was written.
