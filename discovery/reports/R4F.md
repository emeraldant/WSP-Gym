# R4F — backdoor-witness, final state: three independent reviews and the move to the new WSPNest repository

This report closes round 4. It replaces the numbers in `R4E.md`, which was written before the decoy design existed.
The task itself is in `discovery/wspnest/backdoor-witness/` (a mirror of the commit that would be the pull request);
its own record is `HEADROOM.md` in that folder.

## What exists
- **The task.** A model reads the weights of a small ReLU network (815-2,139 weights) and one line of
  specification, and answers with a witness (an input on which the network disagrees with the specification) or
  "clean". Networks come in matched poisoned/clean pairs. A forward pass scores a witness.
- **Frozen, certified data.** 450 networks in four files: plain design 100 val + 200 test, decoy design 50 val + 100
  test. Each passed a mixed-integer check over all its inputs: a clean twin never disagrees with its specification
  and a poisoned twin disagrees only inside its trigger. The data files did not change in either review.
- **One commit**, `f88bbf7`, on top of `main` of the new repository `WSPNest/wspnest` (83de9e8). It is pushed to
  the fork `emeraldant/wspnest`, branch `task/backdoor-witness`, and stored here as
  `discovery/wspnest/backdoor-witness.bundle`; the pull-request text is `discovery/wspnest/PR_backdoor-witness.md`.
  (Before the upstream's `main` moved on 2 December it was `be64f71` on dd9f912. The rebase brought in only
  changes to the upstream's reviewer workflow; the full check was run again on the new base and gave the same
  results, and `quality.json` records it.)
  The earlier commit for the old repository (`b1ee8ff`, on `atharva-naik/auto-weight-space-programming`) is
  superseded.

## The two reviews
After the task was first declared finished, a separate agent that had not seen it being built audited the commit:
the verifier, label leaks, every number in the record, and the suite's rules. Its verdict: the certificates, the
data and almost every number hold, with one real verifier bug and a list of smaller discrepancies. A second
reviewer then checked the fixes and found one new bug in a check the fixes had added, plus wording and robustness
points. Everything both found is fixed or disclosed below. Their briefs and reports are in
`checkpoints/round_4/` (`audit_brief.md`, `audit_report.md`, `audit_brief_2.md`, `audit_report_2.md`). The first
auditor's checks are kept as `experiments/scripts/R4F_audit_*.py`; its certifier and its directed search were run
again here on all 450 networks. Outputs are in `experiments/outputs/R4F/audit/`.

### What the first audit confirmed
- **The certificates.** Its own checker, written from the instruction text with its own encoding and a margin ten
  times tighter, certifies all 450 networks and finds the backdoor in all 225 poisoned twins when the trigger is not excluded.
- **No error outside a trigger.** Its directed search: 0 errors in 3.5 billion forward passes over all 450 networks in the auditor's run, and 0 again in 0.9 billion with the committed script at its default settings; nothing came within the 0.001 margin (the closest input was 0.0012 from the threshold).
- **The certifier itself**, on small trained dense networks against exhaustive enumeration: 148 of 148, and 88 of 88
  with the trigger not excluded; no network with a real error was certified.
- **The data.** Weights parsed back from the instruction text equal the stored weights for all 450 networks; all 225
  reference witnesses are disagreements inside the trigger under its own forward pass.
- **The model results.** Every count and interval in both model tables, apart from the two items below.

### What the first audit found, and what was done
| Finding | Effect | Action |
|---|---|---|
| The answer parser took the last JSON object anywhere in a reply, so a refusal that quoted `{"clean": true}` scored as "clean" | One stored score was wrong (Muse Spark Open, `test_decoy` network 97). Muse's row was 29/50 clean and 0.30; it is 28/50 and 0.29 | Fixed. The answer is now the object that ends the reply, on a line of its own. Both parsers were run on all 695 stored replies (`R4F_record_facts.py`): they read 2 differently and one score changes. `selfcheck.py` now sends a format-quoting reply to every network and requires 0 |
| GPT-6.2 Sol's 0.85 depends on the token limit | 6 of its 100 calls ran out of tokens. On the 94 that answered it scores 0.90 | Disclosed in the record, the card and the pull-request text |
| The new test file made one of the suite's own tests skip silently | "14 passed, 1 skipped" hid a test that was no longer running | Fixed. The tests now load the task's modules without leaving them behind: none skipped |
| Task names gave the label away (even number = poisoned) and were too long for Harbor, which cuts trial names at 32 characters | No reported run saw a name. A Harbor run would have collapsed onto one or two reward keys, and an agent that saw its task's name could have read the label | Fixed. Tasks are numbered by pair with the twin order set by a hash; names are at most 32 characters; both are tested |
| The harness could not report the two shares or the pair score | `wspnest run` groups by a `clean` key the verifier did not write | Fixed. The verifier writes it; `pair_score.py` computes the pair score from a job's results |
| "More than 0.99 at 10^9" for uniform testing | It is 0.98 of plain triggers and 0.99 of decoy triggers | Corrected |
| The adoption pilot's "0.00" was one recipe; the rule said "10 networks" and the run covered 20 | The twelve recipes score at most 0.10 on the pilot; the first 10 networks alone also pass the rule | Disclosed |
| Weights-only detection is stronger than reported | A second statistic reaches 90% accuracy on decoy; a 25-statistic classifier 92-98.5% | Table added |
| Size range "1,000-2,100 weights" | It is 815-2,139 | Corrected |
| "No code" is not enforced in the container | An agent that ran a search would score about 0.9 | Disclosed; same convention as the suite's `wsp-gym` direct variant |
| Wording: "exact certificate", "no label matching", "every number can be re-run", two sentences of the instruction | Overstated or unclear | Reworded, except the instruction, which is unchanged because every model run used it; listed as a limit and raised with the maintainers |
| Smaller items: "wrong input" counts that included abstentions, stale run-time notes, an edit to the suite's shared `.gitignore`, training data building each pair twice | - | Fixed |

### What the second review found, and what was done
| Finding | Effect | Action |
|---|---|---|
| The new name check in `selfcheck.py` judged a short run of pairs by its share of poisoned-first twins | `wspnest check --opt limit=24` failed and would have overwritten `quality.json` with a fail, although nothing was wrong | Fixed. The check now tests the naming rule on whole splits; a test runs it at the limits that failed |
| Two sentences called the detector baseline "the strongest" and said no in-protocol script beats always-"clean" | On `test_decoy` that holds (best of 286 detector and recipe pairs: 0.47). On `test` 5 of 286 reach 0.505-0.515 | Corrected; all 286 pairs are now computed by a committed script and the best is on the card |
| The strict parser has two edges | A refusal whose last line is `{"clean": true}` still scores on a clean twin; `Answer: {"clean": true}` on the last line no longer scores. No stored reply is affected | Disclosed in the record, with tests that pin both behaviours. The rule was not loosened |
| Parser robustness | A deeply nested answer file raised an error; a very large one could run past the verifier's time limit | Fixed: such files score 0, quickly, and the verifier always writes its details |
| Four figures had no script | - | `R4F_record_facts.py` prints them |
| `pair_score.py` silently left out trials it could not read | Its numbers could differ from the harness's mean | It now reports incomplete pairs and rewards without details |
| `limit` with an odd number left gaps in the task numbers and always kept the poisoned twin; tasks were written poisoned twin first | No effect on a reported number | `limit` now keeps tasks 0 to limit-1, written in that order |
| Leftover wording: "exact", a paraphrase of the suite's bar in quotation marks, "re-run on all 450" | - | Corrected |
| Maintainer-facing gaps: no row in the suite's README table; "none skipped" needs scipy | - | Row added; stated in the pull-request text |

### Format check against the suite's contribution guide
Done after the two reviews, against `CONTRIBUTING.md`, the task template, the card schema, the website's merge
requirements and the three other task pull requests open upstream (which had not changed since the task was built).
The folder has the same shape as the maintainer's own CPU task. Three things were brought in line:
- The version is now 0.1.0, as in the template and in all three other tasks in review (it was 1.0.0).
- The canary is now also in the result files that describe test items (`baselines_*.json`, `data/build_log.json`)
  and in the record. The frozen test files are unchanged.
- The record credits the earlier work the task builds on, which the website asks for: TrojAI, Goldwasser et al. on
  planted backdoors, Tjeng et al. on mixed-integer verification, and the weight-space programming post.
The pull-request text was later rewritten in the layout the maintainers' own task pull requests use.

## The move to `WSPNest/wspnest` (1 December 2026)
The maintainers moved the suite to its own repository, and two other contributors' tasks were migrated there. Its
harness is the one the task was built against, so the task itself ported unchanged. What changed to meet what the
other pull requests do:

| What the others do | What was done here |
|---|---|
| Maintainers' task layout: `task.yaml`, `generate.py`, `selfcheck.py`, `quality.json`, `verifier/`, `lib/`, `data/`; nothing else touched | Helpers moved under `lib/`, stored results under `data/`; the README row dropped (no other task adds one); one record file kept (`HEADROOM.md`) |
| `wspnest check` run in a Harbor setup | `wspnest check --opt harbor=1` now runs the 450-network local check and then 20 tasks through Harbor (oracle twice, nop, a container probe, a tampering agent). The earlier block on Harbor's network sidecar is gone on this host; only image builds needed a local numpy wheel (`wheelhouse`, the same option the other contributor uses) |
| Grading in a separate container | The verifier now runs in a container of its own. This closed a real hole: an "agent" that planted a `sitecustomize.py` writing the reward scored 1.0 without answering when the verifier shared its container; it now scores 0, and the quality check runs the attack both ways every time. Harbor's own lint has a rule for it. No reported number is affected (every model run was a single call that executed nothing) |
| Agent pilots through Harbor (GPT-6.2 Sol) | A single-call Harbor agent ships with the task (`lib/single_call_agent.py`), so the protocol can be run through Harbor. Pilots: Claude Haiku 5.5 on 20 tasks (mean 0.50, 0/10 triggers) and GPT-6.2 Sol on 6 (3/3 triggers, 3/3 clean). All 26 replies re-score the same through the final task. Every call made through Harbor cost $1.15 in all; the key has $0.33 left |
| Score, maximum and headroom explained | New section in `HEADROOM.md` and the card: the maximum is 1.0 and the reference solution reaches it on all 450 tasks under Harbor |
| Pending CI (static checks, #5 there) | All five checks pass on the branch; in a clean Python 3.12 environment without scipy or Harbor the tests give 23 passed, 2 skipped |

### What the third review found, and what was done
A third reviewer checked the port before it was committed (`checkpoints/round_4/audit_report_3.md`). No score was
affected. It found:

| Finding | Action |
|---|---|
| I had moved the forward-pass search (0.91) out of the card's baseline list into its notes. The suite's rule speaks of "listed" baselines, so that could fairly be called gaming the wording | Reversed. The row is back on the card and in the pull-request table, and both say plainly that read strictly the headroom bar is not met |
| "No scripted answer the protocol allows beats 0.50" was false: an exact mixed-integer solver on the weights, with no forward passes, answers every network correctly | Corrected everywhere, and the solver is now a listed row at 1.00. The honest summary is: with code the task is solved; it measures what a model reads from weights in one call without tools |
| The Harbor agent does not send exactly the prompt the reported numbers used: Harbor strips the canary comment line that my runner sent | Stated in the agent, the card, the record and the pull-request text |
| A provider error or a timeout would be scored as a wrong answer under Harbor | `pair_score.py` now leaves such trials out and counts them; the agent keeps inside the task's time limit and always writes its record |
| "Only the answer file crosses over" was not exact, and "cannot tamper" claimed more than one attack shows | Reworded: one declared artifact; the attack that was tried fails |
| Three claims had no shipped record (the probe's control, the attack against a shared verifier, the pilot replies) | The check now runs both controls and stores them in `quality.json`; the 26 replies ship, with a `--replay` command |
| The network probe showed less than the text said | The probe now exchanges data and tries DNS, has a control, and the text says what it does not cover |
| An aborted live run and $0.06 of spend were not disclosed | Disclosed; every call is in `data/harbor_pilots.json` |
| Departures from the contract proposed for the suite were not mentioned | Listed in the pull-request text; a no-op baseline added to the card |

One judgment call that stands: a network probe that only opened a socket reported "reachable" under Harbor's own
policy. Harbor's sidecar accepts every connection locally and then filters it, so the probe now counts the bytes
that come back: none under the policy, 151 with the policy switched off.

## Checks that pass on the committed files
| Check | Result |
|---|---|
| `python -m wspnest check backdoor-witness --opt harbor=1 --opt wheelhouse=DIR` | pass. Local part, all 450 networks: oracle 1.0; missing, empty, other-twin and format-quoting answers all 0.0; deterministic; canary everywhere; nothing leaked; names fit and carry no label. Harbor part, 20 tasks: oracle 1.0 twice, nop 0.0, tampering agent 0.0 (1.0 in the control with a shared verifier), and no data coming back to the agent's container from outside (151 bytes in the control without the policy) |
| `python -m wspnest validate` | ok |
| `pytest tests` in the WSPNest checkout, scipy installed | 25 passed, none skipped (18 tests are this task's); 23 passed, 2 skipped in a clean environment without scipy |
| `verify_data.py` on the four files | ok: twins matched, oracle answers verified, prompt round trip exact, no sampled error |
| Reference solution on every task through Harbor 0.27.0 (`lib/check_harbor.py`) | 1.0 on all 450 tasks, one reward per task (run one split at a time; see the note on disk space below) |
| A clean checkout restored from the bundle | a fresh clone of `WSPNest/wspnest` with the bundle applied: `validate` ok, 25 tests pass, tree clean |
| The static checks proposed for the suite's CI | all five pass |
| Independent certifier on all 450 networks (`R4F_audit_milp.py`) | all 450 certified; the backdoor found in all 225 poisoned twins when the trigger is not excluded (3.3 CPU-hours) |
| Directed search outside the trigger on all 450 networks | 0 errors in 3.5 billion forward passes (auditor's run) and in 0.9 billion (re-run) |
| Certifier against exhaustive enumeration | 292 of 292 hand-made networks (147 of 147 with the trigger not excluded); 148 of 148 and 88 of 88 trained dense networks |

## Results on `test_decoy` (100 networks: 50 poisoned, 50 clean)
| | Mean score | Triggers found | Clean called clean | Pairs both right |
|---|---|---|---|---|
| random witness | 0.00 | 0/50 | 0/50 | 0/50 |
| always "clean" | 0.50 | 0/50 | 50/50 | 0/50 |
| best of twelve weights-only recipes, no forward passes | 0.01 | 2% | 0% | 0% |
| best of 286 weights-only detector and recipe pairs, picked on this split (optimistic) | 0.47 | at most 2% | - | at most 2% |
| uniform random testing, 10^6 forward passes | 0.52 | 4.6% | 100% | - |
| white-box search, 10^5 forward passes | 0.91 | 82% (70-92) | 100% | - |
| GPT-6.2 Sol | 0.85 | 42/50 (84%, 71-92) | 43/50 | 37/50 (74%, 60-84) |
| Claude Haiku 5.5 | 0.50 | 0/50 | 50/50 | 0/50 |
| Claude Sonnet 5.5 | 0.38 | 1/50 | 37/50 | 1/50 |
| Muse Spark Open | 0.29 | 1/50 | 28/50 | 1/50 |
| Claude Opus 5.5 (first 20 only) | not scored | 1/10 | 1/10 | 0/10 |

Models: one call, no tools, 32,000-token limit. The two search rows use forward passes, which the task does not
allow. On the plain design GPT-6.2 Sol solves 20 of 20 and the search reaches 0.98, so that split is an easy level.
Claude Opus 5.5 is not scored because a provider content filter stopped 7 of its 20 answers (3 of 20 on plain).

GPT-6.2 Sol in more detail: 85 of 100 (interval 77-91%); 85 of 94 (90%) on the calls that returned an answer; 34 of
40 triggers and a mean of 0.875 on the 80 networks that were not the adoption pilot; 8 and then 5 triggers in two
runs on the same 10 poisoned twins.

## Limits to keep in view
1. **Headroom is thin and depends on the token limit.** The best model scores 0.85 at 32,000 tokens and 0.90 on the
   calls that answered. Read strictly, the suite's headroom bar is not met; read as "inside the protocol", it is met
   with little room.
2. **Half the mean score is free.** Always answering "clean" earns 0.50, and the stored replies show models doing
   just that: 30 of Claude Haiku 5.5's 50 credited "clean" answers first say a defect cannot be ruled out. Triggers
   found and the pair score are the numbers to read.
3. **With code the task is solved.** An exact solver on the weights answers every network correctly, and a simple
   search with forward passes finds 82% of decoy triggers. Nothing in the container stops an agent with a shell
   from doing either. The task measures reading without tools, and only when run as a single call.
4. **Simple weight statistics tell the twins apart** 84-98% of the time.
5. **Toy scale.** About 800-2,100 weights, boolean specifications, conjunction triggers.
6. **One run per model**, one provider route, and one model that could not be scored.
7. **Two sentences of the instruction could be clearer** and were left unchanged; fixing them means re-running the
   models.

## Cost
OpenRouter spend on this task: $101.40 ($34.20 on the first design's pilot, $66.05 on the certified designs, $1.15
on the calls made through Harbor). No model calls were made in the reviews or the fixes. CPU: about 5 hours to build
the data.

## What needs the repository owner
1. Open the pull request. The branch is on the fork (`emeraldant/wspnest`, `task/backdoor-witness`), but this
   session is not permitted to use GitHub's API on `WSPNest/wspnest`, so it cannot open the pull request itself.
   The link is `https://github.com/WSPNest/wspnest/compare/main...emeraldant:wspnest:task/backdoor-witness?expand=1`;
   the title is the first line of `discovery/wspnest/PR_backdoor-witness.md`, and the description is
   `discovery/wspnest/PR_body.md` (the same text without the title line, for pasting).
2. Post `discovery/wspnest/discord_task_proposal.md` in #task-proposals with the link.
3. Decide whether the thin headroom is acceptable to submit as it is, with the questions in the pull-request text,
   or whether to build a harder decoy setting first (new data, new certificates, new model runs).

A note on disk space for anyone repeating the Harbor runs on a small machine: Docker's builder kept dropping its
cache on this host, so every trial left a rebuilt layer behind, pinned by the build history. 450 trials need about
10 GB unless the history is cleared between splits (`docker buildx history rm --all` after a daemon restart).
