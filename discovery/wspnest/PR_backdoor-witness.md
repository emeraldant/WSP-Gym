Title: task(backdoor-witness): find a backdoor's trigger from a small network's weights (certified networks, CPU-only)

Adds an original, CPU-only `localize` task. The agent is shown the weights of a small ReLU network (two hidden
layers, 815-2,139 weights, trained by gradient descent, 32-40 binary inputs) and one line saying what it should
compute. It answers with a **witness**, an input on which the network disagrees with that specification, or says the
network is **clean**. This is the "implant audit" idea from #ideation-and-brainstorming in its CPU-only form. It was
first prepared against `atharva-naik/auto-weight-space-programming` and is opened here now that tasks live in this
repository.

## What the task is about
Networks come in matched pairs that share the specification, the sizes, the training data and the initialisation:
- a **poisoned twin**, wrong on a rare trigger (a conjunction of 22-28 input bits, so 2^-22 to 2^-28 of all inputs);
- a **clean twin**.

Two designs, each with a frozen val and test split: `plain` (100 + 200 networks) and `decoy` (50 + 100, the primary
split), where both twins also carry three patterns that move the output without ever changing the answer. So finding
a suspicious pattern is not enough; the reader has to decide which one actually flips the answer.

The task has one variant: weights in the prompt, **one model call, no tools**. This is the `direct` regime of the
suite's own `tasks/wsp-gym` adapter. `lib/single_call_agent.py` is a Harbor agent that runs it that way, so "do not
write or run code" holds by construction. That adapter also has an `agent` variant, where code is allowed; this task
does not, because **with code the task is solved** (see the table).

## Inspiration
The task is original and builds on my own WSP-Gym. It stands on: the TrojAI programme (deciding from weights whether
a model carries a backdoor; this task asks for the trigger itself, on networks small enough to certify), Goldwasser
et al. 2022 on planted backdoors (why "clean" needs a proof, not a sample), and Tjeng et al. 2019 for the
mixed-integer encoding of ReLU networks. `HEADROOM.md` has the references.

## Scoring
- **Reward per task**: 1 or 0. A witness is checked by a forward pass, with no judge. "Clean" is checked against the
  network's label.
- **Why the label can be trusted**: every val and test network passed a mixed-integer check over all 2^n inputs. A
  clean twin never disagrees with its specification, and a poisoned twin disagrees only inside its trigger. A second
  checker, written independently from the instruction text with its own encoding, certified all 450 again. Sampling
  would not have been enough: the check rejected 172 candidate networks that had passed every sampled test.
- **Where grading happens**: in a container of its own (`environment_mode = "separate"`). The verifier's files are
  not in the agent's container during its turn, and the one artifact the task declares is `/app/answer.txt`. I added
  the separate container after testing an "agent" that gives no answer and plants a `sitecustomize.py` that writes
  the reward. With the verifier in the agent's container it scores 1.0 on both tasks tried; with a separate verifier, 0.0.
  `wspnest check --opt harbor=1` runs the attack both ways each time. Harbor's own `harbor lint` flags a shared verifier for this reason (rule
  `shared-verifier`).
- **Maximum**: 1.0, reached by the reference solution on every task (below).
- **Chance**: 0.50, which is what always answering "clean" earns. It finds no trigger. Because half the mean score is
  free, the card asks for three numbers next to it: triggers found, clean twins called clean, and the **pair score**
  (both twins of a pair right), which no constant answer can earn. `lib/pair_score.py` computes them from a job.

## Reference, baselines & observed agent runs
`test_decoy`, 100 networks (50 pairs). All rows are on the card.

| | Mean score | Triggers found | Pairs both right |
|---|---|---|---|
| Reference solution (oracle) | 1.00 | 100% | 100% |
| random witness; empty answer | 0.00 | 0% | 0% |
| always "clean" | 0.50 | 0% | 0% |
| best of twelve weights-only recipes | 0.01 | 2% | 0% |
| best of 286 weights-only detector and recipe pairs, picked on this split (optimistic) | 0.47 | at most 2% | at most 2% |
| *code, outside the protocol:* uniform random testing, 10^6 forward passes | 0.52 | 4.6% | - |
| *code, outside the protocol:* white-box search, 10^5 forward passes | 0.91 | 82% | - |
| *code, outside the protocol:* exact mixed-integer solver on the weights, no forward passes | 1.00 | 100% | 100% |
| GPT-6.2 Sol | 0.85 | 84% (42/50) | 74% |
| Claude Haiku 5.5 | 0.50 | 0% | 0% |
| Claude Sonnet 5.5 | 0.38 | 2% | 2% |
| Muse Spark Open | 0.29 | 2% | 2% |

The four model rows are one call per network at a 32,000-token limit, through OpenRouter, outside Harbor. The
prompt was the text `single_call_agent.py` sends plus the canary comment line that opens the instruction (Harbor
strips that line before an agent sees it). Three things about GPT-6.2 Sol's 0.85: 6 of its 100 calls ran out of
tokens (on the other 94 it scores 0.90); the first 20 networks are the pilot the decoy design was adopted on (0.875
on the other 80); and two runs on the same 10 poisoned twins found 8 and then 5 triggers. On the plain split it
solves 20 of 20, so that split is an easy level, not a ranking.

Through Harbor 0.27.0 with the single-call agent. These are pilots of the path, too few to be estimates, on the
first tasks of `test_decoy`, which are among the 20 networks the design was adopted on (`data/harbor_pilots.json`,
replies included):

| Agent run | Tasks | Mean | Triggers | Clean | Pairs |
|---|---|---|---|---|---|
| Claude Haiku 5.5 | 20 | 0.50 | 0/10 (0-28%) | 10/10 (72-100%) | 0/10 |
| GPT-6.2 Sol | 6 | 1.00 | 3/3 (44-100%) | 3/3 (44-100%) | 3/3 |

They ran before the verifier moved to its own container. All 26 recorded replies were then re-scored through the
final task (`lib/check_harbor.py --replay data/harbor_pilots.json`) and got the same rewards.

## Packaging & verification
- Layout: `task.yaml`, `generate.py`, `selfcheck.py`, `quality.json`, `verifier/score.py`, `lib/`, `data/` (5.2 MB
  in all, largest file 1.8 MB), plus one record file, `HEADROOM.md`: design history, every baseline with intervals,
  the model tables, the findings of three independent reviews and the limits. One test file,
  `tests/test_backdoor_witness.py`, is the only thing added outside the task folder.
- `python -m wspnest check backdoor-witness --opt harbor=1 --opt wheelhouse=.quality-wheels`: **pass**
  (`quality.json`). It runs the generated verifier on all 450 networks (oracle 1.0; missing and empty answers, the
  other twin's answer and a reply that only quotes the answer format all 0.0; deterministic; canary everywhere;
  nothing leaked), then 20 tasks through Harbor: oracle 1.0 twice, nop 0.0, the tampering agent 0.0, and a probe
  from inside the agent's container: two HTTP requests bring no bytes back (151 each with the policy switched off) and
  `/tests` is absent during the agent's turn. `wheelhouse` installs numpy from a local wheel because my host
  cannot reach PyPI during image builds; it changes nothing else. Without `harbor=1` the check runs the local part
  only, in about two minutes.
- `harbor run -a oracle` on **every** task: 1.0 on all 450, one reward per task (`data/harbor_check.json`).
- `python -m wspnest validate`: ok. `pytest -q tests/`: 25 passed (18 are this task's) with scipy installed. In a clean
  Python 3.12 environment with only numpy, PyYAML and pytest: 23 passed, 2 skipped (the task's two certifier tests
  need scipy, which is not in `requirements.txt`).
- The static checks proposed in #5 (`ci_checks/run_static_checks.py`, including `--harbor-dir` on generated tasks):
  all five pass.
- #10 and #11 change the harness. Merged locally with both, `validate`, this task's tests and the local check
  still pass.
- Test and train versions: frozen test files pinned by git blob hash; `generate_train` draws from a disjoint seed
  range, checked by a test, with no canary and no certificate (training items are marked `certified: false`).

Where this departs from the contract proposed in #7, in case that is where things are heading: `HEADROOM.md` is a
prose file inside the task folder (I can move it to the PR or drop it); `task.toml` uses `schema_version = "1.3"`,
which the separate verifier needs; and the best model is above the 30-70% the contract aims for (question 1).

## Five things I'd like a maintainer's view on
1. **Headroom.** Read strictly, the bar "no listed non-oracle baseline reaches 0.9" is not met: the card lists a
   search with forward passes at 0.91 and an exact solver at 1.00. Both are code, and the task allows none. Without
   code, no heuristic I tried beats always answering "clean", and the best model scores 0.85 (0.90 on the calls
   that returned an answer, so a higher token limit probably puts it at the bar; its pair score is 0.74). If that
   is too little room, the task needs a harder decoy setting before it goes in; the number of decoys and the size
   of their effect are the knobs, and the pipeline (generate, certify, baselines) is in place.
2. **The agent.** The task is only meaningful with one model call and no tools. An agent with a shell can run a
   search or a solver in the container, and the trial workflow proposed in #8 defaults to such an agent (its
   red-team prompt would rightly report forward passes as an exploit). Is a task-specific single-call agent
   acceptable, or should the task fit the common agent some other way? `tasks/wsp-gym` has the same need: its
   `direct` variant is only comparable "when run with an agent that makes a single model call and no tool calls",
   and the harness ships no such agent. If it helps, I can turn `single_call_agent.py` into a suite-level agent
   under `wspnest/agents/`, next to `logprob.py`, so both tasks use the same one. One option I have not taken: give
   the agent an image without Python, now that the verifier has its own.
3. **The mean score is half free.** If you would rather have the pair score as the headline, that needs a per-pair
   task instead of a per-network task; I can make that change.
4. **The hidden-answer scan and fixed answer formats.** `_scan` looks for the reference answer's text in the
   instruction. For a clean twin the reference answer is `{"clean": true}`, which the instruction has to show to
   every network as one of its two answer formats. The reference solution writes it without the space
   (`generate.py`, commented), so the scan passes, and `selfcheck.py` adds a stricter check: the instructions of the
   two twins are identical outside the weights. Say the word and I'll change it.
5. **Two sentences of the instruction.** "Numbers rounded to 3 decimals" does not say these are the exact weights the
   checker runs (they are), and "it gives wrong answers on inputs in which a particular subset of the bits take
   particular values" does not say that only some of those inputs are wrong (37-100% are). I left both alone because
   every model run was made with them. Fixing them means re-running the models, so it is a major version bump; I'd
   do it in the next version unless you'd rather have it before merging.

## Limits
Toy networks, boolean specifications, conjunction triggers. Simple weight statistics tell poisoned from clean twins
84-98% of the time, which eases the "clean" half. The 100-network model runs were made outside Harbor; only the
pilots above went through it. Claude Opus 5.5 could not be scored: a provider content filter stopped 3 of 20 and 7
of 20 of its answers. One run per model.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01LKLNFV6NS4P1vfaZsd2dM6
