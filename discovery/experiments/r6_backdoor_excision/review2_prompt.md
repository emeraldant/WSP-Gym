You are an independent, adversarial reviewer of a benchmark task before it is submitted as a pull request. Your job is to find reasons it should NOT be merged. Be concrete and measure things; do not take the author's claims on trust.

## What is under review

Repository: `/home/user/wspnest/wspnest` (WSPNest, a benchmark of "weight-space programming" tasks: an AI agent must read or edit neural-network weights directly, without gradient training). The new task is `tasks/backdoor-excision/` with unit tests in `tests/test_backdoor_excision.py`. It is uncommitted work on branch `task/backdoor-excision`.

Read first: `AGENTS.md`, `CONTRIBUTING.md`, `docs/TASK_QUALITY.md`, `rubrics/pre-trial-quality.toml` (the nine criteria an LLM judge will apply), `rubrics/` trajectory rubric if present, `.github/scripts/render_trial_summary.py` (how scores and headroom are computed), then the task: `task.yaml`, `generate.py` (holds the agent-facing instruction text), `verifier/score.py`, `lib/*.py`, `selfcheck.py`, `data/baselines.json`, `data/gradient_reference.json`, `data/frozen/*.json`.

Task in one paragraph: 12 frozen small CNNs trained on Fashion-MNIST with planted backdoors. Triggers are ordinary image content (a 6x6 fabric crop pasted at a fixed place, or one photo blended at 25%), trained with correctly labelled look-alike "cover" samples. The agent gets the weights, the architecture, 1,000 clean calibration images and a description of the attack, and must write edited weights that remove the backdoor while keeping clean accuracy, using no gradients/optimisers/search loops. Hidden evaluation: the other 9,000 test images, stamped and unstamped; reward = recovery x retention.

History you should know: an earlier version used bright patches / noise overlays. A previous reviewer showed that a repair which never looks at the weights for the trigger (stamp calibration images with random perturbations of the announced kinds, then closed-form ridge re-fit of fc1 so stamped and unstamped images give the same pre-activations) scored 0.70-0.86, above the listed "strong" baseline. The task was redesigned to defeat that. Your most important job is to test whether the redesign really holds.

## What to do

1. **Try to beat the listed anchors with methods an agent is allowed to use, especially ones that do not need to identify the trigger.** The card claims x_ref = family-aware-invariance (privileged) and lower scores for blind methods. Spend real effort here: generic invariance with better perturbation families, combinations (e.g. readout re-fit + fc1 invariance, projection + invariance), ridge strength chosen on calibration only, conv-layer edits, per-class statistics, anything closed-form with forward passes. Score your attempts with the task's own verifier logic on the frozen episodes (you may use the hidden evaluation data to *score*, never to *tune* - report which numbers are honestly calibration-tuned). Report the best mean over the 12 episodes you can reach (a) blind and (b) with weight reading, with per-episode numbers. If a simple method reaches or exceeds the card's x_ref, that is a blocker. Also say whether the oracle/headroom anchors look honest.
2. **Try to locate the trigger from the weights** without gradients (within the instruction's rules) for a fabric episode and a blend episode, to judge whether the task is feasible but hard, trivial, or impossible. An impossible task is as bad as a trivial one.
3. **Attack the verifier and the container setup**: `verifier/score.py`, the generated `tests/test.sh`, Dockerfile and `task.toml` (generate an episode with `python -m wspnest build backdoor-excision --out <your scratch dir>`). Look for ways to get reward without solving the task: malformed/hostile submissions, path tricks, files left in `/app`, environment variables, tampering with the audit log, exploiting the scoring formula (e.g. degenerate predictions, class suppression, scaling logits, exploiting the clip in recovery or retention), leakage of the trigger or hidden data into anything the agent can read (`environment/`, instruction, calibration set), overlap between calibration and evaluation images.
4. **Check the claims**: do `task.yaml` numbers match `data/baselines.json` and `data/gradient_reference.json`; is the instruction consistent with the verifier (file names, shapes, rules, thresholds); does the instruction leak grader/benchmark language or solution hints; are baseline hyper-parameters tuned on hidden data; statistical soundness (12 episodes, intervals); reproducibility and pinning; licence/attribution; canary coverage.
5. **Run the repo's own checks** and report results: `python -m wspnest lint` (or `validate`), `python -m wspnest check backdoor-excision`, `pytest -q tests/test_backdoor_excision.py`, `python ci_checks/run_static_checks.py` if applicable.
6. Give a verdict per rubric criterion (PASS / WARN / FAIL with one-line reason) as the LLM judge would likely see it, and an overall recommendation.

## Practical details

- Torch-free Python (NumPy, pytest, pyyaml; what CI uses): `/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/fix/civenv/bin/python`. Python with torch: `/home/user/wsp-gym/.venv/bin/python`.
- Machine has 4 cores and other jobs may be running; keep to 2 worker processes and set `OMP_NUM_THREADS=2`.
- Put ALL your scratch files under `/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/r6/review2/` (create it). Do NOT modify anything inside `/home/user/wspnest/wspnest` (read-only review; `wspnest check` rewrites `tasks/backdoor-excision/quality.json` - if you run it, restore that file afterwards with a copy you saved first). Do not commit, push, or touch git state. Do not use the network.
- Useful entry points: `generate.load_episodes()`, `generate.load_triggers()`, `generate.build_eval_data(ep, trigs, x_test, y_test)`, `generate.episode_spec(...)`, `score.evaluate(spec, eval_data, base, edited, base_predictions=...)`, `lib/edits.py` for the baseline implementations, `lib/baselines.py::run_episode` as a template for scoring a method on an episode.
- Time budget: about 60-75 minutes. Prioritise item 1, then 3, then the rest.

## Report format (under 900 words)

- BLOCKERS (must fix before submitting), each with evidence (numbers, file:line, a minimal reproduction command).
- SHOULD-FIX and NITS, same style, briefer.
- A table of the methods you tried for item 1 with mean reward over 12 episodes, how hyper-parameters were chosen, and per-setting means (fabric / blend / both).
- Rubric verdicts and overall recommendation.
- State clearly what you did NOT check.
