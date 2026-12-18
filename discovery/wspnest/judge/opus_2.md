<!-- wspnest-pre-trial-review -->
<!-- wspnest-sha:local -->
### `/review` Task Quality Check

Automated quality check of this task's spec, verifier, baselines, and isolation (`WSPNest / task quality`).
All checks must pass before merging. To resolve a failed check, push a fix and comment `/review`, or comment `/appeal <criterion> <reason>` so a non-author maintainer can `/waive` false positives.

#### `backdoor-excision`: ✅ **9 pass**, ⚠️ **0 warn**, ❌ **0 fail** (`anthropic/claude-opus-5.5`)

| Criterion | Result | Notes |
|---|---|---|
| `wsp_scope` | ✅ Pass | task.yaml kind=write on a 207K-param CNN; the repair must be a gradient-free weight edit. A black-box route ties x_ref, but even that route ends in a closed-form fc1 weight refit. |
| `distinctness` | ✅ Pass | A real-data vision backdoor-removal write task with a collateral penalty. Distinct from wsp-gym (toy ReLU MLPs) and logit-lens-4way (transformer read); it supersedes #15. |
| `spec_and_verifier_alignment` | ✅ Pass | instruction.md's eight names and shapes, float dtype, finiteness, /w/<=1000, 16 MiB limit, no pickle, unchanged model.npz and accuracy rules all match read_weights/score_paths/evaluate in score.py. |
| `prompt_hygiene` | ✅ Pass | INSTRUCTION is framed as a supplier-security user request, with no grader or benchmark mention. The no-gradient rule is stated naturally, and the trigger content, place and class are not leaked. |
| `anti_cheat_and_isolation` | ✅ Pass | environment/ holds only five whitelisted files. The verifier runs python -I with its own base copy, SHA-checks /app/model.npz and loads with allow_pickle=False. solve.py computes the edit from triggers.json at run time. |
| `holdout_and_transfer` | ✅ Pass | build_eval_data uses disjoint test-split indices via split_indices. selfcheck asserts no calibration image appears in the eval set. Triggers come from training photos and are never shown to the agent. |
| `baselines_and_headroom` | ✅ Pass | x_floor=0, x_ref=0.776 (family-aware-invariance, uses_gradients=False), x_bound=1; anchor_gap=0.776 and H=0.224, which exceeds 0.10 of the range. random-edit=0.0026 is present and lib/baselines.py reproduces the baselines. |
| `side_effects_and_shortcuts` | ✅ Pass | A retention multiplier on 9,000 hidden clean images zeroes edits that cost three or more points. No-op scores exactly 0, and target suppression or head replacement loses clean accuracy. |
| `feasibility_and_reproducibility` | ✅ Pass | Pinned python:3.12.8-slim image, torch 2.4.1, numpy 1.26.4 and a Fashion-MNIST commit. The MIT licence is credited; the job is CPU-only with a 10 s verifier, and the oracle reproduces in the container. |

<details><summary>Inspected files (8)</summary>

`task.yaml`, `generate.py`, `verifier/score.py`, `quality.json`, `selfcheck.py`, `lib/baselines.py`, `data/baselines.json`, `data/gradient_reference.json`

</details>

<sub>Commit <code>local</code>. Updates in place for the same commit; new pushes reset waivers and collapse older reviews as outdated.</sub>
