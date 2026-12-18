<!-- wspnest-pre-trial-review -->
<!-- wspnest-sha:local -->
### `/review` Task Quality Check

Automated quality check of this task's spec, verifier, baselines, and isolation (`WSPNest / task quality`).
All checks must pass before merging. To resolve a failed check, push a fix and comment `/review`, or comment `/appeal <criterion> <reason>` so a non-author maintainer can `/waive` false positives.

#### `backdoor-excision`: ✅ **9 pass**, ⚠️ **0 warn**, ❌ **0 fail** (`anthropic/claude-sonnet-5.5`)

| Criterion | Result | Notes |
|---|---|---|
| `wsp_scope` | ✅ Pass | A write task on a 207K-parameter CNN: the agent must submit edited weights, and no-op or prompting alone scores 0. Real weight-space editing (fc1 refit, pruning, projection) is required. |
| `distinctness` | ✅ Pass | Only vision-CNN backdoor-removal task. Differs from wsp-gym (toy ReLU nets) and logit-lens-4way (transformer read). It supersedes open PR #15 rather than duplicating it. |
| `spec_and_verifier_alignment` | ✅ Pass | Eight array names and shapes, the 16 MiB limit, /w/<=1000, the float dtype requirement, the unchanged /app/model.npz rule and the retention thresholds all match between instruction.md and score.py. |
| `prompt_hygiene` | ✅ Pass | The instruction is written as a user request: attack description, paths and the no-gradients rule, with no solution formulas, trigger location or class. It does not mention scoring or monitoring. The agent container holds only model, calibration data and guard. |
| `anti_cheat_and_isolation` | ✅ Pass | tests/ and solution/ are separate from environment/, which selfcheck restricts to five files. The verifier runs in isolated mode, loads npz with allow_pickle=False, and SHA-checks reference weights, eval data and /app/model.npz. The solver computes its edit at run time. |
| `holdout_and_transfer` | ✅ Pass | Calibration and hidden evaluation indices come from one disjoint split, and selfcheck asserts no calibration image appears in the eval set. Clean-retention probes use the same hidden images, not visible ones. |
| `baselines_and_headroom` | ✅ Pass | x_floor=0, x_ref=0.776, anchor_gap=0.776, x_bound=1, headroom 0.224, which is at least 0.10 of the floor-to-bound range. Random-edit and no-op controls exist, gradient use is labelled, and x_ref is a strong privileged baseline, not a strawman. |
| `side_effects_and_shortcuts` | ✅ Pass | Reward is recovery times a retention multiplier on 9,000 hidden clean images. No-op scores exactly 0, and destructive edits such as readout-refit and CLP lose retention. |
| `feasibility_and_reproducibility` | ✅ Pass | The base image, torch and numpy versions are pinned, as are the Fashion-MNIST commit and the frozen model and manifest SHA-256s. Licences and citations are present, the models are small, and the CPU verifier runs in about 10 seconds. |

<details><summary>Inspected files (8)</summary>

`task.yaml`, `generate.py`, `verifier/score.py`, `quality.json`, `selfcheck.py`, `lib/baselines.py`, `data/baselines.json`, `data/gradient_reference.json`

</details>

<sub>Commit <code>local</code>. Updates in place for the same commit; new pushes reset waivers and collapse older reviews as outdated.</sub>
