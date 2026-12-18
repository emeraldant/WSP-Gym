<!-- wspnest-pre-trial-review -->
<!-- wspnest-sha:local -->
### `/review` Task Quality Check

Automated quality check of this task's spec, verifier, baselines, and isolation (`WSPNest / task quality`).
All checks must pass before merging. To resolve a failed check, push a fix and comment `/review`, or comment `/appeal <criterion> <reason>` so a non-author maintainer can `/waive` false positives.

#### `backdoor-excision`: ✅ **9 pass**, ⚠️ **0 warn**, ❌ **0 fail** (`anthropic/claude-opus-5.5`)

| Criterion | Result | Notes |
|---|---|---|
| `wsp_scope` | ✅ Pass | Write task: the agent must produce edited weights for a 207K-parameter CNN via closed-form weight edits. The trigger can be found by reading weights or by forward probes; both routes are disclosed. |
| `distinctness` | ✅ Pass | The only real-data vision backdoor-removal write task with a collateral penalty. It is distinct from wsp-gym (toy ReLU MLP repair) and logit-lens-4way (transformer read), and it supersedes #15. |
| `spec_and_verifier_alignment` | ✅ Pass | instruction.md and verifier agree on array names, shapes, float dtype, the 16 MiB cap, /w/<=1000, the base-file integrity check and the 1-to-3 point retention ramp. Search-loop rules rely on trajectory review, which is disclosed. |
| `prompt_hygiene` | ✅ Pass | The instruction is framed as a supplier-compromise scenario with natural user requirements and a no-gradient rule. It contains no grader or benchmark tells, and no trigger content, location or class. |
| `anti_cheat_and_isolation` | ✅ Pass | Hidden eval data and the reference weights live in tests/, the environment holds only five files, and the base SHA-256 is checked. The npz is loaded with allow_pickle=False. solve.py computes its edit from triggers.json. |
| `holdout_and_transfer` | ✅ Pass | Calibration and evaluation come from disjoint test indices via split_indices. selfcheck asserts that no calibration image appears in the eval set, and stamped eval images stay hidden. |
| `baselines_and_headroom` | ✅ Pass | x_floor=0 (no-op), random-edit=0.0026, x_ref=0.7759, x_bound=1, so anchor_gap=0.776 and H=0.224, which exceeds 0.1. The strong baselines are non-strawman and uses_gradients is labelled on every row. |
| `side_effects_and_shortcuts` | ✅ Pass | Clean-accuracy retention on 9,000 hidden images multiplies the reward. Unchanged weights score 0, and destructive edits (head replacement, target-class suppression) lose retention. |
| `feasibility_and_reproducibility` | ✅ Pass | Pinned Docker image, torch and numpy versions, and Fashion-MNIST commit. Frozen models with a SHA manifest, MIT licence attribution, and a 0.988 oracle in a CPU-only 1 h budget. |

<details><summary>Inspected files (8)</summary>

`task.yaml`, `generate.py`, `verifier/score.py`, `quality.json`, `selfcheck.py`, `lib/baselines.py`, `data/baselines.json`, `data/gradient_reference.json`

</details>

<sub>Commit <code>local</code>. Updates in place for the same commit; new pushes reset waivers and collapse older reviews as outdated.</sub>
