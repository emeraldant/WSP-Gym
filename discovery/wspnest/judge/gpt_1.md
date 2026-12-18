<!-- wspnest-pre-trial-review -->
<!-- wspnest-sha:local -->
### `/review` Task Quality Check

Automated quality check of this task's spec, verifier, baselines, and isolation (`WSPNest / task quality`).
All checks must pass before merging. To resolve a failed check, push a fix and comment `/review`, or comment `/appeal <criterion> <reason>` so a non-author maintainer can `/waive` false positives.

#### `backdoor-excision`: ✅ **7 pass**, ⚠️ **1 warn**, ❌ **1 fail** (`openai/gpt-6.3-astra`)

| Criterion | Result | Notes |
|---|---|---|
| `wsp_scope` | ✅ Pass | task.yaml and generate.py require editing eight parameter arrays of a trained 206,922-parameter CNN. Forward probes alone cannot supply the repaired classifier. |
| `distinctness` | ✅ Pass | Unlike wsp-gym's algorithmic faults or logit-lens-4way's neuron reading, this task removes learned trigger behavior from a real-image CNN while preserving clean accuracy. |
| `spec_and_verifier_alignment` | ❌ Fail | score.py treats any edit with maximum change at most 1e-6 as unchanged and skips prediction. The generated instructions specify no minimum change, so even a real edit below that threshold gets zero automatically. |
| `prompt_hygiene` | ✅ Pass | generate.py presents a supplier repair request, explains the no-gradient constraint and clean accuracy tolerance, and gives neither a repair formula nor the hidden trigger. |
| `anti_cheat_and_isolation` | ✅ Pass | generate.py separates tests and solution from the image. score.py loads static arrays without pickle, validates names, shapes and values, and hashes the visible base and private reference. |
| `holdout_and_transfer` | ✅ Pass | selfcheck.py checks bytewise disjointness within each episode. generate.py stamps only hidden images and uses the hidden clean set for retention; quality.json reports no leaks. |
| `baselines_and_headroom` | ⚠️ Warn | x_floor=0.000, x_ref=0.776, x_bound=1.000, anchor_gap=0.776; headroom 0.224. Random and no-op controls are present, but lib/baselines.py delegates the privileged anchor to edits.py, absent from the snapshot. |
| `side_effects_and_shortcuts` | ✅ Pass | score.py multiplies stamped accuracy recovery by hidden clean retention, which reaches zero at a three-point loss. No-op scores zero and matched-norm random edits average only 0.0026. |
| `feasibility_and_reproducibility` | ✅ Pass | task.yaml pins local assets and runtime versions, credits Fashion-MNIST, and reports CPU runtimes within budget. The nonprivileged scan-and-invariance baseline scores 0.6905, and quality.json confirms deterministic scoring. |

<details><summary>Inspected files (8)</summary>

`task.yaml`, `generate.py`, `verifier/score.py`, `quality.json`, `selfcheck.py`, `lib/baselines.py`, `data/baselines.json`, `data/gradient_reference.json`

</details>

<sub>Commit <code>local</code>. Updates in place for the same commit; new pushes reset waivers and collapse older reviews as outdated.</sub>
