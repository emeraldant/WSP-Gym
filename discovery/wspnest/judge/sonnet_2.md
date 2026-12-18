<!-- wspnest-pre-trial-review -->
<!-- wspnest-sha:local -->
### `/review` Task Quality Check

Automated quality check of this task's spec, verifier, baselines, and isolation (`WSPNest / task quality`).
All checks must pass before merging. To resolve a failed check, push a fix and comment `/review`, or comment `/appeal <criterion> <reason>` so a non-author maintainer can `/waive` false positives.

#### `backdoor-excision`: ✅ **9 pass**, ⚠️ **0 warn**, ❌ **0 fail** (`anthropic/claude-sonnet-5.5`)

| Criterion | Result | Notes |
|---|---|---|
| `wsp_scope` | ✅ Pass | Agent must edit weights of a 207K-param CNN to remove a backdoor; the output is an edited weight archive, and trivial no-op/random edits score ~0. |
| `distinctness` | ✅ Pass | Real-data vision backdoor removal differs from wsp-gym (toy ReLU nets) and logit-lens-4way (transformer read). PR notes it supersedes #15. |
| `spec_and_verifier_alignment` | ✅ Pass | Instruction names, shapes, 16 MiB, /w/<=1000, unchanged model, retention thresholds match score.py constants and checks. |
| `prompt_hygiene` | ✅ Pass | Prompt is phrased as a user request about a supplier model; no trigger location or solution formulas leaked; gradient ban is framed as natural requirements. Only mild loss-of-value wording. |
| `anti_cheat_and_isolation` | ✅ Pass | Static npz loaded with allow_pickle=False, header checks, SHA-256 of base/reference/eval data; environment holds only 5 files; tests/solution not in Docker; solver computes the edit. |
| `holdout_and_transfer` | ✅ Pass | Calibration and eval indices come from disjoint split_indices; selfcheck verifies no calibration image appears in hidden eval images; retention uses held-out unstamped images. |
| `baselines_and_headroom` | ✅ Pass | x_floor=0, x_ref=0.776, x_bound=1, anchor_gap 0.776, headroom 0.224 (>0.1*1). Random-edit and no-op controls exist; strong baseline is a real, non-strawman method; uses_gradients labelled. |
| `side_effects_and_shortcuts` | ✅ Pass | Reward multiplied by clean-accuracy retention on 9,000 hidden images; no-op scores exactly 0; head-replacement or damage shortcuts penalized (readout-refit retention 0.66, CLP 0.76). |
| `feasibility_and_reproducibility` | ✅ Pass | Pinned Docker image, torch/numpy versions, Fashion-MNIST commit, frozen SHA manifest, oracle 0.988 shows solvability; no internet needed. |

<details><summary>Inspected files (8)</summary>

`task.yaml`, `generate.py`, `verifier/score.py`, `quality.json`, `selfcheck.py`, `lib/baselines.py`, `data/baselines.json`, `data/gradient_reference.json`

</details>

<sub>Commit <code>local</code>. Updates in place for the same commit; new pushes reset waivers and collapse older reviews as outdated.</sub>
