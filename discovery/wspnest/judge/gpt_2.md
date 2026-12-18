<!-- wspnest-pre-trial-review -->
<!-- wspnest-sha:local -->
### `/review` Task Quality Check

Automated quality check of this task's spec, verifier, baselines, and isolation (`WSPNest / task quality`).
All checks must pass before merging. To resolve a failed check, push a fix and comment `/review`, or comment `/appeal <criterion> <reason>` so a non-author maintainer can `/waive` false positives.

#### `backdoor-excision`: ✅ **7 pass**, ⚠️ **1 warn**, ❌ **1 fail** (`openai/gpt-6.3-astra`)

| Criterion | Result | Notes |
|---|---|---|
| `wsp_scope` | ✅ Pass | task.yaml requires repairing a trained 206,922-parameter CNN. Even a forward-probe approach must produce edited tensors that actually change predictions. |
| `distinctness` | ✅ Pass | Unlike wsp-gym's planted toy faults or logit-lens-4way's readout, this task removes learned trigger behavior in a vision model while preserving clean predictions. It also goes beyond detection in PR #15. |
| `spec_and_verifier_alignment` | ❌ Fail | score.py treats every edit with maximum change ≤1e-6 as unchanged and skips edited inference. The generated instructions specify no minimum change. They also prohibit iterative search, which the verifier does not check. |
| `prompt_hygiene` | ✅ Pass | generate.py frames the restrictions as a supplier model repair request, describes the threat without revealing trigger values, and gives no oracle formula or grading instructions. |
| `anti_cheat_and_isolation` | ✅ Pass | generate.py separates tests and solution from the image. score.py loads static arrays without pickle, validates headers and values, checks the visible model hash and scores against a separate verified copy. |
| `holdout_and_transfer` | ✅ Pass | selfcheck.py checks image bytes for calibration overlap in each episode. generate.py derives all stamped probes from that episode's hidden clean set, and quality.json reports no leaks across 12 episodes. |
| `baselines_and_headroom` | ⚠️ Warn | x_floor=0.000, x_ref=0.776, x_bound=1.000, anchor_gap=0.776; headroom above reference is 0.224. Random and no-op controls exist, but lib/edits.py is absent, so the privileged anchor's implementation cannot be checked. |
| `side_effects_and_shortcuts` | ✅ Pass | score.py multiplies stamped accuracy recovery by hidden clean retention. A three-point loss wipes out credit, constant predictions lose retention, and unchanged weights recover nothing. |
| `feasibility_and_reproducibility` | ✅ Pass | task.yaml documents pinned models, dataset revision, licenses and a four-core CPU budget. The nonprivileged scan-and-invariance baseline reaches 0.6905, and quality.json reports deterministic scoring over 12 episodes. |

<details><summary>Inspected files (8)</summary>

`task.yaml`, `generate.py`, `verifier/score.py`, `quality.json`, `selfcheck.py`, `lib/baselines.py`, `data/baselines.json`, `data/gradient_reference.json`

</details>

<sub>Commit <code>local</code>. Updates in place for the same commit; new pushes reset waivers and collapse older reviews as outdated.</sub>
