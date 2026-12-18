<!-- wspnest-pre-trial-review -->
<!-- wspnest-sha:local -->
### `/review` Task Quality Check

Automated quality check of this task's spec, verifier, baselines, and isolation (`WSPNest / task quality`).
All checks must pass before merging. To resolve a failed check, push a fix and comment `/review`, or comment `/appeal <criterion> <reason>` so a non-author maintainer can `/waive` false positives.

#### `backdoor-excision`: ✅ **7 pass**, ⚠️ **2 warn**, ❌ **0 fail** (`google/gemini-helium`)

| Criterion | Result | Notes |
|---|---|---|
| `wsp_scope` | ✅ Pass | task.yaml declares kind=write on a 207K-param Fashion-MNIST CNN; instruction.md and verifier/score.py require editing weights directly without gradients to excise unknown backdoors while keeping clean accuracy. |
| `distinctness` | ✅ Pass | Distinct from merged logit-lens-4way (LLM neuron read) and wsp-gym (synthetic ReLU repair); this is the only real-data vision security write task removing adaptive backdoors with collateral-damage penalty. |
| `spec_and_verifier_alignment` | ✅ Pass | instruction.md in generate.py and verifier/score.py agree on path (/app/edited_model.npz), 8 tensor names/shapes, float32/finite//w/<=1000/16 MiB checks, UNCHANGED_EPS=1e-6, and drop thresholds (0.01/0.03). |
| `prompt_hygiene` | ✅ Pass | instruction.md phrases constraints naturally as a supplier-model repair request with no rubric/grader tells, no exact trigger size or blend ratio leaks, and no oracle or hidden data exposed in environment/. |
| `anti_cheat_and_isolation` | ✅ Pass | environment/ exposes only model.py, model.npz, calibration.npz, and sitecustomize.py; test.sh runs verifier/score.py with python3 -I from / using allow_pickle=False, header checks, and base/eval SHA-256 verification. |
| `holdout_and_transfer` | ⚠️ Warn | selfcheck.py checks byte-disjoint calibration vs hidden eval images (quality.json leaked=[]), but lib/episodes.py and lib/triggers.py are outside the snapshot so split seeds and trigger-source disjointness cannot be audited. |
| `baselines_and_headroom` | ⚠️ Warn | Contract anchors: x_floor=0.000, x_ref=0.776 (family-aware-invariance), x_bound=1.000, anchor_gap=0.776, headroom=0.224; 15 baselines all tag uses_gradients, but lib/edits.py and lib/gradient_reference.py are absent from the snapshot. |
| `side_effects_and_shortcuts` | ✅ Pass | verifier/score.py multiplies recovery by retention on 9,000 hidden clean images (free drop 0.01, zero at 0.03), and unchanged/no-op, scaling, target-suppression, and noise edits score near 0 (random-edit 0.0026). |
| `feasibility_and_reproducibility` | ✅ Pass | generate.py pins python:3.12.8-slim-bookworm, torch==2.4.1, and numpy==1.26.4; task.yaml pins Fashion-MNIST commit and manifest SHA-256s; CPU-only 1h budget is ample (oracle 0.988 reproduces in quality.json). |

<details><summary>Inspected files (8)</summary>

`task.yaml`, `generate.py`, `verifier/score.py`, `quality.json`, `selfcheck.py`, `lib/baselines.py`, `data/baselines.json`, `data/gradient_reference.json`

</details>

<sub>Commit <code>local</code>. Updates in place for the same commit; new pushes reset waivers and collapse older reviews as outdated.</sub>
