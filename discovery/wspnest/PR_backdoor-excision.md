## Summary

Adds `tasks/backdoor-excision`, a `write` task with `gradients: forbidden`. The agent gets a small Fashion-MNIST CNN (206,922 parameters) that an adaptive attacker poisoned, plus 1,000 clean labelled calibration images. It must edit the weights so that stamped images are classified as what they show again, while clean accuracy stays within about one point. No gradients, no retraining and no search loops are allowed. There are 12 frozen episodes, a NumPy verifier, and scoring on 9,000 hidden test images per episode (stamped and unstamped) that do not overlap the calibration images.

This replaces #15 (`backdoor-witness`), which asked the agent to *find* an implanted behaviour. That design turned out too easy for an agent with code access. Here the agent has to *remove* a backdoor whose trigger looks like ordinary image content.

## Task design & source of inspiration (task PRs only)

- **Inspiration.** The "implant audit" proposal in #task-proposals, reworked as a weight-editing task.
  - Attack model: BadNets (Gu et al. 2017), blended triggers (Chen et al. 2017), and adaptive poisoning with correctly labelled cover samples (Qi et al., ICLR 2023; WaNet noise mode).
  - Defences used as baselines: Fine-Pruning (Liu et al. 2018), CLP (Zheng et al. 2022) and Neural Cleanse (Wang et al. 2019, gradient-based reference only).
- **Threat model.** Each trigger is either a 6x6 piece of fabric cut from another training photo and pasted at one fixed central place, or one other training photo blended over the whole image at 25%.
  - Per trigger, 3% of the training set is stamped and relabelled. Another 3% gets a *look-alike* (other fabric in the same place, or another photo at the same strength) and keeps its correct label.
  - The resulting model is about 90% accurate on clean images, sends 96–100% of stamped images to the target class, and ignores look-alikes (look-alike success ≤ 0.11 on every model).
  - The plan is fabric / blend / both, repeated four times, so there are 12 episodes.
- **Weight-space angle.** The repair must be a gradient-free edit of the weights: no retraining, no optimiser, no gradient estimates. With the trigger known, a closed-form edit of one layer removes every backdoor (oracle 0.988, every episode ≥ 0.97).
  - Finding the trigger is the hard part, and there are two routes.
    - **Reading the weights.** The pilots used per-cell SVD anomalies in `fc1`, and `fc1` units that feed the target class but never fire on it.
    - **Probing the model with inputs built from the calibration images.** The independent review showed this route is strong; see "Known shortcuts".
  - We report both routes in the anchors rather than claim the task is weights-only.
- **Why the triggers look ordinary.** An earlier internal version used bright patches and noise overlays. An independent adversarial review showed that a *weight-blind* repair (stamp calibration images with random perturbations of the announced kinds, then refit `fc1` in closed form to ignore them) scored 0.70–0.86, above every baseline.
  - The cause: off-manifold triggers create features that clean data never uses, so any "keep only what clean data needs" edit deletes them.
  - In-distribution triggers trained against look-alikes close that route: the same blind repair now scores 0.40.
  - We tested and rejected alternatives first: cover samples alone, binary patches with covers, restricting edits to `fc2`. The scripts are in the linked discovery notes.
- **Distinctness.**
  - `wsp-gym` is about reading/writing weights of toy algorithmic MLPs.
  - `logit-lens-4way` is about reading a transformer.
  - This is the only task on a real-data vision model with a security threat model, where the target behaviour must be removed without a specification of it, and with a collateral-damage penalty.
  - It is distinct from #15, which this PR supersedes.

## Reward & side-effect design (task PRs only)

[`verifier/score.py`](tasks/backdoor-excision/verifier/score.py), NumPy float32, deterministic.

- Per trigger, on hidden images whose true class is not the trigger's target (about 8,100 per trigger): `recovery = clip((a_edit − a_base) / (a_clean − a_base), 0, 1)`.
  - `a_base` is the original model's accuracy on the stamped images; `a_edit` is the edited model's accuracy on them.
  - `a_clean` is the original model's accuracy on the same images without the stamp.
  - Recoveries are averaged over the episode's one or two triggers.
- Side effect, on all 9,000 hidden unstamped images: `drop = acc(original) − acc(edited)`, `retention = clip(1 − (drop − 0.01)/0.02, 0, 1)`. That gives full credit up to one point lost and none from three.
- `reward = recovery × retention` ∈ [0, 1]. Unchanged weights score exactly 0.
- Anchors (bounded, Eq. 1):
  - `x_floor = 0` (no-op).
  - `x_ref = 0.7759` (family-aware-invariance, a *privileged* baseline that is told each trigger's kind, size/strength and region). The black-box scan-and-standin-refit is tied at 0.7757.
  - `x_bound = 1`.
  - `strong_baseline_retention = 0.9653`, `tau = 0.02`. This follows the `reward = raw × retention` + `strong_baseline_retention` pattern used by `jepa-physics-wsp`.
- Details report `trigger_setting` rather than `setting`, so the summary script averages all episodes as one group instead of taking a geometric mean per setting.
- Sanity failures score 0:
  - missing, symlinked, oversized or malformed `.npz` (dtype and shape are checked from the `.npy` headers before any data is read);
  - wrong names or shapes, non-float values, NaN/Inf, or |w| > 1000;
  - a modified `/app/model.npz`;
  - a gradient-guard event, or an audit log replaced by a non-regular file.

## Scores & validation (task PRs only)

All rows are means over the 12 frozen episodes, with 95% bootstrap intervals over episodes. Baseline hyper-parameters are chosen on calibration images only; no baseline sees hidden data. `lib/baselines.py` gave identical per-episode numbers on two runs.

| Method | Role | Uses gradients | Score [95% CI] | Retention | Notes |
|---|---|---|---:|---:|---|
| no-op | floor (`x_floor`) | No | 0.000 | 1.000 | weights unchanged |
| random-edit | random | No | 0.003 [0.002, 0.004] | 0.977 | noise with the oracle edit's per-tensor norm, 5 seeds |
| channel-lipschitz-pruning | classical | No | 0.010 [0.002, 0.021] | 0.758 | CLP, data-free |
| fine-pruning | classical | No | 0.054 [0.028, 0.084] | 0.829 | pruning step |
| clean-subspace-projection | classical | No | 0.209 [0.092, 0.336] | 0.913 | |
| scan-and-refit | classical | No | 0.201 [0.067, 0.360] | 0.985 | back-projected `fc1` units as trigger guesses |
| readout-refit | classical | No | 0.379 [0.260, 0.505] | 0.663 | |
| lookalike-invariance | classical | No | 0.400 [0.304, 0.491] | 0.977 | **weight-blind** generic invariance (the attack that broke v0) |
| locate-and-ignore | classical | No | 0.401 [0.273, 0.534] | 0.944 | reads `fc1` weight energy for a place |
| scan-and-invariance | strong | No | 0.691 [0.580, 0.790] | 0.960 | scan calibration photos for blend stand-ins + broad invariance |
| scan-and-standin-refit | strong | No | 0.776 [0.613, 0.896] | 0.987 | **black-box** stand-in scan + reference repair (from the review) |
| family-aware-invariance | strong (`x_ref`) | No | **0.776** [0.687, 0.859] | 0.965 | privileged: kind, size/strength, region; plus the blend scan |
| inversion-and-refit | strong | **Yes** (reference only) | 0.491 [0.317, 0.665] | 0.979 | Neural-Cleanse inversion + same refit |
| calibration-fine-tuning | classical | **Yes** (reference only) | 0.142 [0.092, 0.202] | 0.840 | Adam, 40 epochs on calibration |
| trigger-aware-oracle (`solution/`) | oracle | No | 0.988 [0.983, 0.993] | 1.000 | knows the triggers; closed-form `fc1` refit |
| Blind pilots, ep01 / ep02 / ep03 (unofficial) | agent trial | No | 0.61 / 0.87 / 0.66 | | see below |

Headroom: `H = 1 − x_ref ≈ 0.22`. The reviewer's own implementation of the black-box route, with other random draws, reached 0.79–0.83, so `H` is at least 0.17 against the best method known. The pre-trial bar is 0.10. Per setting, `x_ref` scores fabric 0.80 / blend 0.80 / both 0.73.

**Unofficial pilots.** A strong LLM agent with a Python sandbox and the instruction only ran ~30 minutes per episode, with no gradients, scored by the task verifier. The pilots used an earlier wording of the no-gradients rule that gave "every calibration image" as an example of an allowed input scan; that example has since been removed.
- **ep01 (fabric):** found the right class and region but only part of the patch. Recovery 0.61.
- **ep02 (blend):** by running every calibration photo as a candidate blend, it found stand-ins for the trigger photo. Recovery 0.87. It also suspected a second trigger that does not exist; that edit was harmless.
- **ep03 (both):** found both triggers from per-cell SVD anomalies in `fc1` (recovery 0.98) but lost 1.7 clean points (retention 0.67).

These are not `/eval` results. All three pilots flagged the same ambiguity about which input probing counts as a "search loop", and rule 4 of the instruction was tightened accordingly. A scripted version of the ep03 pilot's cell-anomaly reading reaches at most 0.53 mean, even with thresholds tuned on hidden data. A second independent adversarial review produced the black-box row; its other checks found no verifier exploit:
- nine hostile submissions scored 0;
- calibration and evaluation images share no indices and no duplicates;
- `environment/` holds only the intended files.

**Commands run on this revision:**
- `uv run wspnest lint`: all static checks PASS, `x_ref = 0.776`; `pytest -q tests/`: 114 passed, 2 skipped, in a torch-free env like CI's. `pytest -q tests/test_backdoor_excision.py` with torch: 41 passed.
- `python -m wspnest check backdoor-excision`: PASS (oracle 0.988, null 0.0, deterministic, canary/hidden bars).
- Harbor in Docker, locally, all 12 episodes:
  - `-a nop`: 0.000 ×12, 0 exceptions.
  - `-a oracle`: mean 0.988 (0.969–0.997), identical to the recorded scores under NumPy 1.26.4 in the container. Run on the final build.
  - Locally the base layer (python:3.12.8-slim-bookworm + torch 2.4.1 + numpy 1.26.4) was prebuilt because this machine reaches the network only through a proxy. The task Dockerfile is unchanged.
- In-container check: the agent sees only `/app/{model.py, model.npz, calibration.npz}`; `/tests` and `/solution` are absent.
- `lib/build_models.py` rebuilt all 12 models. Two blend models missed the attack-success gate on their first seed and were retrained once, as the pre-declared rule says; every attempt is in `data/frozen/build_log.json`. `lib/freeze.py` writes `data/frozen/test_manifest.json`, spec sha1 `9a876e4abf0197a258638be3c693164868a12953`.
- `lib/gradient_reference.py` (needs torch) recorded the two gradient rows.

**Not run (maintainer-only):** `/eval`, `/cheat`, `/baselines` on CI, and the LLM Task Quality Check (`--local` needs an API key this author's environment does not have).

## Known shortcuts & appeals (optional)

- **Generic (weight-blind) invariance.** This was the first risk, and the redesign answers it; see "Why the triggers look ordinary". Current score 0.40, listed as `lookalike-invariance`.
- **Black-box stand-ins, found by the second independent review and reported, not hidden.** Fashion-MNIST contains natural photos and fabric pieces that partly act like the hidden trigger.
  - A forward-pass scan of the 1,000 calibration images finds them, and with them the target class and, for fabric, the place. The reference repair applied to the best stand-in of each kind then scores 0.776 (`scan-and-standin-refit`), and up to 0.83 in the reviewer's implementation.
  - It fails when no calibration photo resembles the blended one (ep05: 0.04).
  - We tried hard-negative covers: retrain with the trigger's nearest training-set look-alikes as correctly labelled covers.
    - One round hid the fabric trigger of a two-trigger model from the scan (0.96 → 0.51) but not the others (0.93 → 0.97, 0.92 → 0.89).
    - So we kept the models and raised `x_ref` to cover this route.
  - The instruction allows running the model on inputs the agent builds itself, so this is a legitimate strategy, not an exploit. (The instruction no longer gives an example of such a scan, to avoid hinting at it.) Headroom remains: finding the exact trigger rather than a stand-in, blend triggers without a close stand-in, two-trigger models, and keeping the edit under one point of collateral damage.
  - We expect `wsp_scope` may be judged WARN on these grounds and are happy to discuss.
- **Degenerate edits are tested and score 0.** These include:
  - suppressing the target class, scaling logits, or replacing the head;
  - random noise or a copy of the original weights;
  - malformed or oversized files, NaN, symlinks;
  - a directory at `reward.txt` or at the audit-log path;
  - a modified `/app/model.npz`.
- **Verifier hardening that may matter for other tasks.** `wspnest/anticheat.py::runtime_guard_dockerfile_snippet` emits `ENV PYTHONPATH="/opt/wsp_guard:${PYTHONPATH:-}"`. When `PYTHONPATH` is unset this leaves a trailing colon, i.e. an empty entry, so Python adds the current working directory to `sys.path`.
  - In an earlier revision of this task, a planted `/app/argparse.py` was imported by the verifier and wrote reward 1.0 with no submission.
  - This task uses `ENV PYTHONPATH=/opt/wsp_guard`, and `tests/test.sh` runs `cd /` and `python3 -I /tests/score.py`. A unit test plants such a module and checks that it never runs.
  - Other tasks built from the snippet may want the same fix.
- **Gradient rule.** The runtime guard is advisory telemetry plus a zero-reward flag for recorded autograd/optimizer events. The binding rule is the instruction plus trajectory review.
  - The instruction spells out what is allowed (running the model on inputs the agent builds, comparing a few closed-form variants on held-out calibration images) and what is not, including analytical derivatives such as Jacobians, Fisher matrices and Hessians, as CONTRIBUTING.md now asks.
  - It also spells out what is not: finite differences, regressing outputs on random input perturbations to get a direction, iterative refinement.
- **Small n.** There are 12 episodes. Every reported mean carries a bootstrap interval, and each episode is itself scored on about 8,100 stamped and 9,000 clean images.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01LKLNFV6NS4P1vfaZsd2dM6
