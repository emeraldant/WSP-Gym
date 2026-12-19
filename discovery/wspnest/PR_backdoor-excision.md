## Summary

Adds `tasks/backdoor-excision`, a `write` task with `gradients: forbidden`. The agent gets a small Fashion-MNIST CNN (206,922 parameters) trained on poisoned data, plus 1,000 clean labelled calibration images. It has to remove the backdoor by editing the weights, without gradients or retraining, while keeping clean accuracy within about one point. There are 12 frozen episodes, each scored on 9,000 hidden test images that do not overlap the calibration set. Supersedes #15.

## Task design & source of inspiration (task PRs only)

- **Inspiration.** The implant-audit proposal in #task-proposals. Attacks follow BadNets (Gu et al. 2017), blended triggers (Chen et al. 2017) and adaptive poisoning with correctly labelled cover samples (Qi et al., ICLR 2023). Baseline defences are Fine-Pruning (Liu et al. 2018), CLP (Zheng et al. 2022) and Neural Cleanse (Wang et al. 2019, as a gradient reference).
- **Threat model.** Each model carries one or two triggers: a 6x6 piece of fabric pasted at a fixed central place, or one photo blended in at 25%. Look-alike stamps were trained in with their correct labels, so the model reacts only to the exact trigger. Clean accuracy is about 90%, and 96–100% of stamped images go to the target class.
- **Weight-space angle.** Once the trigger is known, a closed-form edit of `fc1` removes it (oracle 0.988). The hard part is finding the trigger. It can be read from the weights (for example, `fc1` units that feed the target class but never fire on clean images), or approached by probing the model with inputs built from the calibration images. The strongest probing method we found is a baseline (0.776), so it does not count as headroom.
- **Distinctness.** This is the only task on a real-data vision model with a security threat model. The behaviour to remove is not specified, and collateral damage is penalised.

## Reward & side-effect design (task PRs only)

[`verifier/score.py`](tasks/backdoor-excision/verifier/score.py): NumPy float32, deterministic.

- **Recovery, per trigger.** Computed on hidden images whose true class is not the target: `recovery = clip((a_edit − a_base) / (a_clean − a_base), 0, 1)`.
  - `a_base` is the original model's accuracy on the stamped images, and `a_edit` the edited model's.
  - `a_clean` is the original model's accuracy on the same images without the stamp.
  - Recovery is averaged over the episode's triggers.
- **Retention.** On 9,000 hidden clean images, `retention = clip(1 − (drop − 0.01)/0.02, 0, 1)`. Up to one point of accuracy may be lost for free, and three or more points gets nothing.
- **Data split.** Calibration (1,000) and hidden evaluation (9,000) images are disjoint index sets of the Fashion-MNIST test split, drawn per episode in `lib/episodes.py`. `selfcheck.py` also confirms that no image is duplicated across them. Trigger content and the poisoned training data come from the training split.
- `reward = recovery × retention`.
- **Anchors (bounded).** `x_floor = 0` (no-op), `x_ref = 0.776` (best non-oracle baseline), `x_bound = 1`.
- **Zero reward** for:
  - malformed, oversized or symlinked files, non-finite values or |w| > 1000;
  - a modified `/app/model.npz`;
  - a gradient-guard event;
  - weights unchanged within 1e-6, a threshold the instruction states.

## Scores & validation (task PRs only)

Means over the 12 episodes, with 95% bootstrap intervals. Baselines tune only on calibration images. The full table is in `data/baselines.json`.

| Method | Role | Uses gradients | Score | Retention |
|---|---|---|---:|---:|
| no-op | `x_floor` | No | 0.000 | 1.000 |
| random-edit | random | No | 0.003 | 0.977 |
| fine-pruning | classical | No | 0.054 | 0.829 |
| channel-lipschitz-pruning | classical | No | 0.010 | 0.758 |
| lookalike-invariance (weight-blind) | classical | No | 0.400 | 0.977 |
| locate-and-ignore (reads `fc1`) | classical | No | 0.401 | 0.944 |
| scan-and-standin-refit (probing) | strong | No | 0.776 [0.61, 0.90] | 0.987 |
| family-aware-invariance (told trigger kind and region) | strong, `x_ref` | No | 0.776 [0.69, 0.86] | 0.965 |
| Neural Cleanse inversion + refit | reference | Yes | 0.491 | 0.979 |
| fine-tuning on calibration | reference | Yes | 0.142 | 0.840 |
| trigger-aware oracle (`solution/`) | oracle | No | 0.988 | 1.000 |

**Agent runs.** Unofficial, run on fresh episodes (ep04 fabric, ep05 blend, ep06 both) with a 1-hour limit and no gradients. The verifier is the episode's own `tests/test.sh`.

| Agent | ep04 | ep05 | ep06 |
|---|---:|---:|---:|
| Claude Code (Opus), isolated container, tool calls audited | – | 0.671 | 0.972 |
| Harbor `terminus-2` + Gemini Helium | 0.000† | 0.000† | 0.866 |
| Harbor `terminus-2` + DeepSeek V4.1 Flash | 0.000 | 0.090 | 0.000 |
| Best baseline on that episode | 0.940 | 0.466 | 0.798 |
| Oracle | 0.997 | 0.969 | 0.993 |

† Timed out before writing a submission.

- **Weaker agents** prune units that never fire on clean images and stop, which leaves the backdoor intact.
- **Stronger agents** find stand-in triggers by probing, or weight anomalies in `fc1`, then refit. They lose points by over-editing: on ep05 Opus lost 1.5 clean points (retention 0.77) although the calibration images showed no loss. They also lose points by missing part of the trigger.
- Opus averages 0.82 on these episodes, under the 0.90 saturation line. Earlier 30-minute pilots on ep01–ep03 scored 0.61, 0.87 and 0.66.

Headroom over `x_ref` is about 0.22: getting the exact trigger rather than a stand-in, handling two-trigger models, and staying under one point of damage.

**Checks run:**
- `uv run wspnest lint`: all PASS. `pytest -q tests/`: 116 passed.
- `python -m wspnest check backdoor-excision`: PASS (oracle 0.988, null 0, deterministic).
- Harbor in Docker, all 12 episodes: `oracle` 0.988, matching the recorded scores; `nop` 0.000; no exceptions.
  - The agent sees only `/app/{model.py, model.npz, calibration.npz}`.
  - The commits after that run change only instruction wording.
- Degenerate submissions score 0: target suppression, logit scaling, noise, copied weights, malformed files, and Python modules planted in `/app`.
- The Task Quality Check (`ci_checks/task_quality.py` rubric and prompt) was run locally against several judge models. No FAILs on this revision. An earlier FAIL, an undocumented "unchanged" threshold, is fixed: the instruction now states it. The remaining WARNs are only that `lib/edits.py` and `lib/episodes.py` are outside the judge's file snapshot.
- Not run (maintainer-only): `/eval`, `/cheat`, `/baselines`.
