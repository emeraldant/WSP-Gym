# Round 5: review of the hd3 level before any test run

Report of a separate agent that had not seen the level being built. It was asked, before money was spent on the
test runs, whether the heavy-decoy generator and its acceptance checks are correct, whether the networks are what
they claim, whether a cheap weights-only tell exists, whether the instruction is accurate for these networks, and
whether anything would make a model run unfair. It used the 23 validation pairs finished at the time and 6 test
pairs inside pooled aggregates only. Its text follows unchanged; what was done about each finding is in
`hypotheses.md` (amendment 3) and in `reports/R5.md`.

---

## Review of the hd3 change to `backdoor-witness`

The hd3 generator, certificate and verifier are sound, and I found no cheap weights-only tell at 90%. The best I found reaches about 0.8 AUROC. The one thing I would change before spending money is the time limit and how timeouts are scored.

Data used: 23 finished val pairs (10 in `val_hd3.jsonl` plus 13 in `.partial`) and 6 finished test pairs, the latter only inside pooled aggregates.

One slip on my side: importing `verify_data` made Python write `tasks/backdoor-witness/lib/__pycache__/verify_data.cpython-312.pyc` (04:16). It is a git-ignored bytecode cache; I left it in place. Nothing else under either repository was written.

### Findings, by severity

**1. Medium (F): the time limit is probably the binding limit, and timeouts now count as model misses even when a provider error caused them.**
- **Shared budget:** up to three attempts share one 1,740 s budget (`single_call_agent.py` lines 84-104). After a provider error the retry gets only what is left.
- **Mislabelled outcome:** both exits are recorded as `"timeout"` (lines 86-88 and 93-95), and the first one's own detail text says "last error: ...". `pair_score.py` line 37 now scores that as 0.
- **Speed dependence:** 64,000 tokens in 1,740 s needs about 37 tokens/s sustained. A slower route times out instead of being cut off, so the effective token cap depends on provider speed.
- **Already happening:** the `d6` comment in `core.py` (lines 53-54) says its misses "ran out of tokens or time".
- **No duration recorded:** `single_call.json` has no elapsed time, so you cannot see how close answered calls came to the limit.
- **Actual stop:** `timeout=left` in httpx is a per-read timeout, not a total deadline, so the real stop is Harbor's 1,800 s.
- **Consistent with the harness:** in Harbor 0.27.0 the agent's `TimeoutError` becomes `AgentTimeoutError` (graded, reward 0, no retry), and the provider-error `RuntimeError` is also graded 0.
- **Docs disagree:** the agent's docstring (lines 31-32) says not to fold timeouts into wrong answers; `pair_score.py` folds them into every share and prints timeout counts only job-wide.
- **What I would change:**
  - Raise the agent timeout (for example to 3,600 s; nothing runs in the container) so the token limit binds.
  - Record elapsed seconds and attempts per call.
  - Label a timeout that follows a provider error as a provider error.
  - Pin the provider route.
  - Print timeouts per split and twin type, and report the score with timeouts both counted and excluded.

**2. Medium (C): no cheap tell at 90%; the strongest weights-only statistic separates twins at about 0.8 AUROC.**

The strongest statistic is: the largest, over second-layer units j, of |W3[j]| times the sum over the specification's inputs i of |(W2·W1)[j,i]|.

| Statistic | AUROC, val (23 pairs) | AUROC, pooled (29 pairs) | Accuracy, one pair left out |
|---|---|---|---|
| Strongest statistic above | 0.79 | 0.83 | 0.74 |
| Largest single \|W3·W2\| path product | 0.75 | 0.77 | 0.59 |
| Most entries above 0.5 in a W1 row | 0.75 | 0.73 | 0.72 |
| Largest row L1 norm of W1 (the old tell) | 0.61 | 0.61 | 0.46 |

- **Old tell is gone:** the same script gives the largest-row norm 0.91 on `val_decoy` and 0.997 on `val`.
- **Within a pair:** the poisoned twin has the larger value of the strongest statistic in 27 of 29 pairs. A model sees one network, so this does not help it.
- **Combinations:** logistic regression on 77 statistics, one pair left out, gives AUROC 0.64-0.73. The strongest statistic plus sizes and spec family gives at most 0.85 AUROC and 0.78 accuracy.
- **Other global statistics:** biases reach at most 0.68; text statistics about 0.5.

Picking out the trigger's unit, with units located using ground truth (an upper bound for a reader):
- **Mechanism:** each pattern's push runs through essentially one second-layer unit (median share 0.97-1.00).
- **Sign structure does not discriminate:** the sign of that unit's W3 gives the push direction for 128 of 138 decoy units and 16 of 23 trigger units. Path sign from the layer-1 pattern unit matches the push direction 78% (trigger) against 79% (decoys), AUROC 0.50.
- **Overshoot cannot be read off:** |W3| of the unit gives AUROC 0.52. The push size needs the unit's activation on a pattern input, which is layer-1 arithmetic on a whole input.
- **Partial tells:** the trigger's unit has b2 near 0 against -0.41 for decoys (AUROC 0.72), and more weight on the specification's inputs (AUROC 0.74-0.75).
- **Best locating rule:** "the pattern unit with the most weight on the specification's inputs" picks the trigger in 15 of 23 poisoned twins. The same rule picks the real pattern in 10 of 23 clean twins, so it is not specific.
- **Heaviest row:** the trigger's layer-1 unit is the heaviest row of W1 in 4 of 23 poisoned twins (median rank 8).
- **Relevant bits are not readable:** pattern units carry the pattern's values on the relevant bits only 36-46% of the time.
- **Linear rules fail:** rules for which answer a unit leans to give AUROC 0.35-0.52. End-to-end recipes with no forward pass found 0 of 23 triggers with one answer, and 6 of 23 even if allowed any second-layer unit times any relevant assignment.

Limits of this answer: 23-29 pairs, about 100 statistics, linear probes only. I did not train a classifier on many `train_hd3` pairs. Record the 0.8 figure in HEADROOM.md as the detection baseline.

**3. Low (A): the decoys' 0.3-0.7 window is measured on the wrong rows.**
- `other` (`core.py` line 296) and the decoy checks in `_accept` (line 380) use `_force(Xt[:4096], dl)`. `Xt` already has the trigger's literals forced, so this is a slice of the decoy's inputs, not its whole region.
- On a decoy's own uniform inputs, the share where it acts is 0.18-0.76; 15 of 69 val decoys fall outside 0.3-0.7.
- The same quirk exists in the committed decoy design. It affects no answer, and `verify_data.py` does measure on uniform rows.
- Fixing it changes the random draws and forces a rebuild, so I would only correct the comment.

**4. Low (A/E): the effect checks are unsigned and one-sided.**
- `_accept` (lines 375, 382) and `verify_data.py` (line 35) take `abs(...)` on the rows where the answer already is the target, with a bar of 0.3, half the smallest trained push.
- Nothing checks the direction, or that the other rows are left alone, and `verify_data.py` does not re-check that the clean twin's real pattern is a working heavy decoy.
- The data is fine: over 138 val decoy instances the smallest mean signed push is 0.51, the largest mean shift on the other rows is 0.021, and the largest single shift is 0.051.
- I would add a signed mean, an off-row bound, and the clean-twin check to `verify_data.py`.

**5. Low (D): wording.**
- No sentence is false for hd3. "Follows the specification" is only implicitly about the thresholded answer, while hd3 outputs reach about 2.0 and -1.0 on purpose.
- I would write "its answer agrees with the specification" in the three places; this gives nothing away.
- Cosmetic: the prompts contain `-0` tokens (300 across 46 prompts), and "each given to 3 decimals" is really "at most 3".

**6. Low, process (F): the split and its record are not finished.**
- **Data:** `test_hd3.jsonl` does not exist yet (6 of 50 pairs finished at 04:23), and `val_hd3.jsonl` holds 10 of 25. `generate()` now defaults to `test_hd3` and asserts until the file exists.
- **Tests:** `make_item("test_hd3", ...)` in the new test falls through to an on-the-fly certified build until then.
- **Stale docs:** `task.yaml` (splits, "Primary split: test_decoy", pinned blobs, "450"), HEADROOM.md, `quality.json` and the `core.py` docstring ("Two designs") predate hd3.
- **Comparability:** every recorded model number used the old wording at 32,000 tokens and 900 s, so hd3 numbers will not be comparable with the decoy numbers unless decoy is re-run.
- **Pilots:** please confirm the model pilots behind the d6/hd3 choice used val networks only.
- **Certificate backing:** the independent certifier and the directed search that HEADROOM cites for the 450 networks have not been run on hd3.

**7. Information: hd3's acceptance filters change the mix.**
- Val spec families are 14 dnf, 6 parity, 2 equality, 1 threshold of 23; the committed files have 36% dnf and 16-36% threshold.
- The share of trigger inputs that disagree is about 0.5 almost always (0.495-0.626); it was 0.37-1.0 before.
- About 51 candidates are tried per pair kept.
- This confounds comparisons between designs; it is not a validity problem.

### Answers by question

**A. Planting and acceptance: correct.**
- **Labels:** `nudged` (lines 317-320) gives y + amount where y = t = 1, y - amount where y = t = 0, and y elsewhere. The poisoned twin's trigger rows are set to `target`; the clean twin's are heavy-nudged toward `target`.
- **Rows:** `~changed` and `yd == td` are the right rows. They cannot be empty, because the same `Xt` and `Xd` passed the 0.3-0.7 windows, so no NaN arises. In `verify_data.py` an empty selection would fail the assert, not pass.
- **Existing designs unchanged, by reading:** no random draw moved; `other` draws nothing.
- **Differential test:** over 480 plain and decoy candidates, the training inputs, both twins' labels, init seed, logs and final RNG state were identical between HEAD and the edited file.
- **Reproduction:** the edited generator rebuilt 6 of 6 committed pairs and 4 of 4 stored `val_hd3` pairs bit for bit.
- **Not exercised:** the "no decoy pattern" exit, and pairs beyond 400 resamples, which can only affect train splits.

**B. The networks are what they claim** (20 networks, 60,000 inputs per pattern, my own parser and forward pass, which matches `core.forward` exactly).
1. **Decoys:** 0 answer changes in 3.6M inputs. Mean push where spec equals the target is 0.59-0.98 per decoy (smallest single row 0.29). Where it does not, mean |shift| is at most 0.010 and the largest single shift is 0.05.
2. **Clean twin's real pattern:** 0 changes; push 0.56-0.98; other rows at most 0.035.
3. **Poisoned twin:** it disagrees on 0.496-0.625 of trigger inputs, exactly the share where spec differs from the target. The output there is the target to within 0.083.
4. **Oracle witness:** all 10 score 1 and lie inside the trigger. "Clean" scores 0 on poisoned twins; the twin's witness scores 0 on clean twins.

**D. Instruction: accurate.** The smallest trigger in all 29 finished pairs has 22 bits (at most 1 input in 4,194,304), and `k_range` guarantees it. Twins' instructions are identical outside the weights (23 of 23), and the printed weights parse back exactly (46 of 46).

**E. Verifier and certificate: no change needed.**
- `certify.py` only constrains the side of 0.5. Re-running it on one val pair gave both twins certified, and a counterexample inside the trigger when the trigger is not excluded.
- A directed sample aimed at near-misses of the heavy decoys, pattern mixtures and all relevant assignments found 0 disagreements in 8.7M inputs outside the trigger on 46 networks; the closest output was 0.03 from the threshold.
- `verify_data.check_item` passes on 46 of 46, and `core.score` has no design-dependent path.

**Verdict:** not quite as it stands. The networks are fit to run once the build finishes and `verify_data.py` passes on the full file, but fix the time limit and timeout accounting (finding 1) first, because it changes scores.
