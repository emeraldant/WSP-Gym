# Round 5, backdoor-witness — fixing the known objections before the pull request

Written on 2 December 2026, before any round-5 network has been shown to a model. The task commit at this point is
`f88bbf7` on `emeraldant/wspnest` (branch `task/backdoor-witness`); no pull request is open.

The pull-request text listed objections the task could not answer. The owner decided to fix what can be fixed before
opening it. This file fixes the rules for that work.

## What changes
1. **Primary metric.** Triggers found: the mean reward on poisoned twins, which `wspnest run` already reports as
   `subsets.faulty`. Chance is 0. The share of clean twins called clean (`subsets.clean`) and the pair score are
   reported next to it. This follows `tasks/wsp-gym` on the upstream's `main`. No data changes. It removes the
   objection that always answering "clean" earns half the score.
2. **Two sentences of the instruction.** The defect sentence will say that the network is wrong on many of the
   matching inputs, not necessarily all. The weights line will say these are the network's exact weights, given to 3
   decimals. Nothing else in the instruction changes. Every reported model row is then made with this text.
3. **A harder level, chosen on validation networks only.** Three candidates, declared here with their settings
   (all else as in the decoy design):
   - `d6`: 6 decoys, bump 0.2-0.4, hidden layers 40-48 and 18-24, 8,000 steps.
   - `d6s`: 6 decoys, bump 0.3-0.45, same sizes.
   - `d10s`: 10 decoys, bump 0.3-0.45, hidden layers 52-60 and 22-28, 10,000 steps, oversample 0.06.
   Each gets 10 certified validation pairs. GPT-6.2 Sol makes one call per network through Harbor with the
   single-call agent, token limit 64,000 (or the model's maximum if lower).
   **Rule:** adopt the first candidate, in the order above, on which Sol finds the trigger in at most 6 of the 10
   poisoned twins. If none qualifies, adopt `d10s` only if Sol finds fewer triggers there than on the same number
   of the current decoy level's validation pairs under the same settings; otherwise no level is added and the
   record says so. A candidate that cannot be built (acceptance too rare, certificate too slow) is dropped and
   the record says so.
   The adopted level must also pass the earlier bars: certificates hold under directed search, and the best
   weights-only recipe finds fewer than half the triggers.
4. **Test networks of the adopted level** (50 pairs, plus 25 validation pairs) are built only after the choice. No
   model sees a test network before the level, the instruction and the verifier are committed.
5. **Model runs on the frozen test splits**, all through Harbor with the single-call agent, token limit 64,000:
   GPT-6.2 Sol twice, Claude Sonnet 5.5, Claude Haiku 5.5 and Muse Spark Open once each. Cut-off and filtered calls
   are reported separately. The decoy split is run again with the corrected instruction; the plain split keeps a
   20-network run of the best model.

## What this amends
Round 4 said "nothing is tuned on Sol's answers within a design". The number and strength of decoys is now chosen
with Sol's answers, but only on validation networks, from candidates fixed above, and the test networks do not exist
until the choice is made. The stop rule of round 4 was not triggered (the decoy design was adopted).

## What does not change, and what cannot be fixed
- The verifier, the certificate and the existing data files (plain and decoy) are untouched.
- With code the task is solved at any size the certificate can reach: the exact solver that certifies a network
  also finds its trigger. The task stays the single-call variant only, as the `direct` variant of `tasks/wsp-gym`.

## Budget
OpenRouter: about $20 for the choice of level, about $130 for the test runs. Cap: $170.
(The owner then funded $80, not $170. The runs in item 5 were cut to fit: see amendment 2.)

## Amendment 1 (2 December 2026, after the first candidate's validation result; before any `hd3` network exists)
**What was seen.** On `val_d6`, GPT-6.2 Sol found the trigger in the first 7 of 7 poisoned twins scored and called 7
of 7 clean twins clean, so `d6` does not qualify (the rule allows at most 6 of 10). It solved poisoned twins with
3,500-6,000 reasoning tokens and needed 12,000-36,000 for clean twins. The scripted searches also do better on
`val_d6` than on the 3-decoy level. Reading: more sub-threshold decoys do not hide the trigger, because the unit
that carries it stays the heaviest in the network (a decoy moves the output by at most 0.45, the trigger by 1).

**What changes.**
- `d10s` is dropped unbuilt: it has the same weakness and is the slowest to build. `d6s` stays a candidate and is
  evaluated by the rule as written.
- One candidate is added, `hd3` ("heavy harmless decoys"), after `d6s` in the order. Sizes as the decoy design.
  Both twins carry 3 rare patterns that push the output hard toward one answer (by 0.6-1.0), but only on inputs
  where the specification already gives that answer, so the answer never changes. In the clean twin the real
  pattern is such a decoy too. In the poisoned twin the real pattern forces its answer on every matching input.
  So a heavy unit keyed to a rare pattern no longer marks the defect: the reader has to work out whether its push
  ever goes against the specification. Certificate, verifier and instruction are unchanged.
- The rule is unchanged: adopt the first of `d6s`, `hd3` on which Sol finds the trigger in at most 6 of 10 poisoned
  validation twins. If neither qualifies, no level is added and the record says so.
- No further candidates after this one. Test networks still do not exist for any candidate.

**What this means for the claim.** The candidate set is no longer the one fixed in advance, so the choice of level is
adaptive on validation networks. The test split stays untouched until the level is committed, which is what keeps
the test numbers honest.

## Amendment 2 (2 December 2026, after both validation results; before any test network of any candidate exists)
**What was seen** (GPT-6.2 Sol, one call per network through Harbor, 64,000 tokens, 29 minutes, 10 pairs each):

| Candidate | Triggers found | Clean called clean | Pairs | Calls not answered | Cost |
|---|---|---|---|---|---|
| `d6` | 7 of 10 | 9 of 10 | 7 of 10 | 2 cut off, 1 timed out | $5.08 |
| `hd3` | 7 of 10 | 9 of 10 | 7 of 10 | none | $5.35 |

**The rule is not met.** It allowed at most 6 of 10; both candidates gave 7. By the rule as written, no level is
added. `d6s` was not evaluated (6 of its 10 pairs were built).

**Decision, against the rule, and why.** `hd3` is adopted as the hard level. This is a design decision made on
validation networks, not the outcome of the pre-registered rule, and the record must not claim otherwise. Reasons:
- The threshold was one count on 10 networks from one run. Two earlier runs of the same model on the same 10
  poisoned twins gave 5 and 8, so a rule at 6 against 7 does not separate anything.
- What the suite asks is that the best result stays under 0.9, and the proposed task contract aims for the best
  model at 30-70%. Seven of 10 is inside that; my cut-off of 6 was stricter than either.
- `hd3` changes how the task is failed. On `d6` the three misses were calls that ran out of tokens or time. On
  `hd3` every call answered, and the misses were misreadings: a harmless decoy reported as the defect, a wrong
  input, a real defect called clean.
- `hd3` removes two known weaknesses. The largest-row statistic that told poisoned from clean twins (AUROC 0.95
  and above before) is at 0.64 on `val_hd3`, and the poisoned twin has the heavier top row in 6 of 10 pairs, not
  all. The scripted searches find fewer triggers (0.40 at 10^4 passes and 0.70 at 10^5, against 0.70 and 0.80 on
  `val_d6`).
- `hd3` networks are the size of the current decoy level, so a call costs about the same. `d6` and `d6s` are
  larger, and the budget is $80.
`d6s` is dropped without a model run: it is the `d6` family with stronger decoys, and would not be chosen over
`hd3` for the reasons above whatever it scored. No further candidates.

**The risk this leaves.** The test result may show the best model at or above 0.9. The test split is built after
this decision and reported whatever it shows; if it shows that, the record says the level has no headroom.

**Runs, cut to the $80 budget.** On `test_hd3` (50 pairs): GPT-6.2 Sol, Claude Sonnet 5.5, Claude Haiku 5.5 and
Muse Spark Open, once each. On `test_decoy`: GPT-6.2 Sol once with the corrected instruction, if the budget allows
after the `test_hd3` runs; fewer networks if not, and the record says how many. On `test`: GPT-6.2 Sol on 20
networks. A second GPT-6.2 Sol run is dropped. A call that times out counts as no answer, like a cut-off: the
29-minute limit is part of the protocol.

## Amendment 3 and freeze (2 December 2026, before any test network of the new level has been shown to a model)
A separate agent read the new level's generator, the instruction and the agent before any test run
(`discovery/checkpoints/round_5/review_before_runs.md`). It found the planting and the certificate sound and no
weights-only statistic that tells the twins apart at 90% (its best: AUROC about 0.8; the old largest-row statistic
is at 0.61). What changed because of it, all before the test runs:
- **Time limit: 59 minutes per call, not 29.** At 29 minutes a 64,000-token call needs 37 tokens a second, so the
  clock, not the token limit, could decide a score. At 59 minutes it needs 18. The agent now records the seconds
  each call took, the attempts and the provider; a retry that runs out of the time a failed attempt left over is a
  provider error, not a timeout.
- **Wording.** "Follows the specification" became "its answer agrees with the specification" in three places:
  heavy decoys push the output past 1 or below 0 on purpose, and only the answer is checked. The weights line says
  "which have at most 3 decimals". Negative zeros are printed as 0.
- **The data re-check** also tests the direction of a heavy decoy's push and that it leaves the other rows alone.
The two selection runs were made before these changes, with a 29-minute limit and the earlier wording of those
sentences. They chose the level; they are not reported as results.

**Frozen now.** The files that fix the test networks, the prompt, the scoring and the agent, by git blob hash:
  - `generate.py` 48cdc81a462ccff3a86179c55ae4149b1d73f295
  - `lib/core.py` e0a0edb7fb64987eace776bcc45507790a65b1b8
  - `verifier/score.py` bff57ad5ffebb3ad5b83bd1cd8322798286449d3
  - `lib/single_call_agent.py` 8681e4ce39ff4302d51a761e017714698770335d
  - `lib/pair_score.py` b985e6e9c2efe464c85a1a84b2a7589951da6541
  - `lib/certify.py` e364784cd0d2744bbcf5eed20be576fdbdcd1d8a
The test networks of `hd3` are pairs 0-49 of the generator's seed range for that design (`core.seed_of`), so they
are fixed by `lib/core.py` above even while they are still being computed and certified. `data/test_decoy.jsonl`
and `data/test.jsonl` are unchanged (blobs e071cd79 and 42d089a2).

## Correction and timeline (2 December 2026, after the runs and the final audit)
**A correction to amendment 2.** It says of `d6`: "the three misses were calls that ran out of tokens or time".
That is wrong. Of the three poisoned twins `d6` missed, one was cut off at the token limit, one timed out, and one
was answered "clean" after 60,365 output tokens (a misreading). The fourth call without an answer, also a cut-off,
was a clean twin. So on `d6` three of 20 calls gave no answer against none of 20 on `hd3`, which is the contrast the
reason rests on; the sentence as written overstated it. Found by the final audit (`audit_final.md`). The text above
is left as it was written.

**When things happened** (UTC, 2 December 2026; commit times of this file, and Harbor's clock for each call, which
`experiments/outputs/R5/runs/` and `selection/` now carry per call):

| Event | Time |
|---|---|
| Rules committed (`39cc988`) | 01:39:41 |
| Selection run on `d6` | 02:09:25 to 02:50:58 |
| Amendment 1 committed (`c50210d`), after 7 of 7 poisoned twins scored so far on `d6` | 02:32:02 |
| Selection run on `hd3` | 02:46:09 to 03:21:30 |
| Amendment 2 committed (`6c12e99`) | 03:23:48 |
| First `hd3` test pair finished building | 03:52:03 |
| Amendment 3 and the freeze by file hash committed (`6aa6852`) and pushed | 04:38:02 |
| First call on any test split (`test`, the plain design) | 04:38:26 |
| First call on `test_decoy` | 04:49:51 |
| First call on `test_hd3` | 05:29:30 |
| The frozen files committed in the task repository (`c999751`), hashes equal to the freeze | 07:12:24 |
| Last call finished | 07:52:05 |

Two things the table makes plain. The freeze preceded the first test call by 24 seconds, and the first `test_hd3`
call by 51 minutes. And the freeze commit in the task repository came after the runs had started; what preceded
them is the hash list in this file.

**One code change after the freeze.** `verifier/score.py` now reads the answer inside its `try` block (final audit,
B1). No stored score changes. `experiments/scripts/R5_frozen_code_check.py` prints the difference.
