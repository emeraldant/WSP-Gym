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
