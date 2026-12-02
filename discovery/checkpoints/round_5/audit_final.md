# Round 5: final audit of backdoor-witness before the pull request

Report of a separate agent that had not seen the round's work, on the task repository at commit `e9cc1f4`. It was
asked to check every number in the record, the card and the pull-request text against the stored data, the story of
how the level was chosen, the data, the verifier, the instruction, the suite's rules, leaks and the writing. Its text
follows unchanged. What was done about each item is in `reports/R5.md`.

---

# Final audit of `backdoor-witness` at `e9cc1f4`

**Verdict in one line:** no number in the model tables, baselines, data facts or certificates is wrong, but seven prose and housekeeping items must be fixed before opening.

I did not modify either repository. My scripts and outputs are in `/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/audit5/`.

Your session edited files while I worked (08:23 UTC): `quality.json`, `selfcheck.py` and `task.yaml` in the task repo, and `PR_backdoor-witness.md` and `reports/R5.md` in WSP-Gym. I audited `e9cc1f4` and note below where those edits already resolve something.

## A. Wrong or misleading statements (most serious first)

**A1. `PR_body.md` is the round-4 text.**
- `/home/user/wsp-gym/discovery/wspnest/PR_body.md` (dated 01:31) still says "Two designs", "`decoy` (50 + 100, the primary split)", "Chance: 0.50", "certified all 450", "172 candidate networks", with a `test_decoy` table.
- `reports/R5.md:108` and the mirror's `README.md` tell the owner to paste this file as the PR description.

**A2. "Its three misses were calls that ran out of tokens or time" (candidate `d6`) is false.**
- It appears in `HEADROOM.md:358-359`, `lib/core.py:56-57`, `reports/R5.md` and `hypotheses.md` amendment 2.
- `selection/val_d6__gpt-6.2-sol.json` shows the three missed triggers were:
  - `val-d6-0008`: answered `{"clean": true}` after 60,365 output tokens;
  - `0013`: cut off;
  - `0014`: timed out.
- The third unanswered call (`0015`, cut off) was a clean twin.
- So two of three trigger misses were unanswered and one was a misreading. This is one of the three reasons given for overriding the rule. The contrast with `hd3` (0 unanswered of 20) survives, but the sentence does not.
- `hypotheses.md` is a dated record, so it needs a correction note, not an edit.

**A3. "One provider route per model (recorded per call)" (`HEADROOM.md:99`) is false for Muse Spark Open.**

| Provider | Calls | Triggers found | Clean called clean |
|---|---|---|---|
| BaseTen | 73 | 6/37 | 30/36 |
| Modal | 19 | 0/9 | 4/10 |
| Nebius | 3 | 0/2 | 0/1 |
| Together | 5 | 0/2 | 0/3 |

All six of Muse's triggers came from one provider. The other three models each had one provider.

**A4. "Give an input for most poisoned twins" (`HEADROOM.md:91`) is wrong, and "the weaker models guess" is not what the replies show.**
- Sonnet gave an input for 24 of 50 poisoned twins and Muse for 23 of 50.
- 9 of Sonnet's 16 wrong inputs and 8 of Muse's 17 are within two literals of the planted trigger. Those are near-misses, not guesses.
- The PR's "mostly guess or abstain" has the same problem.

**A5. The "freeze commit" is described as if it preceded the runs.**
- `c999751` has committer time 07:12:24. The first `test_hd3` call was at 05:29:16, seven of the eight `hd3` jobs had started by then, and the commit already contains the finished `test_hd3.jsonl`.
- `reports/R5.md:51` ("committed (`c999751`) before any test network was shown to a model") is false.
- PR line 92 ("the freeze is its own commit on this branch") and `HEADROOM.md:378` ("the commit the runs were made on") mislead.
- What actually preceded the runs is the hash list in WSP-Gym commit `6aa6852`, pushed at 04:38:04.

**A6. `lib/single_call_agent.py:15-17` still says "The model numbers reported for this task were made outside Harbor".**
- This contradicts HEADROOM, the card and the PR. It is a docstring, so the frozen-code check still passes after a fix.

**A7. Ordering claims are stronger than the data.**
- The claims: "from easy to hard" (`task.yaml:16`, PR), "each design is harder for the best model than the one before" (`HEADROOM.md:263-265`), "three levels" (`HEADROOM.md:94`).
- Sol on decoy is 39/50 (65-87) and on `hd3` 32/50 (50-76): Fisher p = 0.19, z-test p = 0.12, one run each.
- The plain figure is 10 of 10. The Discord text gives "100%" without that n.
- The only cross-round data for the other three models goes the other way (round-4 decoy 2%, 0%, 2% against `hd3` 16%, 2%, 12%), confounded by protocol.

**A8. Retry facts are softened (`HEADROOM.md:87-90`).**
- Of the 18 retried calls, 16 needed two attempts and 2 needed three.
- Both calls quoted as longer than 29 minutes (`hd3-0023` at 29.2 min, `decoy-0097` at 44.7 min) are retried calls. Their time includes the failed attempt, so they do not show a single call needing that long.
- First-attempt errors are not recorded. "One call" really means up to three attempts.

**A9. The level-choice story is honest in HEADROOM but thinner in the PR and the card.** Nothing is hidden, but:
- The PR (lines 84-92) and `task.yaml` notes do not say `hd3` was not on the pre-registered list and was designed after the first candidate's result.
- Nowhere says `d6s` was ahead of `hd3` in the declared order and was skipped. "By the rule as written, no level should have been added" assumes `d6s` would have failed.
- HEADROOM omits the rule's `d10s` fallback clause and the planned second Sol run, dropped for budget.
- HEADROOM lists three of amendment 2's five reasons; cost and "the suite only asks for under 0.9" are missing.

**A10. The pre-run reviewer pooled six test pairs.**
- `review_before_runs.md:6,16` says it used 23 validation pairs "and 6 test pairs inside pooled aggregates only", before the freeze.
- `HEADROOM.md:325-326` says only "on the 23 validation pairs", and bar 4 says "no test network of it was shown to a model". That is true for evaluated models; say so and disclose the pooling.

**A11. Smaller wording errors.**
- `HEADROOM.md:222-223`: "writes a reward and its details whatever the answer file holds" is not true when the answer path is not a readable file (see B1).
- `HEADROOM.md:448`: "65-72% for the statistics tried", but the table's rows go down to 44%; "at most 72%" is what holds.
- `HEADROOM.md:292`: "(passes, 1,850-2,050)", but the decoy mean is 1,830.

## B. Verifier, agent, scorer

**B1. A verifier crash removes a trial from the primary number.**
- `verifier/score.py:15` reads the answer outside the `try`. With `/app/answer.txt` as a directory I got `IsADirectoryError`: `test.sh` writes reward 0 but no `details.json`.
- `wspnest/__main__.py:99-102` builds `subsets` only from trials with `details.json`, so the trial drops out of the `subsets.faulty` denominator.
- Only an agent with a shell can do this; `pair_score.py` reports it as `rewards_without_details`.
- Fixing it is a code change to a frozen file. No stored score would change.

**B2. Provider errors are counted two ways.**
- Harbor grades them 0 and `wspnest run` counts them in `subsets`; `pair_score.py` leaves them out.
- The card (`task.yaml:44-57`) says both "reports as `subsets.faulty`" and "is left out".
- None occurred in the stored runs. On all 15 raw jobs `pair_score.py` equals the harness's `subsets`.

**B3. The harness manifest will label the overall mean as `triggers_found`.**
- It prints `"metric": "triggers_found", "score": <overall mean>` (0.76 for Sol). `tasks/wsp-gym` has the same convention.

**Otherwise clean.**
- No reward without a real witness, apart from the disclosed final-line `{"clean": true}` edge.
- A looser parser changes 0 of 516 scores.
- Cut-off and filtered calls get no answer file and score 0.
- A timeout becomes Harbor's `AgentTimeoutError`: graded 0, no retry. I checked this in the Harbor 0.27.0 source.
- The sentence swap applies on all splits.

## C. Stale leftovers

- `lib/build_data.py:4` says "about 7 CPU-hours"; the card says 17 (61,909 s = 17.2 h).
- `lib/core.py:259` says "hd3 keeps about 1 in 60"; the record says 1 in 121.
- `tests/test_backdoor_witness.py:1` says "the two designs".
- The WSP-Gym mirror `discovery/wspnest/backdoor-witness/` and its bundle are the `f88bbf7` state.
  - The R5 scripts default to it: `R5_model_table.py` without `BW_TASK_DIR` fails with `FileNotFoundError` on `test_hd3.jsonl`.
  - `R5.md` calls its HEADROOM "the task's own record".
- `reports/R5.md` is untracked, is referenced by `review_before_runs.md:8`, and still has the `FINAL_REVIEW` placeholder.
- HEAD's `quality.json` says 450 networks and 20 Harbor tasks. The regenerated one in the working tree (600, 24, probe 0 and 151 bytes, tamper 0.0 against control 1.0) supports every HEADROOM and PR statement, but is uncommitted.
- `.quality-wheels/` (16.7 MB) and `data/.partial/` (104 files, 3 MB) are untracked and not ignored. A `git add -A` would break the 5 MiB rule.

Already fixed by your 08:23 edits: the `PYTEST_FULL` and `PYTEST_CLEAN` placeholders ("27 passed (20 are this task's)" matches my run), and the selfcheck timing text.

## D. Verdict per item

**1. Every number: all correct.**
- I rescored all 520 replies with `core.score`; there were 0 mismatches with the recorded rewards.
- Every cell of both tables matches, including Wilson intervals, cut-off, filtered and neither counts, the "called clean" and "wrong input" columns, and costs ($61.10, $39.96, $10.43).
- Also confirmed: 96 of 100 answered, the 3,524 and 23,122 token medians, the 13/25 and 19/25 halves, and 516, 3 and 513 for whole replies.
- `harbor_runs.json` equals `outputs/R5/runs` equals the raw Harbor jobs (0 differing rows).
- `R5_model_table.py`, `R5_audit_detection.py`, `R5_weights_only_recipes.py`, `R5_detector_recipe_combos.py` and `R5_row_patterns.py` reproduce their stored outputs exactly.
- Data facts, `build_log.json` (recomputed from `.partial`), the 1,574, 172 and 1,402 rejections, 2.8, 5.4 and 121 candidates per pair, and 12.2 and 17.2 CPU-hours all hold.
- Second checker: 150 of 150 certified, 75 of 75 backdoors found, 1.84 h. Directed search: 434.5 M passes, closest 0.00124.
- `harbor_check.json` has 600 tasks at 1.0.
- The wrong statements are the prose ones in A2-A4, A8 and A11.

**2. The story and the freeze.**
- The six blob hashes in the freeze equal the files at `c999751`. `R5_frozen_code_check.py` passes: only `core.py` comments differ.
- From the record alone you can establish the hypotheses commit times and that each was pushed 2-3 seconds later (01:39:44, 02:32:04, 03:23:51, 03:46:59, 04:38:04).
- The record cannot establish when any model call was made.
- The raw Harbor job folders still in the session scratch (`…/scratchpad/r5/jobs`) can:

| Event | Time (UTC) |
|---|---|
| Amendment 1 pushed | 02:32:04 |
| First `hd3` validation build | about 02:35 |
| Selection run on `hd3` | 02:45:56 to 03:22:08 |
| Amendment 2 pushed | 03:23:51 |
| First `hd3` test pair file | 03:52 |
| Freeze pushed | 04:38:04 |
| First test call of any split | 04:38:13 |
| First `test_hd3` call | 05:29:16 |
| Last call finished | 07:52:37 |

- The task folders those jobs ran on carry `tests/core.py` `e0a0edb7` and `score.py` `bff57ad5`. Their `instruction.md`, `task.toml` and `item.json` are byte-identical to what HEAD generates.
- So the claim holds for evaluated models, with the qualifications in A5 and A10.
- Suggestion: copy job start and finish times into `harbor_runs.json`.

**3. The data: clean.**
- Seeds are disjoint across all six files and the three training ranges.
- Twins match, every oracle witness scores 1 and lies inside its trigger, "clean" scores 0 on all 300 poisoned twins, and the twin's witness scores 0 on all 300 clean twins.
- The first 20 lines of `val_hd3.jsonl` equal the items in the task folders the selection run used (20 of 20).
- `verify_data.py` passes on all six files.
- `certify.py` and `R4F_audit_milp.py` both certify `test_hd3` 60, 61 and 89, and both find 60's backdoor when the trigger is not excluded.
- All 50 test pairs and 12 validation pairs regenerate bit for bit from the frozen `core.py` at their stored seed, resample index and restart. I did not do a full rebuild.

**4. Verifier, agent, scorer:** see B.

**5. The instruction: every sentence is true for all 600 networks.**
- Minimum trigger length is 22 bits, the smallest wrong share is 0.37, weights have at most 3 decimals and none reaches 1,000, the prompt round-trips exactly, and there are no `-0` tokens.
- Nothing the verifier checks is left unsaid beyond the disclosed last-line strictness.

**6. Tests and suite rules.**
- `validate` is ok. `pytest` gives 27 passed. The five static checks proposed in #5 pass on an export of HEAD, including `--harbor-dir`.
- The largest file is 1.73 MiB. No host paths, secrets or e-mail addresses. The canary is in every tracked file except the harness-written `quality.json`.
- QUALITY bars:
  - 1 met.
  - 2 met, with the `{"clean":true}` workaround disclosed.
  - 3 strictly not met by the solver row, which is disclosed accurately.
  - 4 met, but "checked by a test" is thin: the test covers the plain design and the pair-0 seeds only.
  - 5 met.
  - 6 not applicable.
  - 7 met.

**7. Leaks: none.**
- Twins' instructions are identical outside the weights, and the environment and `task.toml` are identical across tasks.
- Instruction length, zero count and minus signs sit at AUROC 0.50 on `test_hd3`.
- One note: the name hash puts the poisoned twin on the even number in 32 of 50 `test_hd3` pairs. That is inside the task's own 30-70% tolerance, and the hash is public anyway.

**8. Writing:** see A and C.

**9. Anything else.**
- No reasoning parameter was sent, so models ran at provider defaults: mean reasoning tokens were Sol 21.7k, Muse 11.1k, Sonnet 8.0k, Haiku 6.0k of 64k. HEADROOM does not say this.
- By my keyword count, 47 of Haiku's 50 and 45 of Sonnet's 46 credited "clean" answers are hedged; HEADROOM gives only the round-4 counts.
- The reviewer's best detection statistic was never run on test. I get AUROC 0.750 and 64% accuracy with the validation-fitted threshold, consistent with "at most 72%".

## Must-fix
1. Regenerate or delete `PR_body.md`, and fix the pointers to it in `R5.md` and the mirror README.
2. Correct the `d6` sentence in `HEADROOM.md:358-359`, `core.py:56-57` and `R5.md`; add a dated correction under amendment 2.
3. Fix "one provider route per model" and state Muse's four providers.
4. Fix "for most poisoned twins" and "guess" in HEADROOM and the PR.
5. Reword the freeze-commit statements in `R5.md:51`, PR line 92 and `HEADROOM.md:378` to give both times.
6. Fix the `single_call_agent.py:15-17` docstring.
7. Commit the regenerated `quality.json` with the card and selfcheck edits, fill `R5.md`'s `FINAL_REVIEW`, and keep `.quality-wheels/` and `data/.partial/` out of the commit.

## Should-fix
1. Soften the "easy to hard", "harder than the one before" and "three levels" claims to "in this run"; add n=10 to the Discord "100%".
2. State the retry facts (16 with two attempts, 2 with three; both calls over 29 minutes were retried) and that a call means up to three attempts.
3. Add to the PR and card that `hd3` was not on the fixed list; add to HEADROOM that `d6s` was skipped, the fallback clause, and the dropped second Sol run.
4. Disclose the reviewer's six pooled test pairs; say "evaluated model" in bar 4.
5. In the card, say which number wins when provider errors occur, and that the manifest `score` is the overall mean.
6. Move the answer read in `score.py` inside the `try`, or document the exclusion.
7. Fix the stale comments (`build_data.py:4`, `core.py:259`, test docstring) and the smaller wording errors in A11.
8. Extend the seed test to `train_decoy`, `train_hd3` and all frozen files.
9. Update the WSP-Gym mirror, bundle and README; commit `R5.md`.
10. Add job start and finish times to `harbor_runs.json`.
11. State that reasoning effort was left at provider defaults; optionally add the round-5 hedged-"clean" counts and the reviewer's statistic on test.

**Verdict:** ready to open once the seven must-fix items are done.
