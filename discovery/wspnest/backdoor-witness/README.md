Mirror of the WSPNest task `backdoor-witness` (an original task for github.com/WSPNest/wspnest:
`tasks/backdoor-witness/`, plus `tests/test_backdoor_witness.py`, kept here in `tests/`). It is here so the work is on
GitHub alongside the scripts and model runs behind it.

- Start with `HEADROOM.md`: the design record, the score and its maximum, every baseline, the model runs, the runs
  through Harbor, the standing against each quality bar and the limits. `task.yaml` is the task card.
- The branch is `task/backdoor-witness` on the fork `emeraldant/wspnest`, five commits on top of `main` of
  WSPNest/wspnest (83de9e8), ending at `c94965d`. `../backdoor-witness.bundle` holds the same commits. To restore
  them inside a clone of that repository:
  `git fetch <path>/backdoor-witness.bundle task/backdoor-witness:task/backdoor-witness`.
- `../PR_backdoor-witness.md` is the pull-request description (its first line is the title); `../PR_body.md` is the
  same text without the title line, one line per paragraph, for pasting into GitHub.
  `../discord_task_proposal.md` is the message for the WSPNest Discord.
- Reports: `discovery/reports/R5.md` (the last round: the third design, the runs through Harbor, what the reviews
  found) and `R4F.md` (the round before). Rules written before each round's numbers: `discovery/checkpoints/round_4/`
  and `round_5/hypotheses.md`.
- Five independent reviews: `discovery/checkpoints/round_4/audit_report.md`, `audit_report_2.md` and
  `audit_report_3.md`; `discovery/checkpoints/round_5/review_before_runs.md` (before the test runs of the third
  design) and `audit_final.md` (the finished task). `R4F.md` and `R5.md` list what was done about each finding.

The test file expects the WSPNest layout (`tasks/backdoor-witness/` next to `tests/`); it runs in a WSPNest checkout,
not from this mirror. The supporting scripts in `discovery/experiments/scripts/` read the task from this mirror by
default (`BW_TASK_DIR` points them elsewhere).
