Mirror of the WSPNest task `backdoor-witness` (an original task for github.com/WSPNest/wspnest:
`tasks/backdoor-witness/`, plus `tests/test_backdoor_witness.py`, kept here in `tests/`). It is here so the work is on
GitHub alongside the scripts and model runs behind it.

- Start with `HEADROOM.md`: the design record, the score and its maximum, every baseline, the model runs, the runs
  through Harbor, the standing against each quality bar and the limits. `task.yaml` is the task card.
- The commit is `f88bbf7` on the fork `emeraldant/wspnest`, branch `task/backdoor-witness`, made on top of `main` of
  WSPNest/wspnest (83de9e8). `../backdoor-witness.bundle` is the same commit. To restore it inside a clone of that
  repository: `git fetch <path>/backdoor-witness.bundle task/backdoor-witness:task/backdoor-witness`.
- `../PR_backdoor-witness.md` is the pull-request description (its first line is the title); `../PR_body.md` is the
  same text without the title line, for pasting into GitHub.
  `../discord_task_proposal.md` is the message for the WSPNest Discord.
- Final report: `discovery/reports/R4F.md`. Pre-registered criteria: `discovery/checkpoints/round_4/`.
- The task was audited by a separate agent after it was first finished. Its brief and report are
  `discovery/checkpoints/round_4/audit_brief.md` and `audit_report.md`; its checks are
  `discovery/experiments/scripts/R4F_audit_*.py`. A second reviewer then checked the fixes (`audit_brief_2.md`,
  `audit_report_2.md`). `R4F.md` lists what was done about each finding of both.

The test file expects the WSPNest layout (`tasks/backdoor-witness/` next to `tests/`); it runs in a WSPNest checkout,
not from this mirror. The supporting scripts in `discovery/experiments/scripts/` read the task from this mirror by
default (`BW_TASK_DIR` points them elsewhere).
