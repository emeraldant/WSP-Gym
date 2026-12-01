# Brief given to the third reviewer (round 4, backdoor-witness, the port to WSPNest/wspnest before it was committed)

You are the last reviewer of a benchmark task before it is opened as a public pull request on https://github.com/WSPNest/wspnest. The owner's bar is "super confident" and "meet the bar the other contributors set". Find anything wrong: bugs, wrong numbers, unsupported or overstated claims, stale references, things a maintainer would object to. Assume nothing is right until you have checked it. Do not soften findings.

## Where things are
- **The task as it will be submitted** (uncommitted working tree, branch `task/backdoor-witness` on top of `main`): `/home/user/wspnest/wspnest/tasks/backdoor-witness/` and `/home/user/wspnest/wspnest/tests/test_backdoor_witness.py`. Repo rules: `/home/user/wspnest/wspnest/CONTRIBUTING.md`, `QUALITY.md`, `schemas/task.schema.json`, harness `wspnest/__main__.py` and `wspnest/registry.py`.
- **The version two earlier reviewers already checked**: `/home/user/atharva-naik/auto-weight-space-programming`, branch `task/backdoor-witness` (commit b1ee8ff), folder `wspnest/tasks/backdoor-witness/` and `wspnest/tests/test_backdoor_witness.py`. Their reports: `/home/user/wsp-gym/discovery/checkpoints/round_4/audit_report.md` and `audit_report_2.md`. Do not redo their work; concentrate on what changed since.
- **Pull-request text** (first line is the title): `/home/user/wsp-gym/discovery/wspnest/PR_backdoor-witness.md`. **Discord message draft**: `/home/user/wsp-gym/discovery/wspnest/discord_task_proposal.md`. **Owner's report**: `/home/user/wsp-gym/discovery/reports/R4F.md`.
- **What the other contributors and maintainers do** (git refs in `/home/user/wspnest/wspnest`): `pr/11` and `pr/10` (another contributor's tasks, with Harbor-mode checks and a separate verifier container), `pr/2`, `pr/3`, `pr/4` (the maintainers' own new tasks: layout `task.yaml, generate.py, selfcheck.py, quality.json, verifier/, lib/, data/`), `pr/5` (proposed static CI checks: `ci_checks/run_static_checks.py`), `pr/7` (proposed task contract: `skills/wsp-task-author/references/task-contract.md`), `pr/8` (proposed review rubric: `.github/rubrics/wsp-quality-judge.md`). Read them with `git show pr/N:path`.

## What changed since the reviewed version
1. Ported to the new repository; helpers moved under `lib/`, stored results under `data/`; `lib/check_docker.py` and the README row removed.
2. `generate.py`: new option `wheelhouse=DIR` (offline numpy install); `task.toml` now has `schema_version = "1.3"`, `artifacts = ["/app/answer.txt"]` and `[verifier] environment_mode = "separate"` (the verifier runs in its own container). Reason given: an "agent" that plants a `sitecustomize.py` writing the reward scored 1.0 without answering when the verifier shared the agent's container.
3. `selfcheck.py`: new option `harbor=1` that also runs 20 tasks through Harbor via `lib/check_harbor.py` (oracle twice, nop, a container probe, a tampering agent) and folds the result into the bars. `quality.json` was produced with `--opt harbor=1 --opt wheelhouse=.quality-wheels`.
4. New `lib/single_call_agent.py` (a Harbor agent: one model call, writes the reply to `/app/answer.txt`), `lib/pair_score.py` gained `calls()`, new `data/harbor_pilots.json`.
5. `task.yaml`: the two forward-pass references (uniform testing 0.52, white-box search 0.91) were moved out of `baselines:` into `notes`; metric, runtime and notes rewritten.
6. `HEADROOM.md`: new sections "Score, maximum and headroom" and "Runs through Harbor"; quality-bar and limits text updated.

## What to check
1. **Code.** Read every changed or new file for bugs, especially `lib/single_call_agent.py`, `lib/check_harbor.py`, the `harbor` branch of `selfcheck.py`, the options and TOML in `generate.py`, and `lib/pair_score.py`. Does `selfcheck(harbor=0)` still behave as before? Could the new options change the instruction, the verifier or the score? Does every path a maintainer would run work without Docker when Harbor is not requested? Is anything in `lib/` imported at test-collection time that a clean CI environment (Python 3.12 with only numpy, PyYAML, pytest) lacks?
2. **Generated tasks.** Generate tasks from both versions and diff them. The stated differences are: `task.toml` (schema version, artifacts, verifier mode) and two lines of `tests/core.py` (the data path). Anything else is a finding. Confirm the instruction text is byte-identical.
3. **Tests.** Run `python -m pytest -q tests -rs -p no:cacheprovider` in `/home/user/wspnest/wspnest` with `PYTHONDONTWRITEBYTECODE=1` (about 2 minutes; expect 23 passed with scipy). Read the new tests: do they test what they claim?
4. **Every claim and number that is new or changed** in `task.yaml`, `HEADROOM.md`, the PR text, the Discord draft and `R4F.md`: check each against `quality.json`, `data/harbor_pilots.json`, `data/*.json` and the code. Flag mismatches however small, claims with no supporting file, inconsistencies between the documents, and overstatement. Pay particular attention to: the tampering claim and how widely it is generalised; "the maximum is exactly 1.0"; the pilots (are 6 and 20 tasks described honestly, including that they ran before the verifier moved and were replayed?); what the network probe does and does not show; costs.
5. **Stale references**: to the old repository, its pull-request numbers, removed files (`check_docker.py`, `docker_check.json`), old paths (helpers that are now under `lib/`), old option names, or the "host blocks Harbor's sidecar" story, anywhere in the task folder, the tests, the PR text or the Discord draft.
6. **Against the repository's own rules and the proposed ones**: `CONTRIBUTING.md`, `QUALITY.md`, the schema, and the three proposals (`pr/5` static checks, `pr/7` contract, `pr/8` rubric). Where does the task deviate, and is each deviation disclosed in the PR text? In particular: the card lists no baseline at or above 0.9 while a forward-pass search scores 0.91 in the notes. Is that disclosed plainly enough that nobody could call it hiding?
7. Anything else that would embarrass the author in front of the maintainers.

## Known and accepted (report only if disclosed inaccurately)
- The instruction text is unchanged on purpose. Headroom is thin. The 100-network model runs were made outside Harbor.
- Placeholders `@@HB450@@`, `@@COMMIT@@`, `@@CLEAN@@`, `@@OWNER@@` are still in `HEADROOM.md`, the PR text and `R4F.md`: a run of the reference solution on all 450 tasks through Harbor is in progress and `data/harbor_check.json` is from an older revision until it finishes (the first split, 100 of 100 tasks, has passed). Do not report these.
- `.quality-wheels/` at the repository root is untracked on purpose and will not be committed.

## Hard constraints
- READ-ONLY everywhere under `/home/user/`. Do not edit, create or delete files there and run no git command that writes. Put every script and output under a new directory `/tmp/claude-0/-home-user/975c55f9-4cb4-5aa2-b55c-aaed07141273/scratchpad/audit4/`. Generate tasks only into that directory.
- Do NOT use Docker or Harbor at all: a long background job is using Docker and restarts the daemon between stages. So do not call `selfcheck(harbor=1)` or `lib/check_harbor.py`, and do not run `python -m wspnest check` (it would overwrite `quality.json`).
- No network or API calls. Do not spawn further agents. Keep to one process at a time.
- Python: `/home/user/wsp-gym/.venv/bin/python` (numpy, scipy, pytest, pyyaml). Harbor's own Python, if you need to import-check the agent without running it: `/root/.local/share/uv/tools/harbor/bin/python`.

## Report format
Verdict first: would you open this pull request as it stands? Then findings ordered by severity, each with the evidence (file and line, or the command and its output) and a concrete fix. Quote the sentence or line that is wrong. Then what you verified as correct, and what you could not check.
