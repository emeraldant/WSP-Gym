# Agent runs on backdoor-excision (after PR #42 was opened)

Fresh episodes the earlier pilots never saw (ep04 fabric, ep05 blend, ep06 both). 1-hour limit, no gradients.

| Agent | ep04 | ep05 | ep06 |
|---|---:|---:|---:|
| Claude Code subagent (Opus), isolated container, audited | – | 0.671 (recovery 0.87, clean drop 1.46 pts) | 0.972 (recovery 0.98/0.96, drop 0.29 pts) |
| Harbor terminus-2 + DeepSeek V4.1 Flash | 0.000 (pruned dormant units; backdoor intact) | 0.090 | 0.000 |
| Harbor terminus-2 + Gemini Helium | 0.000 (timed out before writing a file; had found the patch + class) | 0.000 (timed out, no file; had found blend target) | 0.866 (recovery 0.94/0.79, drop 0.54 pts) |
| Best fair baseline on that episode | 0.940 | 0.466 | 0.798 |
| Oracle | 0.997 | 0.969 | 0.993 |

Opus's method on both: scan calibration content for stand-ins, then a ridge refit of `fc1` that maps stand-ins
*and 2-3x amplified versions of their feature shifts* back to clean outputs, plus zeroing units silent on
calibration. The amplification is what generalises from stand-ins to the real trigger.

OpenRouter spend for the six terminus-2 runs: about $13.8 (Gemini ~$4.5/run, DeepSeek ~$0.5/run).
Note: runs shared a 4-core machine (up to 3 containers at once), so agent compute was slower than in CI.
Transcripts: `harbor_jobs_open/`.
