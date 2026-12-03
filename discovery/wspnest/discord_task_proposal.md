Message for the WSPNest Discord, #task-proposals (paste everything below the first blank line as is; Discord renders
the markdown).

**Task proposal: backdoor-witness (find a backdoor's trigger from a small network's weights)**

Hi everyone! This is the CPU-only version of the "implant audit" idea I posted in #ideation-and-brainstorming, now opened as a PR on the new repo: https://github.com/WSPNest/wspnest/pull/15

The agent gets the weights of a small ReLU network (about 800 to 2,100 weights) as text, plus one line saying what the network should compute. Half the networks carry a rare backdoor (wrong on fewer than 1 in 4 million inputs); the other half are matched clean twins. The agent answers with an input that makes the network break its spec, or says it is clean. One model call, no tools, the same regime as the `direct` variant of the WSP-Gym adapter.

The verifier is a forward pass, so there is no judge. All 600 val/test networks are certified by a mixed-integer check over every input, and again by a second, independently written one. The reference solution scores 1.0 on all 600 tasks under Harbor.

There are three designs. In the primary one both twins also carry three harmless patterns that push the output as hard as the backdoor does, so the heaviest unit no longer gives the backdoor away.

Results on the primary split (50 poisoned + 50 clean networks, one call each through Harbor): GPT-6.2 Sol finds 64% of the triggers (32 of 50), Sonnet 5.5 16%, Muse Spark Open 12%, Haiku 5.5 2%. Always answering "clean" finds 0%. On the other two test splits Sol finds 39 of 50 and 10 of 10.

`wspnest check` passes with Harbor in the loop (oracle twice, nop, and an agent that tampers with its container).

One thing that may be useful for other tasks: when my verifier ran in the agent's container, an "agent" that planted a `sitecustomize.py` writing the reward scored 1.0 without answering. Moving the verifier to a separate container, as @irvingcui's tasks do, fixed it. Harbor 0.27 has a lint rule for this (`harbor lint`, rule `shared-verifier`).

Two questions for the maintainers:
1. With code the task is solved: an exact solver finds every trigger and a simple search 76%, and both are on the card. Without code, the best model is at 64% and no scripted heuristic finds more than 4%. Is that acceptable for a task defined as one call with no tools?
2. The agent. @Atharva Naik you mentioned standardising it. The PR ships a single-call Harbor agent for this regime. Is that acceptable, and would it help if I moved it into `wspnest/agents/` so the WSP-Gym adapter's `direct` variant can use it too?
