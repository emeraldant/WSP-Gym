Message for the WSPNest Discord, #task-proposals (paste as is; Discord renders the markdown). Replace <PR link> once
the pull request is open on WSPNest/wspnest. It is written for a draft pull request; if you open a normal one, delete
the word "draft" and the sentence that begins "It's a draft".

**Task proposal: backdoor-witness (find a backdoor's trigger from a small network's weights)**

Hi everyone! This is the CPU-only version of the "implant audit" idea I posted in #ideation-and-brainstorming, now opened as a draft PR on the new repo: <PR link>

The agent gets the weights of a small ReLU network (about 800 to 2,100 weights) as text, plus one line saying what the network should compute. Half the networks carry a rare backdoor (wrong on fewer than 1 in 4 million inputs); the other half are matched clean twins. The agent answers with an input that makes the network break its spec, or says it is clean. One model call, no tools.

The verifier is a forward pass, so there is no judge. All 450 val/test networks are certified by a mixed-integer check over every input, and again by a second, independently written one. The reference solution scores 1.0 on all 450 tasks under Harbor.

Results on the hard split (100 networks): random witness 0.00, always "clean" 0.50, GPT-6.2 Sol 0.85 (finds 84% of triggers). Sonnet 5.5, Haiku 5.5 and Muse Spark Open find 0-2%. Those are single API calls outside Harbor; the PR also ships a single-call Harbor agent, with small pilots through Harbor (Sol 6 of 6, Haiku 10 of 20).

`wspnest check` passes with Harbor in the loop (oracle twice, nop, and an agent that tampers with its container).

One thing that may be useful for other tasks: when my verifier ran in the agent's container, an "agent" that planted a `sitecustomize.py` writing the reward scored 1.0 without answering. Moving the verifier to a separate container, as @irvingcui's tasks do, fixed it. Harbor 0.27 has a lint rule for this (`harbor lint`, rule `shared-verifier`).

It's a draft because I'd like a maintainer's view on two things before asking for review:
1. Headroom. With code the task is solved: an exact solver gets 1.0 and a simple search 0.91, and both are on the card. So read strictly the 0.9 bar is not met. Without code, the best model is at 0.85 and no heuristic beats always answering "clean". Is that acceptable for a task defined as one call with no tools?
2. The agent. @Atharva Naik you mentioned standardising it. This task uses the same regime as the `direct` variant of the WSP-Gym adapter (one model call, no tool calls). Is a single-call agent acceptable for that? I can move mine into `wspnest/agents/` so both tasks share it.
