Message for the WSPNest Discord, #task-proposals (paste everything below the first blank line as is).

**Task proposal: backdoor-witness**

Hi everyone! I opened a task based on the "implant audit" idea from #ideation-and-brainstorming. The agent reads the weights of a small ReLU network and either gives an input where it breaks its spec (a backdoor trigger) or says it's clean. Unlike the other tasks, the model gets one call with no tools, since with code an exact solver finds every trigger. All networks are certified exactly, so the verifier is just a forward pass.

On the primary split (50 backdoored + 50 clean networks, through Harbor): GPT-6.2 Sol finds 64% of triggers, Sonnet 5.5 16%, Muse Spark Open 12%, Haiku 5.5 2%. `wspnest check` passes with Harbor.

PR: https://github.com/WSPNest/wspnest/pull/15

@Atharva Naik two questions are in the PR: is a no-tools task OK on the frontier track given that code solves it, and is a single-call agent fine (I can move it into `wspnest/agents/`)? No rush with NeurIPS. Thanks!
