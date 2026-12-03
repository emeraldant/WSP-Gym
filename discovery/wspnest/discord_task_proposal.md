Message for the WSPNest Discord, #task-proposals (paste everything below the first blank line as is).

**Task proposal: backdoor-witness**

Hi everyone! I opened a task based on the "implant audit" idea from #ideation-and-brainstorming. The agent reads the weights of a small ReLU network and either gives an input where it breaks its spec (a backdoor trigger) or says it's clean. It uses the same setup as the `direct` variant of the WSP-Gym adapter: one model call, no tools. All networks are certified exactly, so the verifier is just a forward pass.

On the primary split (50 backdoored + 50 clean networks, through Harbor): GPT-6.2 Sol finds 64% of triggers, Sonnet 5.5 16%, Muse Spark Open 12%, Haiku 5.5 2%. `wspnest check` passes with Harbor.

PR: https://github.com/WSPNest/wspnest/pull/15

@Atharva Naik one question: unlike WSP-Gym there's no `agent` variant, because with code an exact solver finds every trigger. Is a direct-only task OK? The PR also ships a single-call Harbor agent, which I can move into `wspnest/agents/` so the WSP-Gym direct variant can use it too. No rush with NeurIPS. Thanks!
