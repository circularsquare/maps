# T-6702 plan

**Call made mid-build, 12-16 12:58 (orchestrator, to t6702):** Note: your task is landing 9b of notes/T-6564-plan.md (T-6702), not 9a1 or 9a2: if your brief lists files from the plan's 'Production files (9a1)' or '(9a2)' blocks, ignore those. 9b's scope is its own section plus the port-count audit list (net/conns.rs, ends.rs, loops.rs, capacity.rs, invariants.rs, net/stations.rs, net/validate.rs, pair_walk.rs, passing.rs, perdir.rs and the rest named there). net/validate.rs and perdir.rs are also being changed by T-6705's tree: touch only the port-count lines there.

**Call made mid-build, 12-16 13:03 (orchestrator, to t6702):** From the orchestrator: tree t6705b (T-6705) also changes sim/src/track/service/build.rs build_run. You keep it and land first; T-6705 rebases onto yours after. Keep your build_run change to what landing 9b needs.

**Call made mid-build, 12-16 13:08 (orchestrator, to t6702):** From the orchestrator: the same holds for sim/src/track/net/validate.rs turn_end, which t6705b also changes: you keep it and land first; T-6705 rebases onto yours.

**Call made mid-build, 12-16 13:20 (orchestrator, to t6702):** From the orchestrator: same for net/stations.rs anchor_of, and for any other function t6705b (T-6705) also changes: you keep it and land first; T-6705 rebases onto yours.

**Call made mid-build, 12-16 13:37 (orchestrator, to t6702):** Review findings (Neon, no plan changes): artifacts/trainworld/gemini/t6702-review.md, 4 findings (built_ports leaking blueprint-node edits into touch.built_nodes; missed port readers in wasm/rebuild.rs; Join::Loose on a virtual host end in wasm/route.rs end_target_offs; half-switched ports_at/node_ends callers in wasm/stations.rs and net/conns.rs). Check each against the code and fix the real ones; say in your report which you judged not real and why. Then the full Rust suite (agent_cargo.py test --full) and check, and report. General rule: fix your own code and carry on; stop and ask with question.py before you change a test's expected result, loosen or skip a check, or change a rule.

