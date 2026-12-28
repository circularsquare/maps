# T-8061 plan

**Call made mid-build, 12-28 06:00 (orchestrator, to t8061):** Neon's review: PASS, no findings. Finish: (1) show that t8061_removed_line_has_no_phases_while_owed fails with the svc_any condition taken out (put it back after), and say so in the note; (2) node trainworld/checks/t4153-net.mjs 1 12 asia --self-test=speeds, and once without the self-test; (3) agent_cargo.py wasm, edit-work.mjs typical once; (4) gates, rebase over master (agent-tree.mjs rebase t8061), send the hash. The two full suites run in the cloud, so no test --full. End with Fate: done.

