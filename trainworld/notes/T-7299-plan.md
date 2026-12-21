# T-7299 plan

**Call made mid-build, 12-20 20:26 (orchestrator, to t7299):** Review PASS (Neon, artifacts/trainworld/review/t7299-review.md): nothing to fix. Run agent_cargo.py test --full, npm run check, node trainworld/checks/held-saves.mjs, gates.mjs, write your notes and changelog item (the new-game fleets fix is player-visible), and report.

**Call made mid-build, 12-20 20:29 (orchestrator, answering t7299's question 1):** Yes, that's sufficient: one NYC openGame probe (save with spare buses and boats, then a new game, Money shows zero of every fleet), on your own Vite. Held saves run at landing. Question: "T-7299 plan names boot-smoke.mjs which does not exist, and smoke.mjs says master only. I propose using one NYC openGame probe to verify boot and a current save with spare buses and boats followed by a new game in Money, plus landing held saves as requested. Is that sufficient or do you want another boot check?"

