# T-7299 plan

**Call made mid-build, 12-20 20:26 (orchestrator, to t7299):** Review PASS (Neon, artifacts/trainworld/review/t7299-review.md): nothing to fix. Run agent_cargo.py test --full, npm run check, node trainworld/checks/held-saves.mjs, gates.mjs, write your notes and changelog item (the new-game fleets fix is player-visible), and report.

**Call made mid-build, 12-20 20:29 (orchestrator, answering t7299's question 1):** Yes, that's sufficient: one NYC openGame probe (save with spare buses and boats, then a new game, Money shows zero of every fleet), on your own Vite. Held saves run at landing. Question: "T-7299 plan names boot-smoke.mjs which does not exist, and smoke.mjs says master only. I propose using one NYC openGame probe to verify boot and a current save with spare buses and boats followed by a new game in Money, plus landing held saves as requested. Is that sufficient or do you want another boot check?"

**Call made mid-build, 12-21 13:14 (orchestrator, to t7299b):** Review passed: artifacts/trainworld/review/t7299b-opus-review-1309.md. Finding 1 is small and may wait; leave it and name it in your report. For the game run: the Money tab has no monorail row and debugCash only gives fleets that running lines need, so use a save with fleetMonorail and every other fleet written into its header, open it, read the counts back from an exported header, then start an empty new game and read zero for all nine. Then finish: full Rust suite, WASM, typecheck, held saves, notes, gates. The cores are busy, so expect waits.

