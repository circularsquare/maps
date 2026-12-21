# T-7294 plan

**Call made mid-build, 12-20 18:59 (orchestrator, to t7294):** FYI from the orchestrator, no action now: held tree t7286 (lands before you) adds one line each in net/store.rs new, wasm/copy.rs paste and wasm/saves.rs load. Keep your edits in those functions to what the plan needs; you rebase onto master after t7289 and t7286 land.

**Call made mid-build, 12-20 19:16 (orchestrator, to t7294):** Review findings (Opus, FAIL): C:/Users/anita/projects/maps/artifacts/trainworld/review/t7294-review.md. Fix them: tests and the frontier tool must stop assuming plane (0,0) is the city origin (bus, street-speed tests and frontier buses' street speeds), and load must convert with the same conversion the game uses for saves (one owner, save::convert_frame's), not a second in-memory one; put back any test you skipped. Then run your full tests (agent_cargo.py test --full), npm run check, gates.mjs --change delete, and report. As always: ask before changing any test's expected result, loosening a check or changing a rule.

