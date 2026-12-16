# T-6674 plan

**Call made mid-build, 12-16 02:26 (orchestrator, to t6674):** Neon review PASS (artifacts/trainworld/gemini/t6674-review.md). Now run agent_cargo.py test for your modules, the full suite once (agent_cargo.py test --full), agent_cargo.py wasm, node trainworld/checks/held-saves.mjs --new <your tree WASM directory>, gates, and report. A failing test: fix your own code; ask before you change any expected result.

