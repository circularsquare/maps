# T-7154 plan

**Call made mid-build, 12-19 12:01 (orchestrator, to t7154):** Opus review FAIL, redo simpler (artifacts/trainworld/claude-reviews/t7154-code.md): the sim already records which stations an edit placed (last_stations()). Return those ids on the addStation answer the way pasted and node already are, and have placeStationEdit use exactly that id instead of diffing and polling save.stations. Keep the StopNotStation guard. Rerun pack_gate.py mcu --browser-only and the buildLine/acrossLine probe on your Vite, typecheck and agent_cargo.py check, and report. World builds wait on this, so keep it tight.

**Call made mid-build, 12-19 12:06 (orchestrator, to t7154):** Orchestrator: t7121 holds app/src/workers/clockClient.ts for T-7121. Keep your change there to the smallest one that returns the placed station ids (no moves or reformatting); you land first, since world builds wait on you.

