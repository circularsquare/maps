# T-7430: a copied line keeps its schedule periods

**Call made mid-build, 12-22 05:55 (orchestrator, to t7430):** Good: a clear cause, a failing test first, and the side effect named. One change before review: a pasted line whose periods and hours equal the receiving save's own must follow that save (no own number), or a line copied within one save stops following its period switch. Only a line that differs carries its own. The clip still carries the numbers; the paste into the real network decides. Test: 3 into 3 and 5 into 5 follow the save, and still do after the save's periods are switched; 5 into 3 keeps its own. The call is in notes/T-7430-plan.md on master. Then the full Rust suite, gates --change fix, WASM, and your changelog item as proposed. Don't build the exact departures part. Report 'Code written' for the review.

**Call made mid-build, 12-22 06:19 (orchestrator, to t7430):** Review passed (C:\Users\anita\projects\maps\artifacts\trainworld\review\t7430-T-7430-code-written-20261222061307065164-neon.md). Finish the tests, notes and changelog.

No plan (one function). The finding: notes/discord-triage-2026-12-22.md item 3.

**Call made mid-build, 12-22 06:35 (orchestrator, to t7430):** a pasted line whose periods and hours equal the receiving save's own follows that save, as if drawn there; only a line that differs carries its own. Otherwise a line copied within one save would stop following its period switch. Exact departures, moved trains, auto-space and shifts lost by a copy are not part of this.
