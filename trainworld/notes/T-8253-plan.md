# T-8253: ring lines have their symbol on the schematic

**Call made mid-build, 12-29 08:13 (orchestrator, answering t8253's question 1):** Yes, extend terminalLineInfo in view.ts from the original line data, one anchor per ring across all its runs, so a ring cut into open runs still has its symbol once. But keep buses and ferries out, rings too: the rule is that a ring gets a symbol exactly where a line of its kind with terminals would get one. That replaces the plan's 'bus loops alike'. Read the stored mode. Name view.ts in the report as an added file. Question: "T-8253 draft mismatch: cut.ts splits a ring into open runs with stubs, graph.ts does not expose original loopKind on DiagramLine, and terminalBullets.ts excludes buses and ferries before testing closure. Should I extend view.ts terminalLineInfo using original line data to pick one anchor across all runs of each ring including bus rings, preserving non-ring bus and ferry exclusions (recommended to meet goal), or stop for a revised plan?"

**Call made mid-build, 12-29 08:31 (orchestrator, to t8253):** Neon's review (artifacts/trainworld/review/t8253-T-8253-final-20261229082742559571-neon.md): one fix. Straight pieces of equal length differ in the last digits, so exact equality never reaches the topmost, then leftmost rule, and the symbol could move between openings. Compare with a small tolerance in the diagram's own units, one helper for both places, and keep the order the same whatever order the pieces come in. Then typecheck and gates, no new picture. Everything else passes.

Orchestrator, 12-29, from Neon's reading (artifacts/trainworld/review/small-player-bugs-1229.md, item 1).

**Cause.** `app/src/diagram/terminalBullets.ts` puts a line's symbol at its terminals and skips every closed loop, which has none.

**Rule.** Every line has its symbol on the schematic at least once: at its terminals, and a closed loop once beside the line.

**Change.** A closed loop hands one anchor to the same placing step the terminals use (the 8 directions, `scoreBox`): the middle of its longest straight piece without a station symbol there, outward normal; of equal ones the topmost, then the leftmost, so it doesn't move from one opening to the next. No second placing step. Rail, tram and bus loops alike, if the schematic draws them; a joint loop (T-7783) and a loop cut by the city's edge too.

**Not:** more than one symbol per loop, a setting, new text.

**Done when:** one picture of a schematic with a ring line and two others crossing it: the ring's symbol is there once, covers no station name, and the terminals' symbols stand where they stood. One unit row if `terminalBullets` has a test. Changelog item, fix.

## Production files
- `trainworld/app/src/diagram/terminalBullets.ts`
