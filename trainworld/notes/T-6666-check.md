VERDICT: simplest
Two refusal branches are deleted ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L838-L862) and [oneWay.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/oneWay.ts#L63-L64)) along with the now-dead `Issue::TurnbackNeeded` and already-dead `Issue::OneWayNoWay` variants ([net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L971-L975)), reusing `remove.lineEffect` (`effect: "stop"`, [en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L1947)) for kind-0 rows. No new helper, flag, or repair step is added.

2. edit time ok
`drop_auto_crossover` ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L838-L862)) drops two `line_running` checks and a possible `take_back()`; `confirmWays` ([oneWay.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/oneWay.ts#L57-L87)) runs the same single dry-run query (`oneWays`/`trackWays`) and adds no sim work.

3. derived state: none
Only deletions and formatting of kind-0 rows already produced by `effect_rows` ([oneway.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneway.rs#L250-L283)).

4. visible: as asked
Matches Candidate 5 ([proposals.md](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/orchestrator/track-rules-trim/proposals.md#L55-L67)) and her 12-15 yes ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L918-L920)): direction changes list stopping lines in the existing confirmation dialog and proceed on confirm; proposed crossover drops apply immediately and show the line broken (leaving crossover drop without a new confirmation dialog, as today).

4b. limits: ok
No fixed speed or memory stop rules. R64 and E35 are removed ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L184), [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L198)), and the plan names what they held up (preventing a running line from stopping on a crossover drop or direction change on its only turnback or only track) and what replaces them (R33 and R35).

5. gaps: two minor doc/comment misses (no missed code readers)
- **Readers:** All code readers of `drop_auto_crossover`, `TurnbackNeeded`, `OneWayNoWay`, `noWay`, kind-0 rows, and `remove.lineEffect` match master (only minor line drift: `TurnbackNeeded` is at [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L423), not `:412`). Two stale doc/comment spots were missed:
  - [tracks.md](file:///C:/Users/anita/projects/maps/trainworld/wiki/tracks.md#L13) still says one-track removal "is refused naming the line" (the plan updates `:21` and [ui-building.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-building.md#L985) but misses `:13`).
  - [protocolEdits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/protocolEdits.ts#L137-L146) comments on `oneWay`, `deleteTracks`, and `trackWays` still mention `refused with "OneWayNoWay:<line>"` / `refused as "oneWay" is`.
  - Note: deleting `OneWayNoWay` here also completes one third of `T-6614` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L775-L778)); stale `OneWayNoWay` test comments also remain in [exact_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/exact_tests.rs#L2210-L2252) and [trackflip_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/trackflip_tests.rs#L1168).
- **Done command, tests, fixture, pricing:** All commands (`agent_cargo.py test`, `agent_cargo.py wasm`, `npm run check`, `l10n.mjs drop`, `i18n.mjs --no-scan`, `play.mjs`, `gates.mjs --change delete`) exist and are allowlisted; `agent-tree.mjs` rebuilds `wiki/read/` at landing ([RULES.md](file:///C:/Users/anita/projects/maps/trainworld/wiki/RULES.md#L4-L5)). `turns_tests.rs` replacement fixture (`straight(2, 1600.0, ...)`) and the two renamed tests ([oneway_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/oneway_tests.rs#L93), [trackflip_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/trackflip_tests.rs#L407)) are sound. No post-edit pricing step is added (`drop_auto_crossover` remains `EditKind::Removal`).

6. goal T8 still untrue: removes 2 rules (R64 and E35) toward the 30% reduction from 118; held by the other `{goal:T8}` tasks ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L915-L941))
goals: none further away

CHECK: PASS WITH FIXES
