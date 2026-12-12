VERDICT: simplest
One owner (`capacity::turn_spreads` + `capacity::turn_places(net, n, set)`) and a read-only `runs::platform_set` / `end_platform_set` replace the four scattered `TERMINAL` checks (`capacity.rs:696`, `capacity.rs:799`, `wasm/crossovers.rs:1903`, `app/src/map/terminalBays.ts:287`), with `line_run_rows` carrying two flag bits to the app instead of duplicating pin state.

2. edit time ok
`platform_set` / `end_platform_set` are O(1) slice lookups per turn with no new loop over lines, stops or the world. Both a pin edit (`t.lines`) and a Terminal upgrade edit (`t.stations`, [history.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/history.rs#L1413-L1419)) already mark the affected lines so capacity, `trips_key` ([tripkey.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/tripkey.rs#L75)) and `line_run_rows` refresh.

3. derived state: none
"Set" is read directly from `RunStop::stand().pinned` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L76-L82)) at each use; `TermUse`'s `spreads` bool and `RunRows.spreads` are transient outputs rebuilt with capacity and state rows.

4. visible: as asked
Matches Anita's 12-11 acceptance (exact lines ending at a Terminal keep their picked platform for trains, drawing, picture and turning capacity; the Terminal still lays its scissors). A picked end at a 3- or 4-track station without a Terminal also pools over 1 platform instead of 2 (direct consequence of E30); no new player text is added.

4b. limits: ok
No fixed speed or memory stop rule, and no penalty, rule or test limit is removed (`crossover_tests.rs:1641` updates `turn_places` from `false` to `true` for exact lines N/N2 at Fulton, 120 s -> 240 s, which is E30).

5. gaps: two fixes needed before launch (all readers verified)
- **Track-rules gate failure (`E30` kind):** `E30` does not collide with `R70-R73` (`E29` is the highest `E` row at [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L158) and no other plan uses `E30`), and `app/map/terminalBays.ts` resolves fine via [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L44). However, the plan sets `E30`'s kind to `exception to E7`, which [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L33-L36) rejects (`/^exception to ([RD]\d+)$/` — an `E` row cannot parent another `E` row). Change `E30`'s kind to `exception to R28` (matching `E7` and `E27` at [track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L159-L160)).
- **One-way balloon edge case in `LineSvc::end_places`:** On a one-way balloon loop (`self.one_way`), `self.runs[1]` is cloned from `self.runs[0]` ([service/build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L362)) while `net.line_runs(l)[1]` is empty; `end_platform_set(net.line_runs(l), 1, n)` would return `false` and `end_places` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L426-L431)) would return `[1, 2]` instead of `[1, 1]` on an exact balloon at a Terminal (widening `reach` at [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L848)). Return `1` for `r >= self.live_runs()`.
- **Readers, tests and fixtures verified:** All callers of `turn_places`, `end_places`, `terminal_alt_ends`, `terminalEnds`, `line_run_rows`, `RunRows` literals ([clockPatchLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPatchLines.ts#L93), [clockPatchLines.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPatchLines.test.ts#L133), [clockPatchLines.test.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPatchLines.test.ts#L253)), `upgrades::TERMINAL` and `UPGRADE.terminal` match the plan's table (`crossovers.rs:210` and `turns.rs:389` are D2 scissors only; `runrows_tests.rs` and `vias_tests.rs` do not break on the new flag bits). Done command, fixtures (`w_e_line(false)` and `trainsworld-helsinki-day-112.save`) and budget are right.

CHECK: PASS WITH FIXES
