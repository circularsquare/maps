VERDICT: simplest
Reading `reached` directly out of `Pass::search` ([cycle.rs:869-915](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L869-L915)) reuses the single owner of "this line has no route" instead of storing derived fault state on `LineData` across edit/mend/load writers or duplicating turn/platform rules in a per-hop search.

2. edit time ok
`Pass::search` gains one max per settled state; `route_faults` ([gap.rs:869](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/gap.rs#L869)) is called only from the on-demand `STOP_READS` clock query ([clockQueries.ts:45](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockQueries.ts#L45), [routeFaults.ts:129](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/routeFaults.ts#L129)) when a line is selected/edited or the Issues list is open, never during edits, trials, or previews.

3. derived state: none
`Pass::reached` lives only within a single `Pass::search` call; no new state is stored on the network or line.

4. visible: as asked
Reuses existing strings (`routeFault.noTurnNear`, `routeFault.noTurn`, `routeFault.near`, `lineInspector.brokenNoRoute`) for the alert, red rings, and hover. Note: in [TroubleList.tsx:78](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/TroubleList.tsx#L78), `showTry` stays `fault.reason === REASON.gap`, so broken lines that now gain a reason-6 row will drop the "Try: ..." second line from their Issues list tooltip (already noted in the plan's "Not asked for").

4b. limits: ok
No fixed speed or memory stop rules; no penalties, rules, or test limits removed; 0 track rule rows added or rewritten.

5. gaps: loop closing-turn out-of-bounds panic in `last_stop` / `route_reach` / `route_faults`
- **Loop `reached == layers.len()` panic:** On a loop line's lap-0 search (`c.one_way == true`, `runs[1]` empty), `Pass::search` can serve every stop (`reached == layers.len()`) and still fail the closing check onto `starts[st.start]` ([cycle.rs:988-993](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L988-L993)). The plan's `Pass::last_stop` says "Run 0's last stop maps to run 1's stop 0" and sets `turn` only on an open line: in [gap.rs:950](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/gap.rs#L950) that would either index empty `runs[1][0]` or (if left on run 0) `runs[0][stop + 1]` out of bounds. **Fix:** in `last_stop`, only map run 0's last stop to `(1, 0)` when `!self.c.one_way`; when `reached == layers.len()` on a loop, either mark it as `turn = true` at stop 0 (`runs[0][0]`) or report the closing hop `(0, runs[0].len() - 2)` -> `(0, runs[0].len() - 1)` (reason 6).
- **Minor loop edge case:** `route_lap` ([cycle.rs:1293-1296](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L1293-L1296)) filters out a balloon-mode result whose `lap_kind` is `Circle`; if a `LapMode::Balloon` loop fails only because its only closing lap is a circle, `route_reach` without that `lap_kind` filter would return `Closes` (no row, no crash).
- **Everything else checked ok:** All readers of `route_faults`, `REASON`, `Pass::search`, `Pass::new`, and `turn_place` match a repo-wide `git grep`; both fixture templates ([crossover_tests.rs:563](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossover_tests.rs#L563), [exact_tests.rs:996](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/exact_tests.rs#L996)) exist on master; existing `gap_tests.rs` expectations hold; done command matches budget; no new off-by-default setting or post-edit pricing step.

6. goals: none further away
T-7199 carries no goal tag in [TASKS.md:975](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L975). No goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) is made less true, and no refusal or rollback is added.

CHECK: PASS WITH FIXES
