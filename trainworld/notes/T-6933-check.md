VERDICT: simplest
- `Issue::NoRoomForCrossovers { line, from, to }` ([net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L989)) and `noRoomForCrossovers` ([issues.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/issues.ts#L134-L142)) already encode turnback (`from == to`), between (`from != to`), and plain fallback (`to == u32::MAX`). Replacing the tree's two-branch `no_room_stops` ([turns.rs](file:///C:/Users/anita/projects/maps/.tw-trees/t6933/trainworld/sim/src/track/wasm/turns.rs#L119-L138)) with one stop-walk + `ends_line` rule over `runs.runs`, routing all three `lay_candidate` failure exits through it, and reusing `ends_line` in [stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L1573) is the simplest model.

2. edit time ok
- `no_room_stops` runs only on the failure path in `lay_candidate` ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L305-L329)), and `ends_line` in `lengthen_op` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L1572-L1575)) only on refusal. Nothing added on the success path and no whole-save scan.

3. derived state: none
- Reads the pending edit's `runs.runs` in `lay_candidate` and `run_stop_nodes` ([cycle.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs#L58-L69)) in `lengthen_op`.

4. visible: as asked
- Changes only the `(from, to)` pair on existing `NoRoomForCrossovers` refusals, reusing existing `en.json` strings `issues.noRoomForCrossover` ([en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L1233)), `issues.noRoomForTurnback` ([en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L3959)), and `issues.noRoomForCrossoversBetween` ([en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L3960)).

4b. limits: ok
- No fixed speed/memory numbers, no penalties or test limits removed; `t6340` ([reach_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/reach_tests.rs#L259)) keeps `n:n`, and R80's Check cell ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L164)) reverts to master (restoring `t6313_a_line_turns_back_past_a_junction`).

5. gaps: one wrong expected value in the `t6390` test spec, plus two small defensive nits (all readers/builders of `NoRoomForCrossovers`, `PlacerOutcome::NoRoom`, `PlatReach::NoRoom`, `lay_candidate`, and `noRoomForCrossovers` verified by `git grep` and match the plan; done command and budget are right; no new setting or pricing step).
- **Wrong `t6390` assert ([T-6933-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6933-plan.md#L131-L132)):** on `t6390`'s cycle (`A -> C -> B -> tail -> B -> C -> A`, [turns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns_tests.rs#L150-L171)), passing `stops = [&[A, C], &[C, A]]` at the reversal past `B` makes `B` an *unserved* station and `C` an *end* stop. Walking `.1` back and forward skips `B` and both hit `C`, so `no_room_stops` returns `(C, C)`, not `from != to` — which would trip the plan's stop rule. To assert "a reversal at a through stop is never named a turnback", pass `[&[A, B, C], &[C, B, A]]` (where `B` is in `stops` and not an end stop), which returns `(B, C)` (`from != to`); optionally also assert `[&[A, C], &[C, A]]` returns `(C, C)` to cover the far-turn-past-unserved-platform case.
- **Minor nits:** in [stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L1573), use `relay.err().unwrap_or_else(|| ...)` so `line_data` + `run_stop_nodes` only runs on the fallback; in `no_room_stops`, guard `if n == 0 { return (u32::MAX, u32::MAX); }` before `(i + 1) % n` (matching `stops_beside`).

6. goals: none further away
- [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L985) carries no goal tag for T-6933. No new refusal, rollback, or rule row is added; only the station pair on an existing `NoRoomForCrossovers` refusal changes.

CHECK: PASS WITH FIXES
