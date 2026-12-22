VERDICT: simplest
- Shares the existing batch from [stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L973-L1009) in [loops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/loops.rs#L520-L574), drops `convert_network` and the broken `plain_joint_other` step, and splits side-joined singles into `T-7360`.
- Verified the Middle Village ease claim against [ends.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L429-L457) and [ends.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/ends.rs#L530-L576): with `ends_state == PushFree`, `end_room` sets `cover[0] = reach`, `end_target` shifts the loop's `0, 4 m` onto the double's `-2, +2 m` held along the platform, and `TrackEase::from_m` eases smoothly to `0 m` in the run-out. Subsequent `store_missing_ends` ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L278-L310)) leaves those smooth ramps alone because the ends already meet within `MEET_M`.

2. edit time ok
- Load-only change in [loops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/loops.rs#L520-L574); live `with_loops` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L968-L1018)) emits the same ops in the same order.

3. derived state: none
- `ends_state` is restored before returning from `lay_old_loops`, before `settle_net` ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L140-L148)).

4. visible: 0.5 saves at levels 42–72 can still have placed double-to-single stations widened into loops on load.
- `ends_state == EndsState::None` is `level < ENDS_LEVEL` (73) ([save.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save.rs#L448), [decode.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/decode.rs#L59-L63)), whereas 0.4 ended at `LEGACY_04_LEVEL = 41` ([save.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save.rs#L458)) and node stations ended at `OLD_NODE_STATIONS = 47` ([save.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save.rs#L508)). Seven of the 12 held saves the plan lists below 73 are 0.5 saves (e.g. `new-york-day-1` is 44, `new-york-day-1 (1)` is 48, `helsinki-day-75` is 70; [T-6518.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6518.md#L99-L108), [mend_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend_tests.rs#L718-L739)).

4b. limits: ok
- No fixed speed/memory numbers, no penalties/rules/limits removed, 0 track rule rows added or rewritten.

5. gaps:
- **Save-level gate for Middle Village is too wide (fix required):** gating item 4 on `ends_state == None` (level < 73) catches 0.5 saves from levels 42–72. Gate the Middle Village rule on `level <= save::LEGACY_04_LEVEL` (41) instead (set as a bool on `Network` in [decode.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/decode.rs#L64-L71), as `single_balloons_old` already uses `LEGACY_04_LEVEL`), and update the synthetic test to load at `LEGACY_04_LEVEL` (and assert no loop at `LEGACY_04_LEVEL + 1` or current level) and the "12 held saves" note accordingly.
- **Minor implementation note:** in `lay_old_loops`, `ran` ([loops.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/loops.rs#L531)) must collect lines across every `p.edge` in the group (deduped), and `laid` should count pieces laid (`group.len()`) so the stop rule compares against master's piece count.
- **Readers table:** verified against `git grep` — every symbol and caller matches (plus `net/store.rs:216` default init for `ends_state`). `Op::Laid` is collected across `Op::Batch` in [reroute.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/reroute.rs#L626-L630), so merging `loop_link_ops` after `Op::Laid` works as in `with_loops`. [overtake/tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/overtake/tests.rs#L365-L380) stays compatible.

6. Goals:
- `T-7350` has no goal tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L667-L669).
- goal T1 further away (as written): a 0.5 save at level 42–72 with a placed double-to-single station gets a new loop laid on load under `ends_state == None` (`level < 73`). Tightening the Middle Village gate to `level <= LEGACY_04_LEVEL` (41) removes this completely; with that fix, **goals: none further away** (and L2 improves at Middle Village / 48th Av).

### First check ([T-7350-check.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7350-check.md)) findings
- Split into two landings, drop `convert_network`, share `with_loops` batch: **answered**.
- `old_side_joins` stale state / `carries_on` limit / stopped lines / T-7286 / `1s-1d` lock: **answered** (moved to `T-7360`).
- Live platform switch caller (`wasm/onetrack.rs:148-156`): **answered**.
- Middle Village `plain_joint_other` bug: **answered** (dropped; uses `end_target` + `PushFree`).
- Already-converted saves policy: **answered** (leave them; count in report).
- Done command missing held saves and changed-route stop rule, drop `stationPinches`: **answered**.
- Readers table errors, docs, and changelog: **answered**.
- Save-level gate / Track 1 on 0.5 saves: **only partially answered** (`level < 73` still covers 0.5 levels 42–72; needs `level <= LEGACY_04_LEVEL`).

### Specific questions
- **Save-level gate:** **No** — `ends_state == None` (`level < 73`) still includes 0.5 saves (levels 42–72, including 7 of the 12 held saves below 73). Change the Middle Village gate to `level <= LEGACY_04_LEVEL` (41) so track placed in 0.5 never moves on load.
- **Live platform switch:** **Yes** — [onetrack.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/onetrack.rs#L148-L161) calls `with_loops`, which keeps `wants_loop` unchanged and runs the exact same ops in the same order, keeping both result and `station_tracks_cost` ([onetrack.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/onetrack.rs#L75-L85)), plus a new test checks the charge.
- **Done command:** **Yes** — runs `t7350_her_single_to_double_stations` (both New York saves), full Rust suite, and all 40 held saves (`held-saves.mjs --new`, compared against master first).

CHECK: PASS WITH FIXES
