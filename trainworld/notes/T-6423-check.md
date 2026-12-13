VERDICT: simplest
`RunStop::one` stays the sole stored mark; dropping `had_r1 &&` in `player_one` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L569-L571)) and sharing one reverse-without-`one` helper for `seed_empty_lap1` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L491-L494)) and `set_line_one_way` ([lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L937-L939)) fixes the fault at the source in two production files with no repair pass.

2. edit time ok
Removes one boolean check (`had_r1 &&`) in `autofill_in` and adds a predicate on the `runs[0]` iterator that `seed_empty_lap1` and `set_line_one_way` already walk; no new scans or routing calls.

3. derived state: none
No new field or derived cache is added; `RunStop::one` is already stored once on the stop.

4. visible: as asked
A 0.4 ring's one-way stop stays one way when its return lap is made later, and toggling a ring one-way then two-way keeps its player-set one-way stops (matching R49 and Anita's 12-09 rule). No new UI or strings.

4b. limits: ok
No fixed speed/memory stop rule and no penalty, rule, or test limit is removed.

5. gaps: Part 1 fixture won't reach `autofill_in` on `scenes::double_ring()`; helper should guard ends; minor readers omission.
- **Fixture (Part 1):** Clearing `line_runs[i][1]` and `line_back[i]` on `scenes::double_ring()` and calling `reload()` hits `self.net.keep_backs()` first ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L61), [perdir.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/perdir.rs#L673-L728)). Because `double_ring()` is a clean double-track ring, `partner_offer` succeeds and `check_route_with` passes (`has_unserved` at [runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1102-L1104) is false when `runs[1]` is empty), so `keep_backs` refills `line_back` while leaving `runs[1]` empty, and `if kept { continue; }` ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L70-L74)) skips `autofill_in` at `:82`. Part 1 needs a ring where `partner_offer` returns `None` (so `load.rs:82` runs) or to invoke `autofill_in` / a line edit directly.
- **Helper end guard:** The new reverse-without-`one` helper for [runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L493) and [lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L938) should keep the first and last stops (`idx == 0 || idx + 1 == len || !s.one`), matching `player_one`'s `!is_end(st)`.
- **Readers:** `autofill_in` is also called via `resplit` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L987), guarded against empty-lap-1 rings at `:969`) and the `autofill` wrapper ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L498), e.g. `open_loop` at [lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L914) and [mend.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/mend.rs#L285)); none break. No edit pricing/charging paths are affected, and the done command (`agent_cargo.py test`, `gates.mjs --change fix`) is appropriate.

CHECK: PASS WITH FIXES
