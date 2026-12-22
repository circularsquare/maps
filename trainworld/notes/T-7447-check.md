1.
VERDICT: simplest
- Compares the waypoint's stored chainage (`Via::s` / `HopVia`) directly against a new per-entry `travelled` helper in [shunt.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/shunt.rs#L512-L527) shared with `line_windows`, deleting derived `via_target` ([vias.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/vias.rs#L89-L92)), `path_hits_via_in_hop`, `partner_back`'s copied check ([perdir.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/perdir.rs#L567-L587)), five `serve_walk` call sites, and `R29`.
- Keeps no old matching model beside the new one; saved unreachable waypoints are explicitly split into a named follow-up task converting once on load in `vias_to_passing_run` (gated on Anita's yes for Track 6).

2. edit time ok
- `travelled` only runs `shunt_span` on reversal entries (`shunt_back` fast-rejects non-reversals in [shunt.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/shunt.rs#L393)); `via_hits`, `past_vias`'s shunt walk, and `search`'s closing `run_visits` check only run on lines with waypoints. No whole-world scan, skipped cache, or whole-save work.

3. derived state: none
- Adds no cached or mirrored state and deletes the derived station-cut part number (`via_target` in [vias.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/vias.rs#L89-L92)).

4. visible: as asked
- Matches T-7447's Goal in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L706-L709) ("A line's trains pass every waypoint it accepts, or the click is refused") using existing refusal text ("No route passes this track."). Both unasked visible ideas (moving saved waypoints on load, new refusal wording) are held under `## Not asked for`.

5. limits: ok
- No fixed speed or memory threshold (`edit-work.mjs` compares against master in the same run). Removes `R29` ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L143)) as a repeat of `R27` (`R29>R27` in Folded), adds 0 rows, rewords 0 rows (0 words over the 30-word limit), and loosens no refusal.

6. gaps: invalid changelog area (`lines`) and stale `held-saves.mjs` note
- **Fix 1 ([T-7447-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7447-plan.md#L81)):** Change changelog area `lines` to `track`; `lines` is not in `AREAS` in [changelog.py](file:///C:/Users/anita/projects/maps/trainworld/tools/changelog.py#L58) (`track`, `demand`, `scheduling`, `fares`, `schematic`, `community`, `performance`, `other`, `bug`).
- **Fix 2 ([T-7447-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7447-plan.md#L120)):** Drop the conditional "If the gates ask for held saves... run master first" sentence: `vias.rs` / `vias_to_passing_run` are not in `loadPath` or `loadName` in [held-saves.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/held-saves.mjs#L17-L18), so `gates.mjs` will not ask for it (and no master result is recorded for it).
- **Verified ok:** All 10 reader rows in [T-7447-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7447-plan.md#L58-L70) match master line-for-line; all 5 done commands ([T-7447-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7447-plan.md#L114-L118)) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L277-L292) and fit the "Trip figures, sim" budget row; R25 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L112)) and R27 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L139)) each have 5 tests so adding cases via a helper in `t7443_a_train_turns_past_a_switch_before_a_dead_end` ([turns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns_tests.rs#L1330)) passes [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L163-L174); fixture copy and 2-run stop rule are present ([T-7447-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7447-plan.md#L103)).

## Goals
- T-7447's head tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L706) names no goal.
- goals: none further away
  - Refuses only waypoint clicks, not track drawing (T4) or station placement (T9). T-7447 leaves saved waypoints unmoved (T6); the separate follow-up that moves unreachable saved waypoints on load is explicitly gated on Anita's yes. Folding `R29` into `R27` advances T8.

CHECK: PASS WITH FIXES
