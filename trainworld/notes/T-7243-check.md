VERDICT: simplest
One owner (`moves::day_room`) for both `move_range` rule 4 ([move_train.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L183-L192)) and `Model::range` ([gap_pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L187-L212)), folding the two `0.5` constants (`MIN_STEP_S` and `MIN_SHIFT_S`) into `moves::MIN_MOVE_S`. Clamping only in `moves::secs` would leave `gap_pass` and hover disagreeing with what runs.

2. edit time ok
One `floor` per train in `build_row` ([gap_pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L712-L749)) and two comparisons per train in `Model::range` ([gap_pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L191)). `comp_key` already hashes `lat.shift` and pattern fields via `lat_words` ([gap_pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L943-L952)), and `tr.day` is invariant during `solve`, so `GapCache` and `Seen::unchanged` ([gap_pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L397-L416)) stay valid.

3. derived state: none
`Tr::day` lives only on the ephemeral per-pass `Model` built in `build_row` and dropped when the pass returns; nothing persistent is added.

4. visible: as asked
Matches Anita's 12-20 yes (a-2026-12-20-5 item 3, [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L996-L998)). No new controls or strings; existing hover strings are reused.

4b. limits: ok
No fixed speed or memory stop rules, no removed penalty/rule/test limit (`MIN_MOVE_S` keeps `0.5`), and 0 rows added or rewritten in `docs/track-rules.md`.

5. gaps: one minor edge case in `space_one`
- Readers table verified by `git grep`: all references to `MIN_STEP_S` ([move_train.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L32), [tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train/tests.rs#L489)), `MIN_SHIFT_S` ([gap_pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L40), [auto.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass/auto.rs#L9)), and `Model::range` ([gap_pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L222), [gap_pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L407), [auto.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass/auto.rs#L205)) match the plan. Fixture (`five_stops` + `auto_space_uses_a_trains_end_waits`, [gap_pass_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass_tests.rs#L317-L357)), done commands (`agent_cargo.py test`, `gates.mjs --change fix`, `wiki_build.py`), and no new off-by-default setting or edit-pricing step all check out.
- **Fix**: in `space_one` ([auto.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass/auto.rs#L235-L240)), `first = ((lo - 1e-4) / STEP_S).ceil() * STEP_S` can emit a candidate up to `1e-4 s` below `lo`. Unlike `hi` (which stops `0.5 s` before the next midnight), `lo = day_start - dep` has zero margin, so a train leaving at e.g. `00:00:14.99995` (or `00:00:15` minus float noise) can be shifted to `-0.00005` on the previous local day. Clamp each generated candidate to `[lo, hi]` (or `lo.max(...)`) in `space_one`.

6. goals: none further away
Task [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L996) carries no goal tag. No goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L45) is made less true, and no track/station refusal or edit rollback is added.

CHECK: PASS WITH FIXES
