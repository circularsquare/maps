VERDICT: simplest
Changing the recorded drop point from midpoint `t = 0.5` (`crossover_spot`, [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L100-L106)) to `t = 0.1` (`drop_spot`) separates the two X diagonals (0.8 pitch = 3.2 m apart vs `TRACK_PITCH_M * 0.5` = 2.0 m in `passes_through`, [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L129)) with no new save block (`LXD1` unchanged, [late.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/save/blocks/late.rs#L579-L629)), no app change, and the same single match rule.

2. edit time ok
`drop_spot` does the exact same two `track_pos_at` calls as `crossover_spot`; `on_dropped` ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L133-L136)) and `droppable_crossovers` ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L819-L826)) do no extra scans or whole-save work.

3. derived state: none
`LineData::xo_drops` ([net.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net.rs#L627)) is already stored once on the line and carried by `Op::Line`; nothing new is derived or synced.

4. visible: as asked
Matches Anita's 12-15 "6: yes" on Candidate 6 ([proposals.md](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/orchestrator/track-rules-trim/proposals.md#L69-L77)): removing one leg of a Terminal scissors blocks only that leg if re-laid, and clicking either leg of an X now drops the clicked leg rather than whichever leg came first in `droppable(line)` ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L835)). No new player text.

4b. limits: ok
No fixed speed or memory stop rule. Removes E28 ([track-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/track-rules.md#L185)) and names what its parenthetical held up (a dropped leg vetoing both X diagonals; nothing depends on it).

5. gaps: two small fixes needed in the build
- **`crossover_spot` becomes dead code in non-test builds:** after [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L822) and [turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L839) switch to `drop_spot`, `crossover_spot` ([turns.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns.rs#L100)) is only called in tests ([turns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns_tests.rs#L740), [reach_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/tests/reach_tests.rs#L221-L447)). Mark it `#[cfg(test)]` to avoid a `dead_code` warning in non-test/WASM builds.
- **`no_single_near` in `t5834_a_dropped_crossover_is_not_laid_again`:** [turns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns_tests.rs#L613-L619) checks every remaining single's midpoint is `> 30.0` m from `spot`, which is razor-thin once `spot` sits at `t = 0.1` instead of `0.5` (~30 m for an adjacent ~58 m crossover); assert `!a.passes_through(s, spot)` directly (as [turns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns_tests.rs#L708) does). (Also update the `(E28)` doc tag at [turns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns_tests.rs#L646) to `(R63)`.)
- **Minor fixture note:** the fallback `scenes::double_line()` lays Terminal scissors *built* (not droppable), though `double(true)` + blueprint Terminal at E already lays two blueprint legs ([turns_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/turns_tests.rs#L650-L660)).
- Readers table, done command (`agent_cargo.py test` + `gates.mjs --change fix`), and edit pricing (no step added) all check out against `git grep` (app echoes `xo.at` untouched through [xoDrop.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/xoDrop.ts#L39-L45) and [lineTool.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineTool.ts#L92)).

6. goal T8 still untrue: removes 1 rule (E28) toward the 30% reduction from 118 ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L16)); held by T-6665, T-6666, T-6668..T-6672, T-6674 and the remaining track-rework tasks ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L915-L941)).
goals: none further away

CHECK: PASS WITH FIXES
