VERDICT: simplest
- A move is already stored against one local calendar day (`Move::row`, from `Lattice::row_at` in [lattice.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/lattice.rs#L141-L143)). Adding the local-day bounds once in `move_range` ([move_train.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L90-L169)) before `raw_lo`/`raw_hi` (:160) covers `move_op` (:250), timed partners (`group`, :193), `clamp_moves` (:393), and `reset_moves_op` (:337) without any repair pass.

2. edit time ok
- `move_range` ([move_train.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L159-L161)) adds one floor and two comparisons using `ls.shift` already on `ls`. `clamp_moves` (:364-387) still runs only over stored moves (early-returning at :365 when none exist), with no whole-world scan or cache skip.

3. derived state: none
- The midnight limits are computed on demand from `me.dep`, `base`, and `ls.shift` in `move_range`; `clamp_moves` ([move_train.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L389-L397)) clamps effective moves without rewriting `Network::line_moves`.

4. visible: as asked
- Matches her 12-19 approval ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L1013-L1015), `a-2026-12-19-50`): moves stop at local midnight with `"Can't move past midnight"` on the knocked arrow's hover, and existing saved moves past midnight clamp to just before midnight on their own day. Exact-mode lines (`daily_of`) and `gap_pass` shifts stay untouched.

4b. limits: ok
- No fixed speed or memory stop rule; no penalty, rule, or test limit removed (`Why::Far` and `MAX_MOVE_S` remain); 0 rows added or rewritten in `docs/track-rules.md`.

5. gaps: none
- Independent greps of `Why::`, `move_range`, `raw_lo`/`raw_hi`, `move_refusal`, `TrainMove:`, and `MoveLimit`/`moveLimitOf`/`limitText` match the plan's Readers table ([T-7213-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7213-plan.md#L62-L66)); `move_refusal` ([schedule.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/schedule.rs#L193-L209)) and `limitText` ([TrainMove.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/TrainMove.tsx#L21-L35)) are exhaustive.
- Done commands (`agent_cargo.py test`, `npm run check --prefix trainworld/app`, `checks/i18n.mjs`, `checks/gates.mjs --change fix`, plus `wiki_build.py` for `wiki/read/`) are complete (no WASM signature change).
- Fixture reuses `a_train_with_hours_of_slack_moves_hours` ([tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train/tests.rs#L400-L408)) with a stop rule if `Close` binds first; no new off-by-default option; `Op::MoveTrain` charges no money.

6. goals: none further away
- [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L1013) carries no goal tag in its head line.
- Track 4 ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L8-L13)) and Track 9 ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L18-L23)) cover drawing track and placing stations, not timetable train moves (and Anita approved this refusal in `a-2026-12-19-50`). No other goal is affected.

CHECK: PASS
