### 6. Correctness of the fixed-day model (day 10 and day 13)

- **No date in the pass's output:** True in code. `Move` ([moves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/moves.rs#L23-L34)) stores only `(run, at, secs, kind, row, other_line, other_at)` — no date. `moves::secs` ([moves.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/moves.rs#L103-L136)) matches by time-of-day key `(d + ofs).rem_euclid(DAY)` and `row`, and runtime departure generation applies it using the line's real calendar `lat.row_at(d)` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L942), [lattice.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/lattice.rs#L141-L143)).
- **Holidays:** True in code, and strictly better than master. When all lines on shared track share a holiday, `lat.row_at(d)` returns `WEEKEND` at runtime so all run weekend timetables and `row == WEEKEND` moves. On master, `ref_day_row` picks a day by plain `row_of_day` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L756-L763)) while `build_row` filters by `lat.row_at(t.dep) == row` ([gap_pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L687)); whenever that day falls inside the `[d0 - 1, d0 + 8]` calendar window ([clockState.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockState.ts#L118)) and is a holiday (any line in days 2–14, or an edited line late in a game), all weekday trains are dropped from the model. Mixed two-country holidays (one line weekday, one weekend) cannot be represented in `Move.row` on either master or after. Nothing master gets right gets worse.
- **Countries with other weekends (e.g. Fri–Sat):** True in code, and strictly better than master. Same mechanism as holidays: `Cal::NONE` on day 10 (Wed) and day 13 (Sat) always pairs weekday against weekday and weekend against weekend, while runtime `lat.row_at` applies `WEEKEND` moves on Friday and `WEEKDAYS` moves on Sunday. Master drops weekday trains when an edited line's `ref_day_row` lands on a Friday weekend inside `cal`. Nothing master gets right gets worse.
- **Lines with their own weekend trains:** True in code. With `Cal::NONE`, `Lattice::levels_on` ([lattice.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/lattice.rs#L135-L138)) and `daily` schedules ([lattice.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/lattice.rs#L402)) read weekday slots on day 10 and weekend slots on day 13 (`rest_on == false` lines run their weekday pattern on day 13 as they really do on weekends). Using `Cal::NONE` rather than `Cal::all` preserves Friday (`WEEKDAYS`) before Saturday (`WEEKEND`) in `line_trips_plain`, matching master's unedited late-game behaviour to the bit. Nothing master gets right gets worse.
- **Trains past midnight (and two time zones):** True in code. `build_row` gives stops only to `in_day(t)` (`[day, day + DAY)`, [gap_pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L688), [gap_pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L723)), and sets `day = fixed_day * DAY - lat.shift` ([gap_pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L682)). Both midnight-crossing pairs and the 1-hour non-overlap between lines in different time zones behave identically to master.
- **The hours just after an edit:** True in code, and strictly better than master. Old in-flight trains run their `Era`'s old pattern and `Era::moves` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L926-L929)); they are not spaced against new trains on either master or after. Dropping `shifts` in `run_deps_with` when `plain == true` prevents an in-flight edit shift on day 10 or 13 from leaking into the model. New trains of an edited line are now spaced 90 s from unedited neighbours immediately, whereas master puts them years apart in `build_row` and drops their spacing until eras expire.
- **Trains the player moved:** True in code. `build_row` reads `moves::player(&svc.moves_of(l))` by time-of-day key and `row` ([gap_pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L704), [gap_pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L717-L720)). `gap_clash` takes `row` from the dragged train's real day (`lat.row_at(dep)`, [move_train.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L265)), matches `hypo` by key ([gap_pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L581)), and returns `GapClash.at` relative to `hypo[i].base` ([gap_pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L622)). `Service::ref_day_row` stays intact for `move_train.rs`. Nothing master gets right gets worse.
- **Timed pairs:** True in code. `timing::spaced_pairs` ([timing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing.rs#L344), [timing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing.rs#L138)) and `Service::place_key` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L800-L806)) already run on `DAY_REF = 10` (`WEEKDAYS` only). `build_row` now uses the same day and f64 precision. Nothing master gets right gets worse.

correct: yes

---

### 1. Simplicity

VERDICT: simplest
- Removes the moving `ref_day_row` dependency, eras, shifts, and calendar from `build_row` and `comp_key` instead of patching a shared day with rounding tolerances and calendar overrides.
- Unifies `build_row` with `timing::weekday` ([timing.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/timing.rs#L137-L139)) and `Service::place_key` ([service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L800-L806)) on `DAY_REF = 10` and day 13, deleting code overall.

### 2. Edit time

edit time ok
- No new scans or loops; `Seen::new` ([gap_pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L148-L157)) is now bounded to ~2 days of minute buckets instead of the game's age.
- Dropping eras, shifts, and `cal` from `line_words`/`lat_words` ([gap_pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L542-L552), [gap_pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L931-L932)) reduces `gap_cache` misses when eras appear/expire or the day rolls over.

### 3. Derived state

derived state: none
- No fields or caches are added; existing `GapCache` keys get smaller and purer.

### 4. Player-visible changes

visible: as asked
- Fixes the out-of-memory crash/stall on edits in old games and restores immediate 90 s spacing between edited and unedited lines, with no new UI or player text.

### 4b. Limits and stop rules

limits: ok
- Both the real-save pair-count check and `peak.mjs` memory check compare directly against master in the same run ([T-6569-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6569-plan.md#L52-L57)).
- No penalty, rule, or test limit is removed; `check_whole` stays on.

### 5. Gaps

gaps: one small omission in `Changes`
- **Readers checked:** `build_row` ([gap_pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L490), [:609](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L609), [:611](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L611), [:647](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L647), [auto.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass/auto.rs#L386)), `line_trips_plain` (only [gap_pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L687)), `lat_words` (only [gap_pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L538), [:544](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L544)), `ref_day_row` (kept for [move_train.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L319), [:375](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/move_train.rs#L375), [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L752), [:776](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L776), [:831](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L831), [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L775), [world_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world_tests.rs#L102), [:135](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world_tests.rs#L135)).
- **Omission:** `build_row` also calls `svc.reach(net, l)` directly at [gap_pass.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/gap_pass.rs#L685) (in addition to `line_window_as` at [service.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service.rs#L1131)). Both call sites must use the no-era `reach` helper so `pad` in `build_row` does not depend on eras after eras leave `comp_key`.
- **Done command, tests, fixtures, pricing:** `agent_cargo.py test` and `gates.mjs --change fix` match `CLAUDE.md`; no existing tests or callers break; `peak.mjs` and all four named saves exist in `artifacts/trainworld/scratch/bzhc/` and `artifacts/trainworld/perfbench/saves/`; no edit pricing/charging touched.

CHECK: PASS WITH FIXES
