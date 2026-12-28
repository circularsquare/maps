# T-8065 plan: a line's way back keeps no second stop list

**Track lead, 12-28 (wins over the text below).** Accepted: `RoutedBack.stops` goes, `LineData.stops` stays, two landings in the plan's order. Read against master's `check_route_with`, `missed_stops`, `sync_back` and `return_rows`; nothing run. It replaces what `T-8050-plan.md` section 7 says about doing both lists together: the count shows the line's list is the player's rows, plus the only record of the order when a line has no route.

Why it is worth it at about 40 lines: the copy still goes stale on master (73 writes in the suite), every edit that keeps its paths has to remember `sync_kept`, and T-7902 came from that.

**Changes, landing 1 (the route check and the one-way readers)**
1. **The second rule in 3.3 needs a better question.** "Every stop of the way back has a row in the list, except where the two ways have no common order" is a check on a worked-out list, with an exception. First print the 28 refusals in the suite. If they are all a loop's second lap that closes at another station than its first, ask that of the stops themselves, with no list and no exception.
   If they are something else as well, leave the check on the way back's rows, worked out by `return_rows` where they are needed, say so in the report, and go on with landing 2. That form was tried and fails only the two tests named in section 2.
2. **`missed_stops`, one form:** compare by the station a stop serves, never by where it stands, or a line that stops at two stations beside each other reads as missing one. Today's row form compares one visit with the visit across from it, the new form with any visit of that station. So a line that stops twice at a station could now be let through: list any such line on the held saves.
3. The five readers not tried (`tiers_in`, `turn_offers`, `stop_spread`, `unturn_at`, `keep_backs`) go one at a time, the suite after each. One that changes a result stays as it is and goes in the report.

**Changes, landing 2 (the field)**
4. **Old saves first:** the list goes to the load table and `derive_legacy_runs_raw`, `own_hop` and `read_lrw` read it there, before anything else is taken out. If a reader needs it after the table is dropped, stop and tell the track lead.

**Both landings**
5. `held-saves.mjs` against master: the same lines run, with the same stops and paths. A line that ran and no longer does: stop. A line that runs again because its list was stale: name it in the report, and give it a changelog item if it is in a current save.
6. `edit-work.mjs`, typical and then big, since the route check runs at every edit. No step does more work than the tool allows.
7. The parts a launch needs are in the next section (landing 1) and in `notes/T-8065-plan-L2.md` (landing 2), added by the track lead 12-28 from a search of master.

**Order:** after T-8055 and T-7783 landing A, which edit the same files. T-7229's plan doesn't wait for it.

**T-7669 is a task of its own again: yes, as T-8165 (P4, no player has reported it).** It changes where trains stop on a loop, and this one must not. Section 5 is its starting point: first put the lap right in `edited_stops_in` (a loop drawn against a one-sided platform comes out several laps long), then see if `lap_stops` can stand in for `every_pass`. Which of the two answers is right in `t7554_a_loop_whose_laps_order_…` is mine to settle from R24 and D3 in its plan.

## Landing 1, ready to build (track lead, 12-28)

**Invariant: whether a way may run is asked of that way's own stops and its own path, never of the line's merged list.** `RoutedBack.stops` stays in this landing,
unread by the functions below; landing 2 takes it out. This landing is right alone: the check stops depending on a copy that goes stale.

**Plan check, 12-28: pass with fixes** (`notes/T-8065-check.md`), all taken in here:
- `check_route_with` keeps its signature, so its other callers don't change: net/validate.rs, perdir.rs `keep_backs` (twice), save/migrate_runs.rs, wasm/mend.rs, wasm/onetrack.rs (twice), world/load.rs (seven).
  Some of them ask before a way has stored stops. There `way_rows` answers from the line's list, as `run_nodes` does today.
- `missed_stops` goes on returning the station of the line's list, which `stop_platforms_built` looks up. Only the comparison between the two ways changes.
- The block in `keep_backs` that refreshes a stale list stays until landing 2, and so does `t7152_exact_toggle_…`: `rail_line` still reads the list and doesn't build a line whose list has the wrong length.

**What the player will see:** nothing. Lines stopped by a stale list come back with landing 2.

**Not asked for:** none. **Rule rows:** no wording changes, none added or dropped, no code cell changes. **Derived state:** none added; `way_rows` is worked out from the run's stored
stops at each read. **Edit time:** the route check does the matching it does now, over each way's own stops, and one pass over the way back's stops. No scan of the whole world.

**Order of the work:** changes 1, 2 and 3 at the top of this plan, in that order, the suite after each.

**Tests:** the existing suite is the test. No new one: the stale-list cases go in landing 2, where the list goes. An expected result that changes stops the run, apart from what change 1 allows.
**Done command:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, then `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` and
`node trainworld/checks/edit-work.mjs <tree> --saves typical`, and once `--saves big`.
`held-saves.mjs` against master is the orchestrator's, at the landing; the report asks for it and for the list in change 2.

### Production files

- `trainworld/sim/src/track/runs.rs#way_rows#own_rows` (`way_rows` is new)
- `trainworld/sim/src/track/net/validate.rs#check_line_inner#check_route_with#missed_stops`
- `trainworld/sim/src/track/net/paths.rs#stop_platforms_built`
- `trainworld/sim/src/track/perdir.rs#keep_backs`
- `trainworld/sim/src/track/wasm/detour.rs#snapshot_line_hops`
- `trainworld/sim/src/track/wasm/polylines.rs#line_spines`
- `trainworld/sim/src/track/wasm/lines.rs#tiers_in`
- `trainworld/sim/src/track/wasm/route_search.rs#turn_offers#stop_spread#unturn_at`

### Deletes

- the second form inside `missed_stops`
- the reads of the merged list and of `RoutedBack.stops` in the functions above

Estimate: about 75 minutes (T-8054 and T-8050, the last two of this kind, changed 143 and 586 lines; this one about 60). Builder: Gemini Neon.

VERDICT: simplest

# What the count found (cloud builder 2)

12-28, cloud builder 2, on 12c86678. Nothing is built. Sim readers were counted by the compiler (each list marked deprecated, tests left out);
the app's by search. "Tried" means built in a scratch copy and run on the whole suite with demand (1,773 tests); that copy is not kept.

**Answer: half of it is worth building.**
- **`RoutedBack.stops` goes.** It is a true second copy, and it goes stale (section 2).
- **`LineData.stops` stays,** as the list of rows the player sees. Of its 270 lines of readers only 12 mean one way. Those move to that way's own
  stops, and the app changes nothing.
- **T-7669 does not come along.** Its simple form breaks a test and leaves the four-lap loop (section 5). It should be a task again.

## 1. The count

**`RoutedBack.stops`: 30 lines in 21 functions,** and 9 calls of `back_run()`, which hands it out.

| Means | Lines | Where |
|---|---|---|
| stores or copies it | 11 | `settle_runs` 3, `sync_back` 2, `ops_for` 2, `partner_offer`, `end_at_turns`, `save/decode.rs`, `write_lines` |
| one way | 12 | `check_route_with` 4, `keep_backs` 2, `derive_legacy_runs_raw` 2, `rail_line`, `turn_offers`, `unrouted`, `back_run` |
| both ways, as a set | 6 | `back_built`, `write_lpf2`, `read_lpf2`, `post_split_removal_ops`, `adjust_lines_for_platform_change`, `crossover_users` |
| a row | 1 | `vias.rs` `listed_stops` |

Of the 9 calls of `back_run()`, 4 want only the path (`back_path`, `turn_count` twice, `set_line_exact`). The other 5 are `stop_platforms_built`,
`snapshot_line_hops`, `line_spines` (one way), `line_parts` (a set) and `derive_legacy_runs_raw` (old saves).

**`LineData.stops` and `Network::line_stops`: 270 lines in 162 functions.** Each function is counted once, by its main use.

| Means | Lines | Functions | Examples |
|---|---|---|---|
| the order runs are filled or routed from | 79 | 32 | `set_line_with_service`, `reload_with`, `slot_cands`, `add_exact_stop_after_in` |
| a row the player sees or clicks | 53 | 29 | `line_visits`, `end_line_at`, `click_visit`, `passed_stations`, `rail_line`, `service_table` |
| both ways, as a set of stations | 47 | 34 | `line_type`, `stops_built`, `affected_lines`, `lines_touched` |
| stores, copies or compares it | 41 | 24 | `line_data`, `write_line_with_service`, `same_route`, `sync_stops` |
| only whether the line is a loop, or empty | 28 | 26 | `line_loop`, `price_vias`, `line_back` |
| **one way** | **12** | **9** | `check_line_inner` (into `check_route_with`), `stop_platforms_built`, `keep_backs`, `snapshot_line_hops`, `tiers_in`, `line_spines`, `turn_offers`, `stop_spread`, `unturn_at` |
| a bus's or ferry's only list | 10 | 8 | `set_ferry_route`, `build_ferry` |

**The app** reads neither list directly. It gets rows from five calls, in `stateRowsParts.ts`, `clockDemand.ts`, `clockPatchLines.ts` and
`lineProfile.ts`: `line_stops`, `line_fwd_stops`, `line_back_stops`, `line_back_run_stops`, `line_visits`. After that, by search: `.stops` about 600 places (buses and other
things named so included), `backRun` 86, `backStops` 22. All mean rows, or a run's own list worked out by `game/lineRuns.ts`.

## 2. What the count and the trials show

- **The copy goes stale.** Against `return_rows`, it differed at 73 line writes (16 tests) and 227 reads (11 tests) in the suite, a few of them
  made so by the test. Example: after a stop is
  taken off, the way back's list still names it (`[23, 21, 18, 1]` kept, `[23, 21, 1]` made).
- **Working it out at every read instead: 2 tests fail, both about the copy itself.** `t7152_exact_toggle_…` writes a stale list by hand and asserts that it
  stops the line: that part goes. `t6022_unreachable_…`: loading overwrote the saved list before the old waypoints had used it; with it
  left alone until then, the test passes.
- **The route check on each way's own stops: no new failure,** once it also says what the merged list checked by accident (the second rule in section 3).
- **The merged list can't be worked out from the runs alone.** Where the path matches nothing (a line without a route), `sync_stops` keeps the order it had.
  It is also a bus's and a ferry's only list, and what an edit hands in. So it stays stored.
- **`sync_stops` must go on matching the path.** Ordering its rows by the runs alone fails `t7500_staggered_…` (rows in street order) and `t7256_…`.

## 3. What goes, and what replaces it

1. **`RoutedBack` holds the path only.** `sync_back`, `sync_kept` (callers use `sync_stops`), `routed_back_stops`, the branch at the end of `sync_stops` that
   calls `sync_back`, the block in `keep_backs` that mends old lists, and `listed_stops` go.
2. **One reader for a way's own rows:** `way_rows(run)` in `runs.rs`, node and station of each stop, from `own_rows`, which `return_rows` uses already.
   The one-way readers take it: `check_route_with`, `stop_platforms_built`, `snapshot_line_hops`, `line_spines`; then `tiers_in`, `turn_offers`,
   `stop_spread`, `unturn_at` and `keep_backs`, which were not tried.
3. **`check_route_with` asks two things in place of one.** Each way's own stops match its own path. And every stop of the way back has a row in the list
   (the service asserts this in tests, `check_visits`), except where the two ways have no common order. Without the second, one loop in
   `an_auto_stop_stands_at_…` keeps a second lap that closes at another station. It refused 28 times in the suite.
4. **`missed_stops` has one form in place of two:** a stop is missed where its way has no platform, at an end or where the other way doesn't stop at that
   station either. Tried as part of the route check.
5. **`return_rows` stays,** for the service, the waypoint rows and the save. `rail_line` calls it once, not twice. `back_run` becomes `back_path`.
6. **Readers of a set** ask the runs (`line_runs`), which hold the way back's stops already.

**Old saves.** The save still writes the list, from `return_rows`: same bytes, except where the copy was stale. No new block or level. On load the saved list
goes to `load_table.lines[i]`, for `derive_legacy_runs_raw`, `own_hop` and `read_lrw`, and is dropped with the table. The table itself was not
tried, only that a list left alone while a save is read is enough for the suite.

## 4. The app's contract, unchanged

- `line_stops`: one row per station the line lists, in street order. A station only the way back serves has a row too.
- Row `i` on the way out is row `n - 1 - i` on the way back, unless `line_exact_asymmetric`: then `line_back_run_stops` is the way back's list, in running order.
- `line_fwd_stops` and `line_back_stops`: as long as `line_stops`, where that way stands at another station beside it, else empty.
- `line_visits`: each way's own stops, with the row each belongs to.

No app file changes and no player text. I expect no change on screen. A line whose stale list broke it would run, so check held saves for lines that differ.

**Files both landings touch** (the lists that count are in the landing sections)
```
sim/src/track/net.rs
sim/src/track/runs.rs
sim/src/track/vias.rs
sim/src/track/perdir.rs
sim/src/track/ring.rs
sim/src/track/net/cycle.rs
sim/src/track/net/edit.rs
sim/src/track/net/paths.rs
sim/src/track/net/validate.rs
sim/src/track/save/decode.rs
sim/src/track/save/encode.rs
sim/src/track/save/migrate_runs.rs
sim/src/track/save/blocks/late.rs
sim/src/track/save/blocks/mid.rs
sim/src/track/service/build.rs
sim/src/track/wasm/copy.rs
sim/src/track/wasm/detour.rs
sim/src/track/wasm/lines.rs
sim/src/track/wasm/links.rs
sim/src/track/wasm/onetrack.rs
sim/src/track/wasm/platforms.rs
sim/src/track/wasm/polylines.rs
sim/src/track/wasm/route_search.rs
sim/src/track/wasm/turns.rs
sim/src/track/wasm/vias.rs
```
**Lines:** about 75 out and 35 in, so about 40 fewer. This is an estimate from the trial edits. The gain is one copy less to keep right, not size.
**Tests:** about 45 uses of `back_run` and the way back's `.stops` in 15 test files change form. One expected result goes: the stale list in `t7152_…`.
**Two landings:** first the route check and the one-way readers (3.2 to 3.4), then the field (the rest). Each is right alone.

## 5. T-7669, tried in its simple form

- **`every_pass` replaced by `lap_stops`** (41 lines out): the same stops in 442 of 444 loop edits in the suite. `t7554_a_loop_whose_laps_order_…` fails: with
  `every_pass` both laps stop at Side, with `lap_stops` the second lap does not. Which is right is a question of rules (R24, D3).
- **The long loop is still there.** In `t7661_a_turn_adds_no_stop_…`, asked for `[6, 9, 10, 7, 8, 6]`, where 10 serves only the other way, the lap found goes
  round again. `lap_stops` then lists 15 stops where `every_pass` left the 6 asked for. So the lap has to be put right first, in `edited_stops_in`.
- `autofill_in` (part d) still has the three gaps of `T-7661-check.md` point 6. "One row for a station the way back serves twice" is `listed` in `runs.rs`.

## 6. For the track lead

1. May T-7669 be a task of its own again? I recommend yes. It changes where trains stop; this one doesn't.
2. **Not done:** old saves through the load table, the five readers named in 3.2, the lists on held saves, and any timing. `check_route_with` runs often, but it
   does the same matching as now plus one pass over the way back's stops.
