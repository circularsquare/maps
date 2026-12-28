# T-8065 plan: a line's way back keeps no second stop list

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

**Production files**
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
