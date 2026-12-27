# T-8017: waypoints stand in the line's own lists of stops (landing B)

Track lead, 12-27. Second version, after `T-8017-check.md` (PASS WITH FIXES): section 2 is new, loading has two fixes. Read in tree t7993's code, nothing run. The design is `notes/T-8011.md`. **After T-8011** (`T-8011-plan.md`: one type, `Circuit`, holds a line's stops and waypoints, and every write goes through it). Opus, 3 to 4 h. No new text, no rule row, no save level.

## 1. What it is

Inside `track/circuit.rs`:

```rust
enum Entry { Stop(RunStop), Via(TrackSpot) }               // TrackSpot: piece, key, s
pub struct Circuit { laps: [Vec<Entry>; 2], runs: Runs }   // runs: laps without waypoints, written only by the doors
```

**`laps` are today's two runs, stop for stop, with the waypoints standing where trains pass them.** An open line's shared end stays in both, as now, so no stop can change by this. A waypoint past the last station comes right after the first stop of the way back.

- **Reading:** `circuit.vias(r)` gives (hop among the run's own stops, spot). `cycle_vias`, `StopRules` and the other readers take that; the search isn't changed.
- **Doors that never move a waypoint among the stops:** `each_stop`; `insert_via(run, hop, slot, spot)`, `remove_via(k)`, `each_spot(..)`, `retain_vias(..)`; and two new ones:
  - `filter_map(stop, spot)`, for a pasted line (`wasm/copy.rs` `ops_for`): every station and piece gets a new number, and those not copied go. Compared by station, nothing would match.
  - `grow_stem(stop)`, for a balloon's stem (`wasm/platforms.rs` `add_exact_stop_after_in`): in each lap with stops, the first stop becomes the new one and the new one is added at the end. A waypoint after the old first stop stays before the second.
- **Doors that place waypoints:** `set_runs`, `update_runs`, `with_runs`. They take the network from here on. Where a waypoint goes then: section 2. **"The same station" is `serves`, never `node`**: a switch between platforms of one complex changes the node and moves nothing.

## 2. Where a waypoint goes when the stops change

**An edit at one place moves nothing, and doesn't ask.** Exact edits act on the list where they are (`Ring`, `stopchip.rs`, `put_in`). A normal line's edit can't: it changes the line's one list of stations, and `autofill` then makes both runs anew from it. So a place handed down by the edit would be lost on the way, for every normal line. The door finds it instead, by comparing the run's stations (`serves`) before and after:

- **The same from the start, and the same from the end** (`kept`, a common start and a common end, about 10 lines). A waypoint with both its neighbours in those stays between them. This has no exception.
- **In the changed middle, only stops taken out:** its waypoints stand in the one gap that is left, in the order they had.
- **Only stops put in** (all in one gap, then): each waypoint of that gap goes on the side of the new stops that adds least straight distance (`via_hop_added_m`), in the order they had. Where the edit says which row it goes after, it is a list edit and nothing is worked out.

Each run is compared with itself, so a stop added on one way can't move anything to the other, and a pair of stations that is also elsewhere on the line isn't looked at.

**Otherwise it is a new list, and only then the carry rule runs**, for the waypoints of the changed middle. The edits that get there:

| Edit | Why |
|---|---|
| Stops dragged into another order, or the whole line turned round (`set_stops`) | a new order |
| A click on a normal line that also puts its other stations in a quicker order (R77) | a new order |
| A loop set one way (`set_line_one_way`) | run 1 goes |
| A line made a loop or opened again (`turn_data`, `open_loop`, `close_way`), a loop turned into a balloon (`settle_runs`) | other runs, or the loop starts elsewhere |
| A loop's first stop taken off | it is the last stop too |
| An edit after which `autofill` serves other stations one way only | changes at two places |
| Old saves getting their runs | see "Loading" |

**The carry rule is today's**, `hop_vias` and `set_via_runs` as one function, in this order. For a waypoint between P and Q:

1. **Its own run has P and later Q**: the pair nearest to where it was; with stops between them, the gap that adds least. On a loop with no P next to Q but Q next to P, this counts as not found, **for one-way and two-way track alike** (`fwd_span`'s guard: a loop's first stop is its last too).
2. **The other run has P and later Q**, by the same test: there. Today one-way track only (R52); two-way track is the one change, section 4.
3. **Two-way track, Q right before P in its own run** (in the other, if its own run has no stops any more): there, the waypoints of that gap in reverse order.
4. **One-way track, and its own run still has both, or has no stops any more**: "can't be placed". `edited_stops` and `settle_edit` refuse, `set_line_one_way` takes it off, all as today.
5. **What is left**, in its own run (in run 0 where its own has no stops): P and Q both there, the gap between them that adds least; P only, right after P, or in the last gap where P is the last stop; Q only, right before Q, on a loop where trains arrive at it, after any others in that gap; neither, the gap that adds least.

A run left with under two stops keeps its waypoints as they stand.

**An edit sets a line's runs once.** Today the waypoints are placed once, at the end, however many times an edit wrote the runs before. A door places them each time, so a run emptied and then filled again would lose every place. Where an edit writes the runs in steps (`open_loop`, `turn_data`, `refill`, `one_way_stop_in`, `one_way_old_loops`, the reload), it works on a plain `Runs` and calls `set_runs` once. List the functions this touched. `sync_stops` may add an end afterwards: that is a change at one place.

**One table test**, `waypoints_keep_their_place`, under R52 (it has one test), on the placing function alone: station lists before and after, and where the waypoint must be. No network, so it takes no time. Its rows, `v` the waypoint:

| Before | After | `v` | By |
|---|---|---|---|
| A v B C D E A B | A X B C D E A B | between the first A and B, beside X | place |
| run 0 P v Q, run 1 has P next to Q too | run 0 P X Q | on run 0 | place |
| loop A v B C A, run 1 A C B A | X put in on run 0 only | on run 0 | place |
| O P v Q | O Q, then the other way: O P | between O and Q; in the last gap | place |
| A1 v B, A1 a stand-in of A | A2 v B | the same | place |
| one-way loop A v B C A, two-way track | A C B A | between B and A | carry 3 |
| the same, one-way track | A C B A | can't be placed | carry 4 |
| one-way loop A B C v A, one-way track | A C B A | can't be placed | carry 4 |
| loop set one way, `v` on run 1 between C and B, two-way | run 0 A B C A | run 0, between B and C | carry 3 |
| loop A v B C w A | B C B | C w v B | carry 5 |
| open line A B v C D, one-way track | A C B D | on run 1, between B and C | carry 2 |

**Before writing the new function, run every row on today's `set_via_runs` and `hop_vias`** (a scratch test on master's code). Where today's answer isn't the table's, stop and say which: the table is wrong then. The balloon's stem has its own door, and its row goes in the balloon test that adds a stem: A v B C A becomes S v B C A S.

## 3. The rest of the change

1. Exact edits go through the lists: `Ring` holds entries, so `recut` loses its waypoint half except one choice: on which side of a waypoint a stop put into its gap goes where the click gave no row. That is section 2's "only stops put in": one function for both. `Ring`'s ends always point at a stop, never at a waypoint. `only_after` stays, with T-7993's rule for two visits that become one.
2. `split_via_hop`, the rename beside the stem in `add_exact_stop_after_in` and its `held` count go: a stop added after a row goes in at that gap. `MAX_HOP_VIAS` and its text stay until T-7781.
3. A loop set one way (`set_line_one_way`): run 1's waypoints go to run 0 by the carry rule, and those it can't place come off. Its `unmoved` fallback and its one undo stay.
4. `remap.rs` `line`, `rekeyed_via`, `gone_ops`, `build_pending_line`: over `each_spot` or `retain_vias`.
5. `world/put_back.rs` `turns` compares the two lines' lists.

**Loading.** The bytes stay as they are: `LRW1` and `LRW2`, in the lines' rows. No block, no level, no `save-levels` file. They come before `LRS1`, and saves before level 72 have no runs until `migrate_runs`, so:

- `LoadTable` gets `vias`: per line, run, row, the row's two stops, spot. `read_lrw` fills it and nothing goes into a circuit. `read_ltw2`, `convert_frame`'s rescaling, and anything else between decoding and `own_vias` that touches a line's waypoints work on the table's.
- **`migrate_runs` takes `load_table.lines` only.** Today it takes the whole table, one line before `own_vias`, which would throw every waypoint away. Its two `StopRules` differ. In `derive_legacy_runs_raw` the run is the line's list itself, so a row in the table is the hop. In `derive_legacy_runs`, `check_route_with` reads hops among the run's **own** stops (`stood_rows`), which leave out those the run skips: map each row with `own_hop` against the runs being judged.
- `own_vias`, called where it is now (`world/load.rs` `reload_with`, `wasm/copy.rs`), puts the table's `vias` into the circuits with `own_hop`. The flag `vias_in_rows` goes.
- **A waypoint whose run has no stops yet at that point** (a way back that `migrate_runs` turned down) goes into that run's list as it is, so `vias_to_passing_run` sees it as today, and its entry stays in the table with its two stops. After the loop in `reload_with` that fills the missing runs, `own_vias` runs once more for the entries still there whose waypoint is still on that run, and then the table is empty. Filled without that, it would have no neighbours to go by.
- **`write_lrw` writes from the table while the table holds any**, as `encode.rs` does for stop picks and platforms. `convert_frame` decodes, rescales and writes without `own_vias`, for a clip or a save in the old frame, and would lose them all.
- `rows_at`, `via_in_run` and `vias_to_passing_run` serve old saves only: they move to `save/migrate_runs.rs`.

**Goes:** `Via.hop`, `hop_idx` and `run` outside the load table; `hop_vias`, `place_vias` and `set_via_runs`, one function now; `fwd_span` as a function of its own; `split_via_hop`; `vias_in_rows`.

## 4. What a player could notice

- **A two-way waypoint when its two stops come the other way round in its run**, as when a line is turned round, stays between them in the direction trains passed it. So it is on the other run afterwards and trains take the track they took. Today it is flipped to stay on its run. One-way loops have no other run and stay as today. Approved; list the tests it touches, old and new.
- **Turning a one-way loop round against a one-way waypoint stays refused.** Its card would say only "No route between these stops", with nothing about the waypoint. The refusal goes in T-7781, with a text for it.
- Any other changed expected value is a stop.

## 5. Done when

- Held saves, master's sim against the tree's: each line's runs, route and waypoints (run, own hop, order) the same after loading, and the saved bytes of `LRW1`, `LRW2` and `LRS1` the same after a save. `node trainworld/checks/held-saves.mjs` passes; run it on master first and quote both. It doesn't compare bytes: that and the per-line comparison are a scratch check.
- A waypoint survives: a save from before level 72; a clip in the old frame (`convert_frame`); a paste, on its own hop. Say which existing tests cover each. Add a case to `a_waypoint_moves_the_route_and_the_save_keeps_it` or `t6488_an_old_return_track_waypoint_loads_on_the_return` where none does.
- The table test of section 2, and the balloon's row. Rows checked on master first.
- During the `edit-work.mjs` runs a scratch count says which edits reach the carry rule. The report lists them, and says which aren't in section 2's table. The count is taken out again.
- `agent_cargo.py test --full`; `edit-work.mjs` typical and big against master in the same run, over 2% more is a stop with where it goes; gates; typecheck.
- One game run on Boston: line 94 with 5069 off, its panel and the map, one picture. After two failed runs of the game, stop and report.
- `grep` finds no `place_vias`, `set_via_runs`, `hop_vias`, `fwd_span`, `split_via_hop`, and no `hop_idx` outside the load code.
- Lines out and in, B alone. **More in than out: stop and say why.**
- `docs/track-and-service.md` "Waypoints", `docs/code-map.md`, and the code cells of R25, R52, E5, R48, R110 in `docs/track-rules.md`. No rule sentence changes.

**Safe place to stop:** the load table done and the lists in place, with the doors still calling `hop_vias`, all green.

**Stops and waypoints:** after this they are in one list. What still differs is picked in T-7781 and sent in T-7783.

## Seen while reading, not in this task

When an exact line's ends move, moved trains and a daily timetable stay with "way out" and "way back" by number; only a full reversal swaps them (`world/ops.rs`, `reversed`). By reading; no player has met it.

## Production files

- `trainworld/sim/src/track/circuit.rs#*`
- `trainworld/sim/src/track/ring.rs#*`
- `trainworld/sim/src/track/vias.rs#*`
- `trainworld/sim/src/track/runs.rs#*`
- `trainworld/sim/src/track/perdir.rs#keep_backs`
- `trainworld/sim/src/track/net.rs#LineData#Network#LoadTable#StopRules#rules`
- `trainworld/sim/src/track/net/edit.rs#set_line_with_service#write_line_with_service`
- `trainworld/sim/src/track/net/store.rs#*`
- `trainworld/sim/src/track/net/service.rs#line_tables`
- `trainworld/sim/src/track/net/opposed.rs#opposed_joint`
- `trainworld/sim/src/track/net/paths.rs#picks_built`
- `trainworld/sim/src/track/net/cycle.rs#CycleInput#see_stops#cycle_vias#see#of#settle_runs#past_splits`
- `trainworld/sim/src/track/save/decode.rs#decode_read_at`
- `trainworld/sim/src/track/save/frame.rs#convert_frame`
- `trainworld/sim/src/track/save/blocks/mid.rs#write_lrw#read_lrw`
- `trainworld/sim/src/track/save/blocks/late.rs#read_ltw2`
- `trainworld/sim/src/track/save/migrate_runs.rs#*`
- `trainworld/sim/src/track/world/remap.rs#line#touches#home_saved`
- `trainworld/sim/src/track/world/load.rs#*`
- `trainworld/sim/src/track/world/reroute.rs#gone_ops`
- `trainworld/sim/src/track/world/impact.rs#*`
- `trainworld/sim/src/track/world/put_back.rs#turns`
- `trainworld/sim/src/track/wasm/vias.rs#*`
- `trainworld/sim/src/track/wasm/lines.rs#*`
- `trainworld/sim/src/track/wasm/crossovers.rs#build_pending_line`
- `trainworld/sim/src/track/wasm/copy.rs#ops_for`
- `trainworld/sim/src/track/wasm/order_table.rs#quickest_runs`
- `trainworld/sim/src/track/wasm/onetrack.rs#adjust_lines_for_platform_change`
- `trainworld/sim/src/track/wasm/route_search.rs#turn_data#turn_offers`
- `trainworld/sim/src/track/wasm/mend.rs#*`
- `trainworld/sim/src/track/wasm/detour.rs#check_detour_offer`
- `trainworld/sim/src/track/wasm/draw.rs#*`
- `trainworld/sim/src/track/wasm/gap.rs#*`
- `trainworld/sim/src/track/wasm/touched.rs#*`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/track-rules.md`
- `trainworld/docs/code-map.md`

## Two files beside T-8006, made last

T-8006 (one search under a hover) has other functions of these. Do them last, on its version: rebase once it is on master, or read .tw-trees/t8006.

- `trainworld/sim/src/track/wasm/platforms.rs#*`
- `trainworld/sim/src/track/wasm/stop_places.rs#*`
