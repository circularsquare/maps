# T-8017: waypoints stand in the line's own lists of stops (landing B)

Track lead, 12-27. Section B of T-8011's second plan, with `T-8011-check2.md`'s points worked in; each read in tree t7993's code, nothing run. The design is `notes/T-8011.md`. **After T-8011** (`T-8011-plan.md`: one type, `Circuit`, holds a line's stops and waypoints, and every write goes through it). Opus, about 3 h. No new text, no rule row, no save level.

## 1. What it is

Inside `track/circuit.rs`:

```rust
enum Entry { Stop(RunStop), Via(TrackSpot) }               // TrackSpot: piece, key, s
pub struct Circuit { laps: [Vec<Entry>; 2], runs: Runs }   // runs: laps without waypoints, written only by the doors
```

**`laps` are today's two runs, stop for stop, with the waypoints standing where trains pass them.** An open line's shared end stays in both, as now, so no stop can change by this. A waypoint past the last station comes right after the first stop of the way back.

- **Reading:** `circuit.vias(r)` gives (hop among the run's own stops, spot). `cycle_vias`, `StopRules` and the other readers take that; the search isn't changed.
- **Doors that never move a waypoint among the stops:** `each_stop`; `insert_via(run, hop, slot, spot)`, `remove_via(k)`, `each_spot(..)`, `retain_vias(..)`; and two new ones:
  - `filter_map(stop, spot)`, for a pasted line (`wasm/copy.rs` `ops_for`): every station and piece gets a new number, and those not copied go. The carry rule would find none of the stops it knows.
  - `grow_stem(stop)`, for a balloon's stem (`wasm/platforms.rs` `add_exact_stop_after_in`): in each lap with stops, the first stop becomes the new one and the new one is added at the end. A waypoint after the old first stop stays before the second.
- **Doors that place waypoints:** `set_runs`, `update_runs`, `with_runs`. They take the network from here on. If the same stations are there in the same order, each waypoint stays at its index among them; else the carry rule. **"The same station" is `serves`, never `node`**: a switch between platforms of one complex changes the node and moves nothing.

## 2. The carry rule

One function of about 50 lines in place of `hop_vias`, `fwd_span`, `place_vias` and `set_via_runs`. For a waypoint between stops P and Q, by `serves`, the first that fits:

1. **P then Q next to each other**: there. Its own run first, then the other (R52). Several: the nearest to where it was.
2. **On a loop, Q then P next to each other, and the waypoint's track runs both ways**: there. A loop's first stop is also its last, so "P, then later Q" is true of almost any two stops on it; this comes before 3 for that reason, as `fwd_span` has it today.
3. **P then Q with stops between**, own run first, then the other: the gap among those that adds least straight distance (`via_hop_added_m`).
4. **Only the other way round**: track that runs both ways goes in the gap from Q to P, the one that adds least if there are several. One-way track: "can't be placed", and `edited_stops` and `settle_edit` refuse as today (section 4).
5. **One of the two left**: P left, right after P. Q left, right before Q; on a loop, before Q where trains arrive at it.
6. **Neither**: the gap that adds least.

Waypoints keep their order; those that end up in a gap turned round (2 and 4) are in reverse order there. A run left with under two stops keeps them as today.

**Cases that stay put today and must stay put, each a case in an existing test:**

| Case | By | Test |
|---|---|---|
| Two-way loop set one way, two-way waypoint on the way back between C and B: to run 0 between B and C | 2 | case 5 of `t7785_broken_line_waypoint_survives_stop_edit_and_save`, there already |
| One-way loop A v B C A turned round to A C B A, two-way waypoint: between B and A | 2 | `t6022_runs_once_moves_or_refuses_return_via` |
| First stop A of loop A v B C A taken off, giving B C B: at the end of C to B, after any waypoint already there | 5 | `stop_twice_line_binds_waypoint_to_exact_hop_occurrence` |
| A station's stand-in switched from one platform node to another | `serves` | `t6488_a_side_switch_keeps_each_waypoint_on_its_run` |
| A balloon's stem growing by a stop: A v B C A becomes S v B C A S | `grow_stem` | `t6488_a_side_switch_keeps_each_waypoint_on_its_run`, or the balloon test that adds the stem |

The builder may choose a nearer test and says which. **Run each on master first.** Where master moves the waypoint too, say so and stop: the table is wrong then.

## 3. The rest of the change

1. Exact edits go through the lists: `Ring` holds entries, so `recut` loses its waypoint half except one choice: on which side of a waypoint a stop put into its gap goes (today by `added` where the click gave no row). Same answer as today. `only_after` stays, with T-7993's rule for two visits that become one.
2. `split_via_hop`, the rename beside the stem in `add_exact_stop_after_in` and its `held` count go: a stop added after a row goes in at that gap. `MAX_HOP_VIAS` and its text stay until T-7781.
3. A loop set one way (`set_line_one_way`): run 1's waypoints go to run 0 by 1 and 2 of the carry rule, the rest come off. Its `unmoved` fallback and its one undo stay.
4. `remap.rs` `line`, `rekeyed_via`, `gone_ops`, `build_pending_line`: over `each_spot` or `retain_vias`.
5. `world/put_back.rs` `turns` compares the two lines' lists.

**Loading.** The bytes stay as they are: `LRW1` and `LRW2`, in the lines' rows. No block, no level, no `save-levels` file. They come before `LRS1`, and saves before level 72 have no runs until `migrate_runs`, so:

- `LoadTable` gets `vias`: per line, run, row, the row's two stops, spot. `read_lrw` fills it and nothing goes into a circuit. `read_ltw2`, `convert_frame`'s rescaling, and anything else between decoding and `own_vias` that touches a line's waypoints work on the table's.
- **`migrate_runs` takes `load_table.lines` only.** Today it takes the whole table, one line before `own_vias`, which would throw every waypoint away. Its two `StopRules` read the table's: they check the line's list itself, so a row there is the hop. Say in the report that this is so for run 1 too.
- `own_vias`, called where it is now (`world/load.rs` `reload_with`, `wasm/copy.rs`), empties the table's `vias` into the circuits with `own_hop`. The flag `vias_in_rows` goes.
- **`write_lrw` writes from the table while the table holds any**, as `encode.rs` does for stop picks and platforms. `convert_frame` decodes, rescales and writes without `own_vias`, for a clip or a save in the old frame, and would lose them all.
- `rows_at`, `via_in_run` and `vias_to_passing_run` serve old saves only: they move to `save/`.

**Goes:** `Via.hop`, `hop_idx` and `run` outside the load table; the four functions of section 2; `split_via_hop`; `vias_in_rows`.

## 4. What a player could notice

- **A two-way waypoint when an open line's order is turned round** stays between its two stops in the direction trains passed it, so it is on the other run afterwards and trains take the track they took. Today it is flipped to stay on its run. Approved; list the tests it touches, old and new.
- **Turning a one-way loop round against a one-way waypoint stays refused.** Its card would say only "No route between these stops", with nothing about the waypoint. The refusal goes in T-7781, with a text for it.
- Any other changed expected value is a stop.

## 5. Done when

- Held saves, master's sim against the tree's: each line's runs, route and waypoints (run, own hop, order) the same after loading, and the saved bytes of `LRW1`, `LRW2` and `LRS1` the same after a save. `node trainworld/checks/held-saves.mjs` passes; run it on master first and quote both.
- A waypoint survives: a save from before level 72; a clip in the old frame (`convert_frame`); a paste, on its own hop. Say which existing tests cover each. Add a case to `a_waypoint_moves_the_route_and_the_save_keeps_it` or `t6488_an_old_return_track_waypoint_loads_on_the_return` where none does; no new test function.
- The five cases of section 2.
- `agent_cargo.py test --full`; `edit-work.mjs` typical and big against master in the same run, over 2% more is a stop with where it goes; gates; typecheck.
- One game run on Boston: line 94 with 5069 off, its panel and the map, one picture. After two failed runs of the game, stop and report.
- `grep` finds no `place_vias`, `set_via_runs`, `hop_vias`, `fwd_span`, `split_via_hop`, and no `hop_idx` outside the load code.
- Lines out and in, B alone. **More in than out: stop and say why.**
- `docs/track-and-service.md` "Waypoints", `docs/code-map.md`, and the code cells of R25, R52, E5, R48, R110 in `docs/track-rules.md`. No rule sentence changes.

**Safe place to stop:** the load table done and the lists in place, with the carry rule still calling `hop_vias`, all green.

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
- `trainworld/sim/src/track/wasm/platforms.rs#*`
- `trainworld/sim/src/track/wasm/crossovers.rs#build_pending_line`
- `trainworld/sim/src/track/wasm/copy.rs#ops_for`
- `trainworld/sim/src/track/wasm/order_table.rs#quickest_runs`
- `trainworld/sim/src/track/wasm/onetrack.rs#adjust_lines_for_platform_change`
- `trainworld/sim/src/track/wasm/stop_places.rs#*`
- `trainworld/sim/src/track/wasm/mend.rs#*`
- `trainworld/sim/src/track/wasm/detour.rs#check_detour_offer`
- `trainworld/sim/src/track/wasm/draw.rs#*`
- `trainworld/sim/src/track/wasm/gap.rs#*`
- `trainworld/sim/src/track/wasm/touched.rs#*`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/track-rules.md`
- `trainworld/docs/code-map.md`
