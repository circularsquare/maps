# T-8011: one type holds a line's stops and waypoints (landing A)

Track lead, 12-27. Third version: landing A only, after `T-8011-check2.md` (PASS WITH FIXES, its points read in tree t7993's code). Nothing run. The design is `notes/T-8011.md`; B is `T-8017-plan.md`; C (one circle) is planned after B, outline at the end here.

**Start when T-7993 is on master**: `ring.rs`, `wasm/lines.rs` and `wasm/platforms.rs` are as T-7993 leaves them. Sonnet, about 2 to 2.5 h. **No result changes**: no text, no rule, no save, no expected value.

## 1. What it is

`track/circuit.rs`, new. `LineData.circuit` replaces `runs` and `vias`; `Network.line_circuit` replaces `line_runs` and `line_vias`:

```rust
pub struct Circuit { runs: Runs, vias: Vec<Via> }      // both private
```

| Door | For |
|---|---|
| `runs()`, `vias()` | reading, borrowed. `net.line_runs(l)` and `net.line_vias(l)` stay and give the same types |
| `new(runs, vias)` | building one from nothing: decode, tests |
| `set_runs(runs)`, `update_runs(\|runs\| ..)` | any change to which stops there are or their order |
| `each_stop(\|stop\| ..)` | changing stops where they stand: pick, platform, `one`, a renamed station. Never their count or order |
| `set_vias(..)`, `update_vias(\|vias\| ..)` | waypoints |
| `with_runs(runs) -> Circuit` | a copy with other runs **and the same waypoints** |

On the network, for the few that write a line in place: `set_line_runs(l, runs)`, `update_line_runs(l, |runs| ..)`, `each_line_stop(l, |stop| ..)`, `set_line_vias(l, vias)`. `update_line_runs` hands over only the runs, so code that also reads the network works out the new runs first and then sets them, and the compiler says where.

A writer that only changes fields takes `each_stop`, not `update_runs`: in B `update_runs` may move waypoints and `each_stop` never does. Nothing is placed or checked in a door: `place_vias` and `set_via_runs` run where they run today.

## 2. What the compiler can't catch

1. **A struct update that names only the runs keeps the waypoints today**: `LineData { runs, ..d.clone() }` in `net/opposed.rs` `opposed_joint`, `ring.rs` `recut`, `wasm/order_table.rs` `quickest_runs` (two), `wasm/platforms.rs` `commit_line_in` and `with_runs`. Each becomes `circuit: d.circuit.with_runs(runs)`. `Circuit::new(runs, vec![])` there would drop every waypoint. Before the report: grep `Circuit::new` outside `circuit.rs`, tests, `save/` and the bus and ferry makers; each hit says why it has no waypoints.
2. **A line taken out of the network while something reads it.** The second version had a door that took the line's circuit out during a closure, so a read of the same line in there saw an empty line. There is no such door. Don't add one, and don't `mem::take` a line's circuit in the network. (`turn_data` takes its own copy's runs: that becomes `runs().clone()`, then `set_runs`.)

`Circuit`, `runs` and `vias` have no `Default` use on a rail line outside `store.rs` `grow_lines`, `decode.rs` and `write_line_with_service`'s bus and ferry branch.

## 3. The work

1. `circuit.rs` with its doors; `track/mod.rs`; `LineData`, `Network`, `line_data`, `grow_lines`.
2. Readers, by the compiler: `d.runs` to `d.circuit.runs()`, `d.vias` to `d.circuit.vias()`.
3. Writers, each to the narrowest door in the table. The functions are below; the fields are private, so the compiler finds any the list lacks. One of the same kind that the list lacks is part of this task: name it in the report.
4. Tests that write `net.line_runs[i]` or `net.line_vias[i]` use the network's doors. Only the way they write changes.

`ring.rs` stays where it is. No other tidying in passing.

**Safe place to stop:** after `LineData` alone, with `Network` still holding the two lists, all green.

## 4. Done when

- `agent_cargo.py test --full`: no expected value changed.
- `edit-work.mjs`, typical and big, against master in the same run: within 1%.
- The two greps of section 2 are in the report. `line_runs[` and `line_vias[` are gone outside `circuit.rs` and `store.rs`.
- Gates, typecheck. `docs/code-map.md` has a line for `circuit.rs`; code cells of `docs/track-rules.md` only where a name in them is gone.
- No game run: nothing a player sees changes.

**Stops and waypoints:** both get the same doors. What still differs goes in B, T-7781 and T-7783.

## Landing C, outline (planned after B)

The two lists become one circle with two marks where both ends are joined; any other line keeps its lists. `share_ends` for open lines, `end_twin`, `pin_with_twin`, `end_pin`, `end_platform_set` and what is left of `drop_stops_where` go. First step: which held lines aren't joined after loading, and turning every joined line into a circle and back gives the same runs, with `RunStop { pin: Auto, ..arriving }` for the leaving copy (R22) and none of `cut`'s tidying of `one` and `Pin::Any`, which belongs to exact edits. R22's row goes to Anita with it. About 200 out, 60 in.

## Production files

A touches every file that writes a line's stops, so nothing that writes line edits runs beside it.

- `trainworld/sim/src/track/circuit.rs#*` (new)
- `trainworld/sim/src/track/mod.rs#*`
- `trainworld/sim/src/track/bench.rs#synth`
- `trainworld/sim/src/track/net.rs#LineData#Network#same_service#same_route#rules`
- `trainworld/sim/src/track/passing.rs#outer_plat_ops`
- `trainworld/sim/src/track/perdir.rs#keep_backs`
- `trainworld/sim/src/track/ring.rs#stays_open#ring#recut#drop_stops#drop_visits#put_in#ended_at#turn_stops#cut_at_turns#end_at_turns`
- `trainworld/sim/src/track/runs.rs#run_stands#run_visits#new_dup_refused#seed_empty_lap1#autofill_in#resplit_routed#serve_unserved#sync_stops#run_rules#asymmetric#return_rows#check_line_views#write_line_views`
- `trainworld/sim/src/track/vias.rs#place_vias#service_table#own_vias#set_via_runs#line_vias#vias_to_passing_run`
- `trainworld/sim/src/track/net/cut_off.rs#cut_off_step#cut_off`
- `trainworld/sim/src/track/net/cycle.rs#line_runs_once#made#run_stop_nodes#see#of#filled#settle_runs`
- `trainworld/sim/src/track/net/derive.rs#derive_with`
- `trainworld/sim/src/track/net/edit.rs#built_view#odd_stand#set_line_with_service#write_line_with_service`
- `trainworld/sim/src/track/net/opposed.rs#opposed_joint`
- `trainworld/sim/src/track/net/paths.rs#exact_asymmetric`
- `trainworld/sim/src/track/net/service.rs#line_tables`
- `trainworld/sim/src/track/net/store.rs#new#grow_lines#line_data#line_runs`
- `trainworld/sim/src/track/save/decode.rs#decode_read_at`
- `trainworld/sim/src/track/save/frame.rs#convert_frame`
- `trainworld/sim/src/track/save/migrate_runs.rs#keep_leg_stops#migrate_runs`
- `trainworld/sim/src/track/save/blocks/late.rs#read_ltw2#read_lxs2#read_lrs1#share_run_ends`
- `trainworld/sim/src/track/save/blocks/mid.rs#write_lrw#read_lrw`
- `trainworld/sim/src/track/wasm/bus.rs#set_bus_line`
- `trainworld/sim/src/track/wasm/ferry.rs#set_ferry_line`
- `trainworld/sim/src/track/wasm/copy.rs#lines_within#ops_for`
- `trainworld/sim/src/track/wasm/crossovers.rs#cycle_on_track#build_pending_line`
- `trainworld/sim/src/track/wasm/detour.rs#snapshot_line_hops#check_detour_offer`
- `trainworld/sim/src/track/wasm/lines.rs#*`
- `trainworld/sim/src/track/wasm/mend.rs#pins#one_way_old_loops#routed_by_game#cycle_line`
- `trainworld/sim/src/track/wasm/onetrack.rs#adjust_lines_for_platform_change`
- `trainworld/sim/src/track/wasm/order_table.rs#quickest_runs#run_seg_times#unpassed_one_way_places#find_one_way_places#Cand`
- `trainworld/sim/src/track/wasm/platforms.rs#*`
- `trainworld/sim/src/track/wasm/rebuild.rs#beyond`
- `trainworld/sim/src/track/wasm/route_search.rs#turn_data#turn_offers#stop_spread`
- `trainworld/sim/src/track/wasm/slot_price.rs#routed#price_slots`
- `trainworld/sim/src/track/wasm/stations.rs#trim_terminus`
- `trainworld/sim/src/track/wasm/stop_places.rs#*`
- `trainworld/sim/src/track/wasm/stopchip.rs#set_stop_pick`
- `trainworld/sim/src/track/wasm/vias.rs#*`
- `trainworld/sim/src/track/world/impact.rs#hold#follows#rederive_ops#diff_impact`
- `trainworld/sim/src/track/world/load.rs#reload_with#drop_no_track_stops#settle_lines#settle_exact#flip_right_hand`
- `trainworld/sim/src/track/world/put_back.rs#turns`
- `trainworld/sim/src/track/world/remap.rs#line#home_saved`
- `trainworld/sim/src/track/world/reroute.rs#gone_ops`
- `trainworld/docs/code-map.md`
- `trainworld/docs/track-rules.md`
