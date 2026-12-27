# T-8011: the circle is what a line stores, waypoints in it

Track lead, 12-27, from tree t7993's code, `notes/T-7993-places-audit.md` and `notes/T-7993.md`. Read, nothing run. Landing 2 of `notes/T-8011.md`: read its "The model" first. **Start when T-7993 is on master.** Two landings of this task, each with its own run (Opus): this file is the first, the storage, about 4 h. The second, normal-line edits on the circle, is outlined at the end and gets `T-8011-plan-L2.md` from this one's counts.

**No player sees a change from this landing**, but for the two cases in section 4. No new text, no rule row.

## 1. The rule

**`LineData` and `Network` hold one `Circuit` in place of `runs` and `vias`. A waypoint's place is where it stands in the list, and nothing else says where it is.**

```rust
enum Entry { Stop(RunStop), Via(TrackSpot) }   // TrackSpot: piece, key, s (what is left of Via)
struct Circuit {
    laps: [Vec<Entry>; 2],                     // laps[0] alone but for a loop run both ways
    marks: Option<[usize; 2]>,                 // an open line's first and last stop in laps[0]; None: laps are the runs
    runs: Runs,                                // stations only, worked out from the two above
}
```

| Line | `laps` | `marks` |
|---|---|---|
| Open, both ways | one circle, each end once | the two ends |
| Loop both ways, balloon | two laps as `runs` holds them today, closing copy kept | None |
| One-way loop, line without a way back, bus, ferry, no stops | one list or none | None |

(The word trip is taken by the service, place by the crossover code.) All fields private to the new module `track/circuit.rs` (`ring.rs` moves into it). So the compiler shows every place that writes one; there is no other way to be sure none is missed.

**Reading:** `circuit.runs()` gives what `d.runs` gives today, so station-side readers change by name only. `circuit.vias(r)` gives run `r`'s waypoints as (hop among its own stops, spot), worked out from the list: that is what `cycle_vias` hands the search. The search isn't changed.

**Writing**, four ways and no fifth:
1. `without(places)`, `insert(gap, place)`, `with(i, stop)`: change the list itself. Everything else keeps its place. `Ring`'s methods, now on places.
2. `set_marks(ends)`: `cut_at_turns`.
3. `settle(|runs| ...)`: for code that changes a stop's platform, pin or one-way mark and never the order (`settle_auto`, `fill_exact_blanks`, `pin_with_twin`, `share_ends`). A changed order or length in there is an `assert!` in tests and falls to 4 in the game.
4. `set_runs(net, runs)`: for a fill or reorder that hands over new runs (`autofill`, `quickest_runs`, `set_stops`, loops opened and closed). This is the only place a waypoint's place is worked out, by the carry rule.

**The carry rule** (in `set_runs`): a waypoint between stops P and Q (by station)
- stays between them where the new list has P and Q next to each other in that order: in the same half first, then in the other (that is R52), the nearest where there are several;
- where P and Q are there in that order with stops between them, goes in the gap among those that adds least straight distance, as today (`via_hop_added_m`). If P was an end, count from where trains arrive at it, so the gaps past it are looked at too;
- else goes right after P, or after the nearest stop before it that is left, in the same half.
Waypoints keep their order among themselves. About 40 lines for `hop_vias`' 75, `place_vias`, `set_via_runs` and `fwd_span`.

## 2. The change

1. **First, before anything is built on it:** over the held saves, every rail line's runs turned into a `Circuit` and back are the same runs, field by field. `cut` was written for exact lines: it sets an end's leaving copy to `Pin::Auto` and clears `one`. Where a normal line stores something else, say what it is. If R22 already means nothing reads it, that difference is accepted, listed; otherwise `cut` takes `exact`. No table of exceptions.
2. `track/circuit.rs` with the above. `net.rs`: `LineData.circuit`, `Network.line_circuit`; `line_runs()` and `line_vias()` stay as functions on it.
3. Writers: `d.runs = autofill(..)` and its like (about 25) become `set_runs`; `&mut d.runs` for pins becomes `settle`. `commit_runs` and `with_runs` take the line's circuit through `set_runs`, so a caller can't bring old waypoints back.
4. `set_line_with_service` keeps its fill for lines given by `stops` alone, and loses `place_vias`. `put_line_with_service` (undo) stays word for word.
5. `ring.rs` `recut`: the waypoint half goes, since they are in the list; `only_after` stays, with T-7993's rule for two visits that become one.
6. Waypoint edits (`wasm/vias.rs`): `put_line_via` and `drop_line_via` insert and remove a place. `asked_hop` turns a row into a gap. How a place is picked and priced doesn't change here (T-7781).
7. `split_via_hop` (`wasm/platforms.rs`): a stop added after a row is an `insert` at that gap, so it goes. The rename of `hop.0` at 1560 and the `held` count at 540 too.
8. Track edits: `remap.rs`, `rekeyed_via`, `gone_ops`, `crossovers.rs` 1191 and 1210, `copy.rs` 372 go over the spots with one `circuit.spots_mut()`; `copy.rs` renames stations with a `map_stations`. A spot that can't be kept is removed from the list.
9. One-way switch of a loop (T-7956, `wasm/lines.rs` 881): lap 1's waypoints go into lap 0 by the carry rule's first line, or come off. As now, one undo.
10. **Saves.** `LRS1` is written from `runs()` as today. New block `LRW3`, one list a line: lap, hop among that run's own stops, piece, slot, tenth of a metre, in trip order. It raises the save level (the app takes it from the build). `LRW1` and `LRW2` are read, never written: their rows become own hops with today's `own_vias`, `own_hop`, `via_row` and `vias_to_passing_run`, which move to `save/` with a `Via` of their own. Nothing outside `save/` knows rows but the page's `line_vias`, which keeps its six numbers and its order.
11. `Via` is gone outside `save/`. `rows_at`, `service_table`, `via_in_run` likewise.

Row numbers for the page (`via_gap`) stay: a normal line's list on the page is one list for both ways.

## 3. Work

A search asks `circuit.vias(r)` once, as it asked `hop_vias`. Candidate lines cloned in pricing carry one list more; `edit-work.mjs` typical and big show it. More than 2% over master on either is a stop, with where it goes.

## 4. What changes in results

- **R52 past its refusal.** Turning a one-way loop round so that a one-way waypoint can't be passed is refused today. It goes through now and the line shows as broken, as for a stop out of reach (Anita, 12-24: no refusal). `t6040_one_way_waypoint_moves_on_reverse_or_refuses`, first case: `set_stops` returns 0, the order is the new one, the waypoint is still there, the line is broken, undo gives it back. Approved. The test's name and the doc line "else the reorder is refused" follow.
- **A two-way waypoint when a line's order is turned round** stays between its two stops in the direction trains passed it, now on the other half. Today it is flipped to the same half. Its trains take the same track as before.
- Everything else in `vias_tests.rs`, `exact_tests.rs` and `stop_edit_tests.rs` keeps its expected values. Tests that build a `Via` or read `hop_idx` get a helper; that isn't a changed result. Any other changed value is a stop.

## 5. Done when

- Held saves, before against after: each line's runs, route and waypoints (run, own hop, order) the same after loading, and again after saving and loading. `checks/held-saves.mjs` and the save tests near this change pass.
- One save from before this build and one after, opened side by side: the same waypoint rows in the panel of three lines, one with exact stops, one loop, one with a waypoint past the end (Boston line 94).
- `agent_cargo.py test --full`, `edit-work.mjs` typical and big, gates, typecheck.
- `grep` finds no `hop_idx` outside `save/`, no `place_vias`, `set_via_runs`, `hop_vias`, `fwd_span`, `split_via_hop`.
- Lines out and in, in the report. Estimated 330 out, 230 in. **If it comes out longer than it went in, stop and say why**: that is the point of the task.
- `docs/track-and-service.md` "Waypoints" and `docs/code-map.md` say the new storage. Rule rows: only the code cells of R25, R52, E5, R48, R110.

## 6. If it can't be done in one run

Safe place to stop: steps 1 to 4 with `circuit.vias` filled from today's `Via` list, everything green. Commit nothing half way through step 10.

**Stops and waypoints:** after this they are one list. What still differs is picked in T-7781 and sent in T-7783.

## Landing 2, outline

Normal-line edits change the list, and the end pairing goes: `share_ends` for open lines, `end_twin`, `pin_with_twin`, what is left of `drop_stops_where` for open lines, `one_way_stop`'s own removals, `end_pin`, `end_platform_set`. An end is one place, so there is no second copy to keep the same. `autofill` and the R77 reorder hand over one list and two marks. R22 loses its reason: its row goes to Anita with that landing. About 200 out, 60 in.

## Seen while reading, not in this task

When an exact line's ends move, moved trains and a daily timetable set by the player stay with "way out" and "way back" by number; only a full reversal swaps them (`world/ops.rs`, `reversed`). By reading; no player has met it, so no task.

## Production files

- `trainworld/sim/src/track/circuit.rs#*` (new)
- `trainworld/sim/src/track/ring.rs#*`
- `trainworld/sim/src/track/vias.rs#*`
- `trainworld/sim/src/track/runs.rs#settle_auto#share_ends#remove_at#drop_stops_where#sync_stops#fill_exact_blanks`
- `trainworld/sim/src/track/net.rs#LineData#Network#StopRules`
- `trainworld/sim/src/track/net/edit.rs#set_line_with_service#put_line_with_service#write_line_with_service`
- `trainworld/sim/src/track/net/store.rs#line_data`
- `trainworld/sim/src/track/net/cycle.rs#CycleInput#see_stops#cycle_vias#settle_runs#past_splits`
- `trainworld/sim/src/track/perdir.rs#keep_backs`
- `trainworld/sim/src/track/save/blocks/mid.rs#write_lrw#read_lrw`
- `trainworld/sim/src/track/save/blocks/late.rs#*`
- `trainworld/sim/src/track/save/migrate_runs.rs#*`
- `trainworld/sim/src/track/world/remap.rs#*`
- `trainworld/sim/src/track/world/load.rs#*`
- `trainworld/sim/src/track/world/reroute.rs#gone_ops`
- `trainworld/sim/src/track/world/impact.rs#*`
- `trainworld/sim/src/track/wasm/vias.rs#*`
- `trainworld/sim/src/track/wasm/lines.rs#*`
- `trainworld/sim/src/track/wasm/platforms.rs#*`
- `trainworld/sim/src/track/wasm/crossovers.rs#*`
- `trainworld/sim/src/track/wasm/copy.rs#paste`
- `trainworld/sim/src/track/wasm/order_table.rs#quickest_runs`
- `trainworld/sim/src/track/wasm/onetrack.rs#*`
- `trainworld/sim/src/track/wasm/stop_places.rs#*`
- `trainworld/sim/src/track/wasm/mend.rs#*`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/architecture.md`
- `trainworld/docs/code-map.md`

It touches most line edits, so nothing else that writes `wasm/lines.rs`, `wasm/platforms.rs` or `ring.rs` should run beside it.
