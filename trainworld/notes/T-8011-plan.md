# T-8011: the circle is what a line stores, waypoints in it

Track lead, 12-27. Second version, after `T-8011-check.md` (FAIL on four gaps, the model stands). From tree t7993's code, `T-7993-places-audit.md`, `T-7993.md`. Read, nothing run. Landing 2 of `notes/T-8011.md`: read its "The model" first. **Start when T-7993 is on master.**

**Three landings, each whole and each by its own builder.** Changed from the first version: the two lists stay as they are until the last one, so nothing can be lost by turning them into a circle while waypoints move; and there is no new save block at all.

| | What | Results that change | Who, about |
|---|---|---|---|
| A | One door: a line's stops and waypoints can only be written through one type | none | Sonnet, 2 h |
| B | Waypoints stand in the lists | one, section 3 | Opus, 3 h |
| C | The two lists become one circle, normal-line edits use it, the pairing of end copies goes | its own plan, `T-8011-plan-L3.md`, after B | Opus, 3 h |

This file is the plan of A and B. No new text, no rule row, no save level in either.

## 1. Landing A: one door

`track/circuit.rs`, new; `LineData.circuit` and `Network.line_circuit` replace `runs` and `vias`, `line_runs` and `line_vias`:

```rust
pub struct Circuit { runs: Runs, vias: Vec<Via> }      // both private
```

- **Read:** `circuit.runs()`, `circuit.vias()`, `net.line_runs(l)`, `net.line_vias(l)`. Same types as now.
- **Write:** `set_runs(runs)`, `update_runs(|runs| ..)`, `set_vias(..)`, `update_vias(|vias| ..)`. On the network `update_line_circuit(l, |net, c| ..)`, which takes the line's circuit out, hands it over with the network, and puts it back.
- Nothing is placed or checked in a door yet: `place_vias` and `set_via_runs` run where they run today. So no result can change.

**Every writer goes through one of these, whatever it does inside.** `update_runs` takes any change, so none needs a door of its own. That includes those the check found, each confirmed in the code: `set_stop_pick` (`wasm/stopchip.rs` 47-70), `turn_data` (`wasm/route_search.rs` 116-119), the clear in `net/derive.rs` 343, `save/decode.rs` 161, `net/edit.rs` 594 and 673, `wasm/rebuild.rs` 402, `passing.rs` 202, `serve_unserved`, `keep_route_stand_ins` and `seed_empty_lap1` (`world/load.rs`), `move_unserved_one_way` (`world/impact.rs`), `save/migrate_runs.rs` 198-229, `save/blocks/late.rs` 172, 302, 393, the balloon's stem (`wasm/platforms.rs` 1573), `paste` (`wasm/copy.rs` 374), `home_saved` (`world/remap.rs`), `sync_stops`. The fields are private, so the compiler finds any that this list lacks; it is not a list to trust.
Tests that write `net.line_runs[i]` use `update_line_circuit`.

**Done when:** `agent_cargo.py test --full` with no expected value changed; `edit-work.mjs` typical and big within 1% of master in the same run; gates, typecheck. `ring.rs` moves into `circuit.rs` only if that is a plain move.

## 2. Landing B: waypoints stand in the lists

Inside `circuit.rs`:

```rust
enum Entry { Stop(RunStop), Via(TrackSpot) }           // TrackSpot: piece, key, s
pub struct Circuit { laps: [Vec<Entry>; 2], runs: Runs }   // runs: laps without waypoints, written only by the doors
```

**`laps` are today's two runs, stop for stop, with the waypoints standing where trains pass them.** An open line's shared end stays in both, as now. So stops can't change by this: lines whose two ends aren't joined, a way out of one stop, an end's leaving copy with its own fields, `one` at ends and `Pin::Any` are all held as they are. A waypoint past the last station comes right after the first stop of the way back. (The circle, and what it does with those lines, is landing C: a line whose ends aren't joined keeps two lists there.)

1. **`circuit.vias(r)`** gives (hop among the run's own stops, spot) from the list. `cycle_vias`, `StopRules` and the other readers take that. The search isn't changed.
2. **The doors place waypoints.** After `set_runs` and `update_runs`: same stations in the same order, each waypoint stays at its index among them; else the carry rule. `update_vias` becomes `insert_via(run, hop, slot, spot)`, `remove_via(k)`, `spots_mut()` and `retain_vias(..)`.
3. **The carry rule**, one function of about 40 lines in place of `hop_vias`, `fwd_span`, `place_vias` and `set_via_runs`. For a waypoint between stops P and Q, by station:
   - P and Q next to each other in that order: between them, in the same run first, then in the other (this is R52); the nearest where there are several;
   - P and Q in that order with stops between them: the gap among those that adds least straight distance (`via_hop_added_m`), as today;
   - else right after P, or after the nearest stop before it that is left, in the same run.
   Order among waypoints is kept. A run left with under two stops keeps them, as today.
   **Where today refuses, it still refuses:** a one-way waypoint whose P and Q stand only the other way round in both runs answers "can't be placed", and `edited_stops` and `settle_edit` treat that as now. See section 3.
4. Taking stops off goes through the lists: `Ring` holds entries, so `recut` loses its waypoint half. `only_after` stays, with T-7993's rule for two visits that become one.
5. `split_via_hop`, the rename at `wasm/platforms.rs` 1560 and the `held` count at 540 go: a stop added after a row goes in at that gap. `MAX_HOP_VIAS` and its text stay until T-7781.
6. `remap.rs`, `rekeyed_via`, `gone_ops`, `crossovers.rs` 1191 and 1210, `copy.rs` 372: over `spots_mut()` or `retain_vias`. A pasted line renames its stations through `update_runs`.
7. A loop set to one way (T-7956, `wasm/lines.rs` 881): lap 1's waypoints go to lap 0 by the first line of the carry rule, the rest come off. One undo, as now.

**Saves: the bytes stay as they are.** `LRW1` and `LRW2` are still written and read, in the lines' rows (`via_row`). T-7782 made sure a row written is one the reader has. So no block, no level, no `save-levels` file, and older builds go on opening new saves.
**Loading, in stages, since these blocks come before `LRS1` and saves before level 72 have no runs until `migrate_runs`:** `read_lrw` puts what it reads in the network's load table (beside `load_table.lines`), as run, row, stop pair and spot. Nothing goes into a circuit then. `late.rs` 38-40 and `frame.rs` 152 change the table's; `migrate_runs` takes its rules' waypoints from there. `own_vias`, called where it is now (`world/load.rs` 162, `wasm/copy.rs` 194), empties the table into the circuits with `own_hop`. The flag `vias_in_rows` goes. `rows_at`, `via_in_run` and `vias_to_passing_run` serve old saves only: they move to `save/`.

**Deletes:** `Via.hop`, `hop_idx` and `run` outside the load table; the four functions of point 3; `split_via_hop`; `vias_in_rows`.

## 3. What a player could notice in B

- **A two-way waypoint when a line's order is turned round** stays between its two stops in the direction trains passed it, so it is on the other run afterwards, and trains take the track they took. Today it is flipped to stay on its run. Approved; list the tests it touches, old and new.
- **Turning a one-way loop round against a one-way waypoint stays refused.** The first version let it through with the line broken. But the line's card has no words for it: `route_faults` (`wasm/gap.rs`) doesn't look at waypoints, so the player would read "No route between these stops", with nothing about the waypoint. The refusal goes in T-7781, which adds that text (hers to read first).
- Any other changed expected value is a stop.

## 4. B is done when

- Held saves, master's sim against the tree's: each line's runs, route and waypoints (run, own hop, order) the same after loading, and the saved bytes of `LRW1`, `LRW2` and `LRS1` the same after a save. `node trainworld/checks/held-saves.mjs` passes; run it on master first and quote both.
- Pre-level-72 and clip cases have a test each that loads a waypoint: say which existing tests cover them, add one only where none does.
- `agent_cargo.py test --full`; `edit-work.mjs` typical and big against master in the same run, over 2% more is a stop with where it goes; gates; typecheck.
- One game run on Boston: line 94 with 5069 off, its panel and the map, one picture. After two failed runs of the game, stop and report.
- `grep` finds no `place_vias`, `set_via_runs`, `hop_vias`, `fwd_span`, `split_via_hop`, and no `hop_idx` outside the load code.
- Lines out and in over A and B together. Estimated 300 out, 230 in. **If B alone puts more in than it takes out, stop and say why.**
- `docs/track-and-service.md` "Waypoints", `docs/code-map.md`, and the code cells of R25, R52, E5, R48, R110.

**Safe place to stop in B:** after point 2 with `carry` still calling `hop_vias`, all green.

**Stops and waypoints:** after B they are in one list. What still differs is picked in T-7781 and sent in T-7783.

## 5. Landing C, outline

The two lists become one circle with two marks where both ends are joined; any other line keeps its lists. `share_ends` for open lines, `end_twin`, `pin_with_twin`, `end_pin`, `end_platform_set` and what is left of `drop_stops_where` go. First step: which held lines aren't joined after loading, and turning every joined line into a circle and back gives the same runs, with `RunStop { pin: Auto, ..arriving }` for the leaving copy (R22) and none of `cut`'s tidying of `one` and `Pin::Any`, which belongs to exact edits. R22's row goes to Anita with it. About 200 out, 60 in.

## Seen while reading, not in this task

When an exact line's ends move, moved trains and a daily timetable stay with "way out" and "way back" by number; only a full reversal swaps them (`world/ops.rs`, `reversed`). By reading; no player has met it.

## Production files

Landing A writes by name in every file that touches a line's runs or waypoints, so nothing that writes line edits runs beside it. B's are marked.

- `trainworld/sim/src/track/circuit.rs#*` (new; B)
- `trainworld/sim/src/track/ring.rs#*` (B)
- `trainworld/sim/src/track/vias.rs#*` (B)
- `trainworld/sim/src/track/runs.rs#*`
- `trainworld/sim/src/track/passing.rs#*`
- `trainworld/sim/src/track/perdir.rs#*`
- `trainworld/sim/src/track/net.rs#LineData#Network#StopRules` (B)
- `trainworld/sim/src/track/net/edit.rs#set_line_with_service#put_line_with_service#write_line_with_service` (B)
- `trainworld/sim/src/track/net/store.rs#*` (B)
- `trainworld/sim/src/track/net/service.rs#*` (B)
- `trainworld/sim/src/track/net/derive.rs#*`
- `trainworld/sim/src/track/net/cycle.rs#CycleInput#see_stops#cycle_vias#settle_runs#past_splits` (B)
- `trainworld/sim/src/track/save/decode.rs#*` (B)
- `trainworld/sim/src/track/save/frame.rs#*` (B)
- `trainworld/sim/src/track/save/blocks/mid.rs#write_lrw#read_lrw` (B)
- `trainworld/sim/src/track/save/blocks/late.rs#*` (B)
- `trainworld/sim/src/track/save/migrate_runs.rs#*` (B)
- `trainworld/sim/src/track/world/remap.rs#*` (B)
- `trainworld/sim/src/track/world/load.rs#*` (B)
- `trainworld/sim/src/track/world/reroute.rs#gone_ops` (B)
- `trainworld/sim/src/track/world/impact.rs#*`
- `trainworld/sim/src/track/wasm/vias.rs#*` (B)
- `trainworld/sim/src/track/wasm/lines.rs#*` (B)
- `trainworld/sim/src/track/wasm/platforms.rs#*` (B)
- `trainworld/sim/src/track/wasm/crossovers.rs#*` (B)
- `trainworld/sim/src/track/wasm/copy.rs#*` (B)
- `trainworld/sim/src/track/wasm/order_table.rs#*`
- `trainworld/sim/src/track/wasm/onetrack.rs#*`
- `trainworld/sim/src/track/wasm/stop_places.rs#*`
- `trainworld/sim/src/track/wasm/stopchip.rs#*`
- `trainworld/sim/src/track/wasm/route_search.rs#*`
- `trainworld/sim/src/track/wasm/rebuild.rs#*`
- `trainworld/sim/src/track/wasm/mend.rs#*`
- `trainworld/docs/track-and-service.md` (B)
- `trainworld/docs/code-map.md`
