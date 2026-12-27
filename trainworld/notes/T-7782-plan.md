# T-7782: a waypoint names the stop it follows, in its own run

Rewritten 12-26 by the track lead on tree t7727's code (T-7727 landing 2), with every fix of `T-7782-check.md` taken in (that check read the first version, before T-7864). Read, nothing run. **Start after T-7727 landing 2 is on master.** Two landings. No rule row added, reworded or removed; the code cells of R25, R52 and E5 change. No new text.

## 1. The rule

**A waypoint is stored as (run, place in that run's own stops), set only when the line's runs are written, never from its route.**

"Own stops" is `run_stop_nodes`. Today `Via.hop` and `hop_idx` count the line's displayed rows, which also list stops only the other run makes. So a waypoint is found again when rows change (`rehop_vias`) and after every route (`vias_now`), by where the path passes.

Two faults this leaves, both read in code:

- **A save can lose a waypoint** (R103). On a line that isn't running there is no path to find it by. Add a stop inside its hop: its pair is no longer side by side, `line_vias` gives gap -1 (no row) and `write_lrw` skips it. `t6022_unreachable_waypoint_breaks_line` asserts the stale pair.
- **Exact stops can show a waypoint a row off, or not at all.** `line_vias` counts in `line_stops`, which on an exact line can also list a one-way stop of the way back (`sync_stops`). `ExactStops` counts in the run's own visits.

It stays out of `RunStop` (settled in the first version, the check agrees): `autofill_in` and `edited_stops_in` need the placing rule anyway, a missed copy of a stop would lose a waypoint silently, and it needs a new save block.

## 2. Landing 1: own places (Opus, about 110 min)

Paths under `sim/src/track/`.

1. **`vias.rs` `hop_vias`** keeps its rule; its input is always a run's own list. One change, for a loop A B C A that loses A (own list B C B; an A to B waypoint must land on C to B): look for `b` from the second stop on, and for `a` up to the last but one. **Only where that finds nothing**, `b` may be the first stop (hop 0) and `a` the last (last hop). Without that second half an open line A B C D that loses A or D would search all hops.
2. **`vias.rs` `place_vias(d)`**, new: sets `d.vias` from `hop_vias` on both runs' own lists, sorted by run and hop, order within a hop kept. It leaves as they are the waypoints on a run of under 2 stops and those whose track is gone. Where nothing moved it changes nothing. Called in two places: `settle_edit`, after `set_via_runs`, and `set_line_with_service`, after `sync_stops` and `fill_exact_blanks` (rail only). `put_line_with_service` (undo) stays verbatim. `Ring::recut` (T-7864) already gives own places and doesn't change.
3. **Rows and own places, both ways, one pair of functions in `vias.rs`.** The table is the row ranges the service uses: `service_rows(&runs[0], &stops, false).1` for run 0, `return_rows(net).1` for run 1 (not `service_rows` reversed: exact and asymmetric returns have their own order).
   - row to own: the hop after the last own stop in rows 0 to `gap`;
   - own to row: rows from the one holding the hop's first stop up to the one before its second stop; of several, the one whose two stations add least distance (`via_hop_added_m`).
   - An **exact** line's hop is its own place, with no conversion: that is what `ExactStops` counts in. This fixes the second fault.
4. **Readers of rows:** `line_vias` (gap from own to row) and `write_lrw`. The bytes keep rows as places, so there is no new save level and older builds' saves load. `write_lrw` converts for exact lines too, because `read_lrw` counts in `run_stops`. If `return_rows`' list isn't the stored `line_back.stops`, use `hop_vias` on the stored list, so what is written is always a place the reader has. The skip (`?` on `position`) goes.
5. **Load, once:** `read_lrw` sets a flag on the network; `own_vias()`, new in `vias.rs`, takes it and turns every rail line's rows into own places, by index through the table (by pair only where the stored list and the table differ in length). Call it:
   - in `reload_with`, directly after `migrate_runs`, so before any `set_line` of the load;
   - in `paste` (`wasm/copy.rs`), after `home_saved(&mut src)`: a clip is decoded there and never goes through `reload_with`.

   After it, `vias_to_passing_run` works on own lists: `fwd_nodes` and `bs` become `run_stop_nodes`. `rows_at` and `via_in_run` stay for it alone.
6. **`perdir.rs` `keep_backs`**: `sync_back` stays, the `line_vias[i] = self.vias_now(l)` line goes. **`runs.rs` `sync_places`**: only `sync_back` is left, so its two callers call that. **`world/reroute.rs` `gone_ops`**: `new_vias` is the stored list without waypoints whose track is gone (E5).
7. **A place asked for from a row:**
   - `run_hop_cands` lists the run's own hops. For `after` with a pair: the nearest own hop with that pair (or its `serves` pair, for picked stand-ins); else the nearest row pair, turned into its own hop; else none, as today. Without a pair: row to own.
   - `split_via_hop` gets the own hop. On a normal line the waypoints of that hop shown in an earlier row go before the new stop, those in a later row after it, and those in the row by `slot`. Its mirror half goes: the other run's waypoints are placed by `place_vias`, by distance, as when a stop is added by a plain click.
   - The `held` count in `add_exact_stop_after_in`'s ring branch already counts own hops.
   - T-7884 folds in here: the button after D-s names D-s to L-sw, which are side by side in the run but not in the rows. Nothing extra to build.

**Settled cases**

| Case | What happens |
|---|---|
| First or last stop of an open line removed | to the new first or last hop, as today |
| Down to one stop | stored, unused, back with the second stop, as today |
| Loop A B C A loses A | A to B waypoints go on C to B. **Changed**: today they land on B to C |
| One-way loop | run 1 is empty; `set_via_runs` moves waypoints to run 0 or answers no, before anything is placed |
| Reorder A B C D to A C B D | nearest hop between its two stops. Reversed on one-way track: the other run (R52), else refused. On two-way track: the turned hop |
| A stop passed twice | place first, then the nearest same pair, as today |
| Two rows cover one own hop | the nearer row shows it; it may be one row higher or lower than before. The route doesn't change |

**Deletes:** `rehop_vias`, `vias_now`, `sync_places`, the pair searches in `write_lrw` and `line_vias`, the mirror half of `split_via_hop`, the two-list matching in `run_hop_cands`. Estimated 130 out, 85 in.

## 3. Landing 2: switching a loop to one way never refuses because of a waypoint (Sonnet, about 30 min)

Her yes, 12-24: "yes ok to take off waypoints that work in other direction".

- **`wasm/lines.rs` `set_line_one_way`**: waypoints that also work the remaining way move over, as today. The rest come off. If the line then has no route, those that moved come off too and it is tried once more. `had_ret_via` and its refusal go. `single_lap` (loading, closing a loop) keeps its test: nobody asked for a waypoint to go there.
- **From T-7833, one test:** one-way track breaks a line that has a waypoint and stops on the way back, and its old route stays stored. Turning Exact stops off, or a loop one way or both ways, loses neither. If it fails, `set_line_exact` and `set_line_one_way` ask whether the line is broken, where they ask for an empty path today.

## 4. What the player sees

- A waypoint on a line that isn't running keeps its row and survives saving.
- With Exact stops on, a waypoint shows in its own row on lines with a one-way stop on the way back.
- Taking out a loop's first stop keeps its waypoint on the stretch it was on.
- The waypoint button works after a stop whose next one is served on the way back only.
- Landing 2: a loop with a waypoint that only works the other way can be set to one way, and that waypoint comes off.

Routes don't change. Nothing here that she hasn't asked for or that isn't a fault.

**Stops and waypoints:** stops already name their place in their run; this gives waypoints the same.

## 5. Production files

Landing 1:

- `trainworld/sim/src/track/vias.rs#hop_vias#rehop_vias#vias_now#vias_to_passing_run#rows_at#via_in_run`
- `trainworld/sim/src/track/runs.rs#sync_stops#sync_kept#sync_places`
- `trainworld/sim/src/track/net.rs` (the flag), `trainworld/sim/src/track/net/edit.rs#set_line_with_service`
- `trainworld/sim/src/track/perdir.rs#keep_backs`, `trainworld/sim/src/track/world/reroute.rs#gone_ops`, `trainworld/sim/src/track/world/load.rs#reload_with`
- `trainworld/sim/src/track/save/blocks/mid.rs#write_lrw#read_lrw`
- `trainworld/sim/src/track/wasm/vias.rs#line_vias#run_hop_cands#via_slot`, `wasm/platforms.rs#settle_edit#add_exact_stop_after_in#split_via_hop`, `wasm/copy.rs#paste`
- tests: `wasm/vias_tests.rs`, `wasm/exact_tests.rs#a_switch_keeps_the_line_running`, `runs_tests.rs#t7500_staggered_one_sided_stops_keep_street_order`
- `trainworld/docs/track-rules.md` (code cells of R25, R52, E5), `trainworld/docs/track-and-service.md` ("Waypoints")

Landing 2: `wasm/lines.rs#set_line_one_way`, `wasm/vias_tests.rs`, `wasm/exact_tests.rs`, `docs/track-and-service.md`.

## 6. Tests and done

No new `#[test]`, so no rule row. Changed and added, all in tests that exist:

1. `t6022_unreachable_waypoint_breaks_line`: after `add_stop` on the broken line the waypoint keeps its piece, metre and run, and its hop is one of the two new ones (was: unchanged). **Added:** that broken line saved and loaded keeps the waypoint and its row. This must fail on master; if it doesn't in 2 runs, stop and report. Its last part calls `vias_now` directly: ask the same of `gone_ops` by an edit elsewhere on the line, the missed waypoint stays.
2. `t7500_staggered_one_sided_stops_keep_street_order`: it writes stored lists by hand and calls `vias_now`. Drop that call and give the waypoints' own places: `(0, (next, s.east), 1)` and `(1, (s.east, s.mid), 0)` (were 2 and 1). Rows from `line_vias` are the same before and after the rename.
3. `a_switch_keeps_the_line_running`: its `vias_now(l) == d.vias` line becomes: `hop_vias` on each run's own stops gives `d.vias` back.
4. **Added** to `t6040_one_way_waypoint_moves_on_reverse_or_refuses`' scene, or where it doesn't fit a loop with a stop on the way back only: a waypoint asked for after the stop before it goes in, in that hop, with the same trip as a free click on the same spot (T-7884).
5. **Added** where a loop is already built with a waypoint: it loses its first stop and the waypoint is on the closing hop. An open line of 4 loses its first, then its last: hop 0, then the last hop.
6. **Added** to an exact line with a one-way stop on the way back: `line_vias`' gap is the own hop, and a copy of that line pasted has the same waypoints in the same hops.
7. Landing 2: in `t6022_runs_once_moves_or_refuses_return_via` the switch goes in, the loop runs and the waypoint is off (was: refused). Plus T-7833's test.

Any other changed result: stop and report it.

Commands (landing 2 without the held saves and `edit-work.mjs`):

```
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full
venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
node trainworld/checks/held-saves.mjs --new <the tree's app/src/wasm/track>
node trainworld/checks/edit-work.mjs <tree> --saves typical
node trainworld/checks/gates.mjs
```

Held saves: first the same command with master's build (`trainworld/app/src/wasm/track`), since its rows change with each landing. This landing may show nothing that master's run doesn't. No approval of changed routes here. Edit work: no step higher than master.

Changelog, raw items, `--area track --fix`: "a waypoint on a line that isn't running could be lost when saving" (landing 1), "a loop can be set to one way when a waypoint only works the other way" (landing 2).

## 7. Order

- After T-7727 landing 2: it rewrites `wasm/vias.rs`, and this plan is written on its version.
- Shares `wasm/platforms.rs` with T-7778 and `wasm/vias.rs` with T-7781 and T-7805, so one at a time with those, in any order. Shares nothing with T-7760's landing 2 (app only) or T-7950.
- Changes what every load does to waypoints, so it goes into 0.6, not into the small update before it.

VERDICT: simplest
