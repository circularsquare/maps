# T-7782: a waypoint names the stop it follows, in its own run

**Differs from the filed idea, for a reason found in the code.** notes/one-stop-model-plan.md put waypoints inside `RunStop`. That does not end simpler (section 2). This plan reaches the same goal without a new save block. No refusal added, one removed (Anita 12-24: "yes ok to take off waypoints that work in other direction"). Rule rows added, reworded or removed: 0; code cells of R25, R52 and E5 change.

## 1. Invariant
**A waypoint is stored as (run, place in that run's own stop list), set again only when the line's runs are written, never from its route.**
Today `Via.hop` and `hop_idx` count the line's displayed rows, which also list stops only the other run makes. So it is found again when the rows change (`rehop_vias`) and after every route (`vias_now`), from where the path passes.

A fault this leaves (read, not run): on a broken line there is no path, so nothing finds the waypoint again. Add a stop inside its hop and its stored pair is no longer side by side. `t6022_unreachable_waypoint_breaks_line` asserts just that. `line_vias` then gives gap -1, so the row is missing, and `write_lrw1` skips it, so **a save drops the waypoint** (against R103).

## 2. Why not inside `RunStop`
- `autofill_in` rebuilds runs from a bare station order, and `edited_stops_in` routes a loop on one. Both need `hop_vias`'s placing rule, so it could not become load-only. It is most of the code the idea meant to delete.
- R52 can refuse a reorder. `autofill_in` returns only runs, so the refusal needs a second channel.
- `share_ends`, `return_lap`, `opened`, `lap_stops` and `CycleInput.exact` copy or rebuild stops. A missed one would drop or double a waypoint silently, the T-6022 fault. Today a missed one only gives a stale hop.
- It also needs a new save block, a load buffer (`LRW1` and `LRW2` decode before `LRS1`), and edits in many of the 77 production files that read runs. I agree with the check: about 220-260 out, 250-350 in.

## 3. What changes (paths under `trainworld/sim/src/track/`)
1. **`vias.rs` `hop_vias`**: same rule, but its input is always a run's own list. One function sets a line's waypoints from it, in order of run and hop, leaving as they are those on a run of under 2 stops and those whose track is gone.
2. **Two callers**: `settle_edit` after `set_via_runs`, and `set_line_with_service` once the runs are final. Every edit and load repair writes there. Undo (`put_line_with_service`) stays verbatim. The searches keep calling `hop_vias`, which then finds the exact place first.
3. **Own place to row**: one function in `vias.rs`, from `service_rows`. Where a hop covers several rows, it takes the row nearest the waypoint. The API's `line_vias`, both save writers and the slot asked for from a row use it.
4. **`world/reroute.rs` `gone_ops`**: only takes out waypoints whose track is gone (E5). `perdir.rs` `keep_backs` stops touching waypoints.
5. **`wasm/vias.rs` `run_hop_cands`, `wasm/platforms.rs` `split_via_hop`**: list and split the run's own hops. A row pair from the app goes through `hop_vias`. If T-7727 B has landed, the first is its list of candidate lines.
6. **`wasm/lines.rs` `set_line_one_way`**: switching to one way never refuses because of a waypoint. Those that also work the remaining way move over, as today. The rest come off. If the line then has no route, those moved come off too and it is tried once more. `single_lap` (load and closing a loop) keeps its test, since nobody asked for a waypoint to go there.
7. **From T-7833 (folded in 12-26):** one test. One-way track breaks a line that has a waypoint and stops on the way back, and its old route stays stored. Turning Exact stops off, or a loop one way or
   both ways, then loses neither. If the test fails, `set_line_exact` and `set_line_one_way` ask whether the line is broken, where they ask for an empty path today.

**Settled against the code:**

| Case | What happens |
|---|---|
| First stop of an open line removed | its waypoints go to the new first hop, as today |
| Last stop removed | to the new last hop, as today |
| Down to one stop | they stay stored, unused, and return with the second stop, as today |
| Loop A B C A loses A | A to B waypoints go on the closing hop C to B. **Changed**: today B's first copy wins the tie and they land on B to C. `hop_vias` looks for "before b" from the second stop on, and "after a" up to the last but one |
| One-way loop | run 1 is empty; `set_via_runs` moves waypoints to run 0 or answers no, before anything is placed |
| Partial reorder (A B C D to A C B D) | hop still forward: nearest hop between its two stops. Reversed on one-way track: the other run (R52), else refused. Two-way: turned hop |
| Stop passed twice, exact line | place first, then the nearest same pair. Left as today: removing the first B of A B C B D can put a two-way B to C waypoint on C to B |
| Exact lines | the row is the run's own place, so nothing converts except one-way return stops |
| Loading | `LRW1` and `LRW2` stay as they are, with rows as places, so decode order doesn't matter and older saves need no new path. `vias_to_passing_run` still compares with rows, then every line's waypoints are set by step 1. Load-only from then on: `rows_at`, `via_in_run` |

**T-7884 folds in here (track lead, 12-26).** On a loop where a stop K is served on the way back only, the waypoint button after D-s is refused, while Shift+click on the same track works. The button names the run's own hop, D-s to L-sw; `run_hop_cands` looks for those two side by side among the rows, and the rows list K between them (read in code, not traced). Step 5 lists the run's own hops, so the pair is found. Nothing extra to build. No fix of its own before this: it would be written into the matching this plan deletes, Shift+click does the job until then, and no player has reported it.
Test, added in `t6040_one_way_waypoint_moves_on_reverse_or_refuses`' scene or, if it doesn't fit there, Anita's Krakow line: a loop with a stop on the way back only, a waypoint asked for after the stop before it, on the way out: it goes in, in that hop, and gives the same trip as a free click on the same spot.

## Readers (grep, non-test)
- `hop`, `hop_idx`: vias.rs; wasm/vias.rs:64,69,148-165,247-265,314-324; wasm/platforms.rs:529-541; wasm/copy.rs:368; net/cycle.rs:1913; save/blocks/mid.rs:957-961,999,1429-1436,1481. Owner after: `vias.rs`.
- `hop_vias` through `cycle_vias`: net/cycle.rs:190,1508; perdir.rs:568; runs.rs:958; wasm/platforms.rs:623
- `set_via_runs`: wasm/lines.rs:55,834; wasm/platforms.rs:790. `rehop_vias`: runs.rs:1378. `vias_now`: perdir.rs:622; world/reroute.rs:445

## Deletes
`rehop_vias`, `vias_now`, the search for the pair in `write_lrw1`, `write_lrw2` and `line_vias`, the mirror half of `split_via_hop`, the two-list matching in `run_hop_cands`, and the waypoint refusal in `set_line_one_way`.
**Lines, estimated: 125 out, 70 in.** Tests about 30 in.

## What the player will see
A waypoint on a line that isn't running keeps its row and survives saving. A loop with a waypoint that only works the other way can be set to one way, and that waypoint comes off. Taking out a loop's first stop keeps its waypoint on the stretch it was on. Where a stop is served one way only, a waypoint may show one row higher or lower than before. Routes don't change.
**Not asked for:** nothing.

## Edit time and derived state
No scan or search added; placing runs once per write over at most a few waypoints. Two path matches per affected line after each edit go. Derived state: none added; one repair after routing removed.

## Production files
- `trainworld/sim/src/track/vias.rs#hop_vias#rehop_vias#vias_now#vias_to_passing_run#set_via_runs`
- `trainworld/sim/src/track/runs.rs#sync_stops`
- `trainworld/sim/src/track/net/edit.rs#set_line_with_service`
- `trainworld/sim/src/track/perdir.rs#keep_backs`
- `trainworld/sim/src/track/world/reroute.rs#gone_ops`
- `trainworld/sim/src/track/save/blocks/mid.rs#write_lrw1#write_lrw2`
- `trainworld/sim/src/track/wasm/vias.rs#put_line_via#line_vias#run_hop_cands#via_slot`
- `trainworld/sim/src/track/wasm/platforms.rs#settle_edit#add_exact_stop_after#split_via_hop`
- `trainworld/sim/src/track/wasm/lines.rs#set_line_one_way`
- `trainworld/sim/src/track/wasm/vias_tests.rs#t6022_unreachable_waypoint_breaks_line#t6022_runs_once_moves_or_refuses_return_via#t6040_one_way_waypoint_moves_on_reverse_or_refuses`
- `trainworld/docs/track-rules.md` (code cells of R25, R52, E5), `trainworld/docs/track-and-service.md` ("Waypoints")

## Tests and done
No new test, so no rule row. Fixtures are the three tests' own. Two changed results: after `add_stop` on the broken line the waypoint keeps its piece, metre and run, and its hop is one of the two new ones (was: unchanged); the one-way switch goes in, the loop runs and the waypoint is off (was: refused). Added in the same tests: that broken line saved and loaded keeps its waypoint and row; the two-way loop loses its first stop and still passes the waypoint. Any other changed result: stop and report. If the save loss doesn't show on master in 2 runs, report it.
- `C:/Users/anita/projects/maps/venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, then `node trainworld/checks/track-rules.mjs`
- `C:/Users/anita/projects/maps/venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/held-saves.mjs --new <the tree's app/src/wasm/track>` (about 10 min): no line fails that passes on master. No approval of changed routes in this task.
- `node trainworld/checks/edit-work.mjs <tree> --saves typical`: no step higher than master.

Changelog: one item (one-way switch) and one fix (waypoint lost on save). Estimate: 110 min, a guess (T-6488 changed 208 lines in, 148 out in the same code). Builder: Opus, since a wrong hop is quiet.

## Order, weighed once
| | T-7727 B | This | Total |
|---|---|---|---|
| (a) B first | 100 min | 110 + about 15 fitting its candidate list | 3.75 h |
| (b) this first | about 90 min | 110 | 3.3 h |

**(a).** The 25 min saved by (b) is less than what waiting costs. This version undoes little of B: its candidates are whole lines either way. **In the next update: B only.** This one changes what every load does to waypoints, so it lands right after that update. Step 6 alone (about 25 min) can go in earlier. T-7781 needs B, not this, since the app still gets rows; T-7783 the same.

VERDICT: simplest
