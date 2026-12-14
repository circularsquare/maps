# T-6467 plan: a crossover is recognized and walked in one place

## Settled during the build (12-14, orchestrator 10; wins over the text below)
- **Deleting the far track beyond a planned automatic turnback** cuts the crossover's far link, so `host_run` rightly answers none (row 5).
  The cleanup still has to rejoin the main track, so it must not ask after the link is gone. The list of old crossovers that
  `sketch_cleanup_turnbacks` gets is made before the edit: it carries each one's host piece, read there by `crossover(xo)`, and `drop_turnback_ops`
  uses today's answer, or that one where the link is gone. No node-pair search comes back.
- `reconstruct_turnback_record` keeps returning an empty record for a crossover whose link is gone: it runs at load, and the cleanup
  happens inside the edit that cut the link, so a save holds none. If a save can hold one, stop and say how.
- **Test:** double track (and once triple) with a planned automatic turnback, delete the track beyond it: the main track is one piece, its ways as
  before the turnback, and undo brings everything back.

Written against master e3f9b24ea, from finding 4 of notes/code-health-2026-12-13-track.md. Nothing was run. Paths are
under `trainworld/sim/src/track/`. One landing, after T-6452 and T-6460.

## Model and invariant
**Invariant: only `Network::host_run(e)` decides whether single `e` is a crossover or a tail merge, which pieces it runs
beside and which way, and how far across it starts and ends. Everything else reads that answer.**

- `host_run(e) -> Option<HostRun>` in `compile.rs` replaces `parallel_host_chain` and its two wrappers. `HostRun` holds:
  - `tail`: false for a crossover (2+ tracks at both ends), true for a tail merge (2+ at one end, 1 at the other). The
    end counts decide it, so the `multi_host` flag goes and nobody asks twice.
  - `chain`: the pieces beside it from its a end to its b end, each with whether it runs the same way as the single.
  - `offs`: the two end offsets it already works out, m left looking along the single.
- Small readers of it, also in `compile.rs`:
  - `crossover(e)`: `host_run(e)` where it isn't a tail merge. `is_crossover_single(e)`: whether that is Some.
  - `HostRun::only_host()`: the host when the chain is one piece, else None. It marks every place that today handles
    only an unsplit host.
  - `crossovers_on(h)`: the crossovers whose `only_host` is `h`, as their edge ends at `h`'s a end. It filters by track
    count and far node before it recognizes anything. `is_crossover_host(h)`: whether there is one.
  - `linked_slot(c, slot, to)`: the slot on edge end `to` that the node pairs with track `slot` of edge end `c`.
  - `crossed_slots(c, h)`: the slots of `h` that crossover lands on, at `h`'s a and b ends. None if either has no pair.

**Why not store it.** The answer depends on pieces that share no node with the single (the middle of a split host), so a
stored copy would need repair after splits, joins, pair edits and deletes, and would be stale between an op and its
derive. The game once had a crossover flag on pieces and dropped it (docs/track-and-service.md "Old crossovers"). Worked
out on demand, it has nothing to keep in step and costs less than today: `is_crossover_single` now walks the chain two to
four times per call, and would walk it once.

**Why not simpler.** Sharing only the slot lookup leaves the six "wide piece between the same two nodes" searches.

## What the finding got wrong
- **`drawn_tail_merge`'s walk stays.** It runs before its single exists, and needs where to split and what comes after.
  `host_run` can only read a laid single. Only its "already a crossover or tail merge" test and its `tail_host_slot`
  lookup change.
- There are more copies than five: `crossover_host_piece`, `drop_turnback_ops` (turns.rs), `reconstruct_turnback_record`
  and `lay_turn`'s `x_host` each find the host by node pair, and `is_crossover_port` copies the length and middle test.

## Where the copies disagree today
Found by reading, not reproduced. "Split host" means the track beside the crossover is two or more pieces: a joint under
it, or a second crossover overlapping it (both are built in `t5121_multi_piece...` and `t5121_scissors_manual...`).

| # | Who disagrees | What a player would see | What the rules support | This landing |
|---|---|---|---|---|
| 1 | `check_anchor` sees a crossover only on an unsplit host; `host_run` also sees split ones | A short station can be placed on top of a crossover if a joint or another crossover splits the track there; on unsplit track it is refused | Refuse: R43 (placed or refused with a reason), and "Drawn crossovers" refuses the same overlap drawn the other way | keeps |
| 2 | `is_crossover_host`, same cause, read by `spot_on_piece_ex`, `spot_on_side_ex`, `find_piece_for_spec` | An automatic or offered crossover can be laid in the middle of an existing one. The 450 m search can also stop early at a split host | No row covers it. Precedence line 2 (existing things stay put) leans to treating every piece of the host alike | keeps |
| 3 | `crossover_host_piece` finds none on a split host, so `finalize_line_crossovers` reads the host as not built | The automatic crossover stays a blueprint on built track after Edit stops, and is not charged | Build it: `finalize_line_crossovers`'s own rule (built host, built crossover). No row | keeps |
| 4 | `reconstruct_turnback_record` and `drop_turnback_ops`, same cause | After a reload, removing that turnback leaves its stub track running both ways | Put the ways back, as an unsplit host does. No row | keeps |
| 5 | The node-pair searches take any 2+ track piece between the two nodes; `host_run` wants the one beside the single (side, length, middle). The searches also answer for a single whose links are gone | With a second double track between the same two nodes, the wrong one can count as the host (refused a station or crossover, or its ways read) | The piece beside it: the glossary has a crossover join two parallel tracks | **changes** to the piece beside |
| 6 | The host slot has no pair: `parallel_host_slot_free` refuses, `check_anchor` ignores that crossover, `reconstruct...` assumes the same slot number | A station accepted on a crossover whose track connection was edited away; a wrong slot's way put back if the pieces run opposite ways | Refuse the station, as row 1. No row for the rest | keeps each caller's fallback |
| 7 | `is_crossover_single` is true for a tail merge whose merge end also pairs with a 2+ track piece; `crossover_host_chain` says it isn't one | The same single treated as a crossover by some tools and a tail merge by others | No row or glossary line settles it. Tail merge, because the track beside it is single | **changes** to tail merge |
| 8 | `crossover_diamonds` uses slot offsets; `s_cap` and the drawn rail use stored, spread ones | The X mark can sit a few metres off the real crossing where a station pushes tracks apart | The drawn rails: R10, R4 | keeps |

- 5 and 7 change because one answer can't hold both. Both need unusual track; the comparison run below says whether any
  test or real save has one.
- **Follow-up for the orchestrator to judge (P3, about 25 min):** "Crossovers over split track work like any other", rows
  1 to 4 and 6. Goal: no station or automatic crossover lands on a crossover, and an automatic one gets built. Each
  becomes a short change at an `only_host` reader; row 2 needs a line in docs/track-rules.md. Row 1 is the one a player
  could meet. Row 8 is small enough to leave until someone reports it.
- `is_crossover_port` still calls an orphaned crossover a crossover. That is on purpose (T-6081) and stays.

## Changes
- **compile.rs**
  - `parallel_host_chain` becomes `host_run`; add the readers above.
  - `linked_onto` asks `host_run` once, then `linked_target` as now.
  - Its one-piece test (length within tolerance, middle within 0.5 m) becomes a helper `is_crossover_port` also calls.
- **capacity.rs `crossover_diamonds`**: takes `chain` and `offs` from `crossover(e)`. Its link test, offset loop and chain
  walk go; the running lengths along the chain stay.
- **net/stations.rs `check_anchor`**: loops over `crossovers_on(e)` with `crossed_slots`, skipping None.
- **wasm/crossovers.rs**
  - `parallel_host_slot_free`: the same two calls, returning None on None.
  - `crossover_at_node_info`: reads `crossover(s)`. Its `pair_on` walk stays, as it carries the two slots along.
  - `reconstruct_turnback_record`: host from `only_host`, slot from `linked_slot`, same fallback.
  - `finalize_line_crossovers`: host from `only_host`.
  - Callers of the free function `is_crossover_host` call the `Network` one.
- **wasm/turns.rs**: `drop_turnback_ops` and `lay_turn`'s `x_host` read `only_host`.
- **wasm/route.rs `drawn_tail_merge`**: one `host_run` test, and `linked_slot` for `tail_host_slot`.
- **One-line swaps**
  - "Crossover or tail merge" pairs become `host_run(..)`: net/conns.rs `pair_window`, net/derive.rs
    `crossover_pair_exempt`, net/corridor.rs `track_step`, wasm/draw.rs `resolve`, wasm/crossings.rs `drawn_added_track`.
  - net/edit.rs `s_cap` reads `tail`. Its own offsets stay: it also serves singles that aren't crossovers.
  - `crossover_host_chain` becomes `crossover`: stubturn.rs, net/cycle.rs `mirror_of`, wasm/stations.rs
    `reached_crossovers`, world/impact.rs `affected_lines`.
- **docs/track-rules.md** E32: the code column names `crossover` instead of `crossover_host_chain`.

## Deletes
- compile.rs: `crossover_host_chain`, `tail_merge_host_chain`, the `multi_host` flag, `is_crossover_single`'s body,
  `is_crossover_port`'s copy of the geometry test.
- capacity.rs: `crossover_diamonds`' link test, offset loop and direction walk.
- wasm/crossovers.rs: free `is_crossover_host`, `map_to_mid`, `crossover_host_piece`, the host search and `mid_slot`
  lookup in `reconstruct_turnback_record`.
- net/stations.rs: `map_to_host` and its port loop. wasm/turns.rs: `drop_turnback_ops`' host search.
- About 130 lines out, 70 in.

## Readers on master, from a search (`file: lines`, tests left out)
Owner of all of these after the change: `compile.rs` `host_run`. T-6460 and T-6452 move some of the numbers.
```
capacity.rs: 956 1113 1736 1991          net/stations.rs: 1212 1219
compile.rs: 495 642 649 773 780 821      stubturn.rs: 92
ends.rs: 319                             wasm/crossings.rs: 378 419 420
loops.rs: 44                             wasm/crossovers.rs: 414 429 486 493 494 526 597 885 1255 1411 1421 1631 2065 2383
net/conns.rs: 262 591 597 834 997        wasm/draw.rs: 34 54 964
net/corridor.rs: 106                     wasm/kept.rs: 1373
net/cycle.rs: 1166 1168                  wasm/lines.rs: 748 1697
net/derive.rs: 422 426                   wasm/oneway.rs: 358
net/edit.rs: 107                         wasm/route.rs: 750 751 1599 2151 2569
net/spread.rs: 1343                      wasm/service.rs: 688
net/spread/way.rs: 106 156 232           wasm/stations.rs: 1503
wasm/turns.rs: 167 670                   world/impact.rs: 237
```
- Host searches by node pair that call none of these names: wasm/crossovers.rs:1486 and 2328, wasm/turns.rs:341 and 698.
- Slot lookups: wasm/crossovers.rs:473 and 1515, net/stations.rs:1198, wasm/route.rs:831.
- Readers of `is_crossover_single`, `linked_onto`, `is_crossover_port` and `crossover_diamonds` keep their calls unchanged.
- Tests that call a deleted name (15 lines): wasm/crossover_tests.rs, mend_tests.rs, offset_tests.rs, stubturn_tests.rs,
  turns_tests.rs, tests/reach_tests.rs, world/impact_tests.rs. They switch name and keep what they check.

## The two trees it waits for
Neither changes a function this plan edits, so the only dependency is merging: start from master after both land.
- **T-6452** changes the ordinary route and its end targets in wasm/route.rs, and leaves `drawn_tail_merge` and every
  crossover call alone, in ends.rs too.
- **T-6460** changes how a line edit is committed (wasm/crossovers.rs, platforms.rs) and `line_running` (turns.rs).

## What the player will see
Nothing. Rows 5 and 7 could only show on unusual track, and the comparison run says if any test or real save has it. 

**Not asked for:** nothing.

## Edit time and derived state
- **Edit time:** no new whole-world scan, skipped cache or whole-save work. `compile_stub_turns` and `crossover_diamonds`
  scan all pieces today and still do; `find_piece_for_spec` too. Each recognition costs one chain walk or less.
- **Derived state: none.**

## Tests and done command
1. **Comparison run, then removed.** Keep the old `is_crossover_single`, `crossover_host_chain`, `tail_merge_host_chain`,
   `is_crossover_host` and `crossover_host_piece` as test-only copies, checked against the new answer on every call. Run
   the two commands below once with them in. Where they differ:
   - as row 5 or 7 describes: keep the new answer, and list the test or save in the report;
   - any other way: the new code is wrong. Fix it, not the test.

   Delete the copies, then run both commands again.
2. **One new test** in wasm/crossover_tests.rs, with the track of `t5121_multi_piece_manual_crossovers_and_node_ends`. It
   shows that `host_run` gives a split host's pieces in order with their directions, the opposite-running piece included;
   that the end offsets are the two tracks clicked; that an unsplit host's `crossed_slots` name those tracks; and that a
   split host has no `only_host`.
3. **Already covered:** diamond_tests.rs `t5121_s4_*`; crossover_tests.rs `t5121_*`, `t5148_*`, `t5181_*`, `t5294_*`,
   `t5462_*`; offset_tests.rs `t5261_*`; stubturn_tests.rs `t6141_*`; tests/reach_tests.rs `t6437_*`; turns_tests.rs.

- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (this moves what routes and capacity read)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants --ignored --nocapture`
- `node trainworld/checks/gates.mjs --change refactor`
- At landing the orchestrator runs the figure diff on the real NYC save. The goal is identical figures.
- **Stop and report** if the comparison differs in a way rows 5 and 7 don't cover and the cause isn't clear from reading.

## Production files
Plus the seven test files named under Readers, and `trainworld/docs/track-rules.md`.
```
trainworld/sim/src/track/compile.rs#parallel_host_chain#crossover_host_chain#tail_merge_host_chain#linked_onto#is_crossover_port#is_crossover_single
trainworld/sim/src/track/capacity.rs#crossover_diamonds
trainworld/sim/src/track/stubturn.rs#compile_stub_turns
trainworld/sim/src/track/net/stations.rs#check_anchor
trainworld/sim/src/track/net/conns.rs#pair_window
trainworld/sim/src/track/net/corridor.rs#track_step
trainworld/sim/src/track/net/cycle.rs#mirror_of
trainworld/sim/src/track/net/derive.rs#crossover_pair_exempt
trainworld/sim/src/track/net/edit.rs#s_cap
trainworld/sim/src/track/world/impact.rs#affected_lines
trainworld/sim/src/track/wasm/crossovers.rs#is_crossover_host#parallel_host_slot_free#crossover_at_node_info#crossover_on_side_info_net#spot_on_piece_ex#spot_on_side_ex#reconstruct_turnback_record#find_piece_for_spec#crossover_host_piece#finalize_line_crossovers
trainworld/sim/src/track/wasm/turns.rs#lay_turn#drop_turnback_ops
trainworld/sim/src/track/wasm/route.rs#drawn_tail_merge
trainworld/sim/src/track/wasm/draw.rs#resolve
trainworld/sim/src/track/wasm/crossings.rs#drawn_added_track
trainworld/sim/src/track/wasm/stations.rs#reached_crossovers
```

## Estimate
About 55 minutes, Gemini Neon. From launch to landing, the same review's finding 3 (130 lines added, 191 removed) took 23
minutes and finding 1 (176 added, 184 removed) took 46. This one is smaller but touches more files and adds the
comparison run.

VERDICT: simplest
