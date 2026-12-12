# T-6197 plan: fewer tracks off any track end carry on, at a station's node too (R66)

**Mid-build calls (orchestrator 23, 12-12), from the two Code-written reviews (artifacts/trainworld/claude-reviews/t6197.md, t6197-2.md), both "not a PLAN CHANGE":** (1) `route.rs` keeps the pick across `end_station_shift`, remapped onto the stub, as the widen branch already does. (2) `draw.rs#branch_end`'s two-port arm at a plain joint checks the station clearance of both pieces meeting there, with only the picked tracks' partners counting across the joint; a click near the joint resolves to the joint so it meets the same check (otherwise the same branch lands 2 m past the platform from a click a little to one side). Both are part of this landing; no other rule changes.

Revised 12-11 after Neon's check (notes/T-6197-check.md, PASS WITH FIXES): all four of its points hold against master
and are folded below, each marked "(check)". Written by a read-only planner against master with T-6183 landed
(`joins_only_loose_tracks`, draw.rs:925); nothing run. Paths under `trainworld/sim/src/track/`.

## Simplest model and invariant
- Invariant (R66, E29), her 12-11: **a piece drawn off a track end carries on when every track it would join there ends
  loose; only a piece joining a track that already carries on is a branch, and only a branch slides.** The same rule
  whether the end node is a station or not: to a player there is no difference.
- One decision, made once, at the top of `branch_end` (before `net.spread_all()`, draw.rs:1004, so a carry-on end
  skips building it (check)), on the node the route would leave from: `split_room(net, end, toward)` (it returns
  `End::Node` ends as they are, and turns an edge click within `SPLIT_ROOM` of a plain joint or bare end into that
  node). If that node passes `joins_only_loose_tracks`, the end is returned unchanged. Nothing stored.
- What really differs at a station node, kept separate and nothing else:
  - **Where a branch slides to**: past its platform and spread curve (`from_node_station`'s target). Kept.
  - **At most two ports** (`StationJunction`, net/stations.rs:1057). (check) The top decision skips a station node that
    already has two ports (`station(j) && node_ports[j].n >= 2`): it cannot take a third, and `end_station_shift`
    (draw.rs:78, `p.n != 1`) only moves a one-port station. Such an end slides as today instead of being refused.
- (check) **What players hit today, by reading:** a station placed with the station tool's template on a quad's dead end
  is an anchor on the piece (`anchor_clear_of`, wasm/stations.rs:957, called :706), its dead end a plain node: T-6183's
  case, already fixed. A node station at a dead end (`add_station` with no template, clockEdits.ts:247, or older saves)
  is moved back to its platform's middle by `end_station_shift` on the first piece (route.rs:1198), so the second
  piece starts at a plain joint: also T-6183's case. So this landing is mainly the fold to one rule (kind `refactor`);
  the only newly carried-on shape is a slide that runs into a one-port station's end node (below).

## Changes (wasm/draw.rs)
- `joins_only_loose_tracks`: also true when `bundle_pick` gives nothing because the one piece across has `<= tracks`
  tracks and none of its tracks at that node has a partner (a double off a double end, or wider), the "nothing ahead,
  extend as it is" decision. Keep T-6183's pick guard (a pick on a piece not among the joined ones is a branch request).
- `branch_end`, first lines: `if let End::Node(j) = split_room(net, end, toward)`, `j` not a two-port station (check),
  and `joins_only_loose_tracks(..)`: `return Ok((end, None))`.
- `slide_from_edge`: a slide that reaches its station's end node (`crosses_end && station(end_n)`, draw.rs:1110-1111)
  returns `Err(End::Node(end_n))`; the two callers (two-port arm, `End::Edge` arm) answer `Err(n) => return
  branch_end(net, n, toward, pick, tracks)`, so that node gets the same top decision. One level deep: the station arm
  never slides into another station end.
- (check) Station arm: keep `None => return Ok((End::Node(n), None))` as the fallback (no `.unwrap()`):
  `from_node_station` can still give None after the top check said no (no heading to `toward`, `tracks == 0`, a pick on
  another piece, or its `node_heading` side test disagreeing with `bundle_pick`'s piece headings, conns.rs:590).
- `branch_end` doc comment: one sentence for the rule at the top.

## Readers, from a search (master, T-6183 landed)
| Thing | Readers | Owner |
|---|---|---|
| `branch_end` | wasm/route.rs:699, :701 (preview ends), :1129, :1137 (`route_op_as`) | wasm/draw.rs:954 |
| `split_room` | route.rs:700, :702, :1130, :1144; draw.rs:1166 (T-6183's Edge guard, goes); new call at the top | draw.rs |
| `joins_only_loose_tracks` | draw.rs:1138 (two-port arm), :1167 (`End::Edge` arm): both go | draw.rs:925 |
| `from_node_station` | draw.rs:1111 (`slide_from_edge`), :1121 (station arm) | `branch_end` closure, :1074 |
| `slide_from_edge` `Err` | the two-port arm and `End::Edge` arm's `Err(keep) => return Ok((keep, None))` | `branch_end` closure |
| `bundle_pick` / `has_track_partner` | draw.rs `end_pick`; net/spread.rs:878 | net/conns.rs:579, :971 |

## Deletes
```
- draw.rs branch_end two-port arm: the joins_only_loose_tracks call (T-6183, :1138)
- draw.rs branch_end End::Edge arm: the split_room + two-port + joins_only_loose_tracks block (T-6183, :1166-1172)
- draw.rs slide_from_edge: `from_node_station(end_n).ok_or(End::Node(end_n))` (re-enters branch_end instead)
```

## What the player will see
Nothing new in the usual shapes: a quad ending at a station (placed with the station tool) already carries on as two
doubles or four singles since T-6183, and a node station at a dead end moves back on the first piece. Newly: a click on
a station's platform that slides into its one-port end node carries on there under the same rule. No new text. No
changelog item (check: the shapes players reach were fixed by T-6183).

## Edit time, derived state
One `bundle_pick` and up to `tracks` `has_track_partner` reads per route end at a node, two per preview, before
`spread_all`. No scan, no cache. Derived state: none.

## Production files
- `sim/src/track/wasm/draw.rs#branch_end#joins_only_loose_tracks`
- `sim/src/track/wasm/spread_tests.rs#t6197_fewer_tracks_carry_on_off_a_station_end_either_way`
- `docs/track-rules.md` R66 (Code: `branch_end`'s one check at the leaving node; Check adds t6197);
  `docs/track-and-service.md` "Branching from a station" (one clause: at a station's node or a plain joint alike)
- (check) **T-6189** (notes/T-6189-plan.md) also edits `draw.rs#branch_end` (`branch_slots`) and adds `pick_window`, and
  is running first: not in parallel. T-6197 launches after T-6189 lands and rebases onto master.

## Test, done command
- (check) New `t6197_...`, modelled on `t6183_...`, two fixtures, the two ways a quad ends at a station:
  (1) the station tool's: `add_station_as(1, nb, .., TEMPLATE_ISLAND, 4, ..)`, which anchors it on the piece;
  (2) a node station: `add_station(1, nb, ..)` (no template, `pick.room` false). For (2), assert the first piece moves
  the station back (`end_station_shift`) and record the node the second piece starts at.
  - Case A, two doubles: first aimed at slots 0-1 (`set_route_join`), second with `set_route_pick` on slots 2-3 (key,
    key2) from the end node. Laid, no issues, same start node, each track's `track_partner` is quad slot 2 or 3.
  - Case B, four singles: `set_route_pick` slot 0, 1, 2, 3, each to its own point 600 m on; each partners its slot.
  - Case C: a double picked on the first double from that node slides past the curve or is `BranchNoRoom`, never laid
    at the node.
  - Case D: fixture (2) before any piece, the second double clicked on the platform 3 m short of the station node,
    heading out: starts at the station node (the slide re-entry).
- Expected on master before the change: A-C pass in both fixtures (via T-6183); D passes too (`from_node_station`
  gives None at a one-port end). The test guards the fold; a failure on master is a stop-and-report.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6197`, then `test` (changed modules), `test t6183`,
  `test t6115`, `test t5880`; `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change refactor`.
  Budget: Rust tests only; no game run, no benchmarks.
- **Stop rule**: first unexpected failure, before or after the change: stop and ask.

## Estimate
About 30 changed lines in draw.rs (net fewer than T-6183's) plus about 150 test lines: **40-45 min**, Gemini Neon.
Similar: T-6183 plan (fix path 60-75 min with wording), T-6146 27 + 6 min.

VERDICT: simplest (one decision at the leaving node replaces T-6183's two per-arm calls; the station arm keeps only
its slide target, its fallback, and the two-port limit)
