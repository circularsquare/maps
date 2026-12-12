# T-6315 plan: a terminus fits at a track's end and lengthens back from it (E14 widened, E31)

**Second mid-build call (12-12 14:55, orchestrator 11, on the Opus review claude-reviews/t6315.md):** the PLAN CHANGE is
accepted: E32 moves a crossover only while automatic crossovers are on (`turnbacks_enabled()`); with them off the
lengthen refuses at the junction as before, since the player's setting wins. Add the review's `old_xos` cleanup (as
`apply_offer_inner`) so crossovers the relaid lines stop using go. Fix the review's other findings.

**Mid-build call (12-12, orchestrator 11, from notes/T-6315-design.md):** the resize test keeps automatic crossovers on.
A platform edit that reaches a planned (unbuilt) crossover the game laid takes it up and lays the line's crossovers
again past the new platform end, in the same batch, one undo step (design section 3: `lengthen_op` sketches
`drop_turnback_ops`, then `lay_line` per affected line; `apply_offer_inner` is the template; `platform_cost` goes the
same path). The test's expected results are the design's (300 m accepted, tip 3 m from the end, crossovers past the
new end by position, one undo restores, shortening leaves the crossover, built crossover still refuses with
`PlatformRoom:Junction`). A built crossover keeps refusing until Anita answers otherwise. New rule row E32 goes to her
as wording; the build doesn't wait.

Written 12-12 against master f8bcbf631 by an Opus planner, read only; nothing was run. Paths are under
`trainworld/sim/src/track/` unless they start with `trainworld/`. Rows: E14 and E31 (her approved wording, 12-12), R42,
R43, R41, R8. Diagnosis: notes/T-6315.md.

## Simplest model and invariant
- **One rule, stored nowhere new: a platform that reaches a loose track end is an end station's, and an end station's
  platform keeps its tip where it is against that end.** "Reaches" is measured by the platform's own walk
  (`Network::platform_walk_from`, the walk R41/R42 already use), so a loose end past a joint the platform runs across
  counts the same as one on the clicked piece.
- **Placing (E14).** A click whose walk stops at a loose end (`Meets::End` at a node with one port and no station)
  within `platform_clear` (half the platform + 1 m, the R42 refusal boundary) is a click on that end node. The end node
  path already exists and is unchanged: `anchor_clear_of` (2+ tracks: joins pieces back from the end, anchor with its
  tip `END_PAD` = 3 m short of the end) or a node station on the end (single track). Today only clicks within 5 m of
  the clicked piece's own end take it (`bare_end_at`'s `5.0`).
- **Lengthening or shortening (E31).** An anchor whose walk, reaching half its platform + `END_PAD` + 1 m, stops at a
  loose end keeps its tip-to-end gap: its middle moves along its home piece away from the end by half the change
  (toward it when shortening). Its node point and every platform's `Where::Mid` are written together in one op, as a
  dragged anchor's are (`slid_inner`). Node stations on an end already grow back from it (`lengthen_op`'s joins).
- **Invariant:** no station click is refused for a loose end its platform would reach, and a platform edit never
  moves the tip of a platform that ends at a loose end.
- **Why nothing simpler works.** Extending the track's end adds rails the player didn't draw and pays for them (0.4
  never did). Widening `bare_end_at`'s 5 m alone misses the end past a joint and leaves the ghost under the pointer
  while the station lands at the end. Keeping the middle and refusing is today's bug. Storing an "end station" flag
  would need repair after every track edit at that end; the walk already answers it.

## Changes
- **net/stations.rs `loose_end_reached(piece, s, keys, reach)`** (new, beside `platform_walk_from`): the walk from
  (`piece`, `s`) on `keys` out to `reach`; the side whose stop is a loose end (one port, no platform), with that node and
  its distance (`stop.covered`); the nearer one when both sides stop at loose ends. None otherwise.
- **wasm/stations.rs `END_PAD`** (const, 3 m): `anchor_clear_of`'s `3.0`, named, read by `end_mid` and `end_kept_op`.
- **wasm/stations.rs `bare_end_at(e, s, platform)`**: `loose_end_reached(e, s, all of e's track keys,
  platform_clear(platform))`'s node. The `5.0` goes.
- **wasm/stations.rs `station_ops_with`**: with `route` None, a part `bare_end_at` answers becomes `(u32::MAX, n)` right
  after the `beside_level` step, so it takes the existing node branch; the bare-end block after it goes (Deletes). The
  node branch's `unjoin_near` becomes `unjoin_near_after(.., &ops)`, as the deleted block had. A free station (`route`
  Some) never converts: it lays its own track (station_tests.rs:130, the "too short" free station, must stay refused).
- **wasm/stations.rs `end_mid(len, at_b, platform)`** (new): `anchor_clear_of`'s middle formula (pad `END_PAD`, or
  centred on a piece shorter than the platform + 2 m), one copy, read by `anchor_clear_of` and `planned_mid`.
- **wasm/stations.rs `planned_mid`**: after the `beside_level` check, where `bare_end_at(p, sp, platform)` answers,
  the middle is where the station will land, moved along `p` away from the end by half the platform + `END_PAD` minus
  the walk's distance, clamped to `p`. So `station_pick_with`, `preview_way_for` and the wedge rows (all three readers)
  draw the ghost against the end, and the app's `mergeSpot` moves the box there (it already does for `beside_level`).
- **wasm/stations.rs `end_kept_op(node, d)`** (new) and **`lengthen_op`**: first, before the "not longer" return, an
  anchor whose `loose_end_reached(home, mid, keys, old half + END_PAD + 1)` answers and whose platform changes goes
  through `end_kept_op`: new middle = old middle moved away from the end by (new - old) / 2. On the home piece: the
  moved-anchor op. Off it: `unjoin_near_after(home, mid, |shift| + 1, &[])` first (the joined piece keeps the home id;
  read the station's platforms and the middle's chainage from the sketched joins), then the same op on the joined
  piece. Still off it (a joint that can't be joined, e.g. a speed limit change), or the new middle would pass another
  anchor's middle on the home piece (it would change the lines' cut order): refused, `PlatformRoom` naming that joint or
  station, with the longest platform that keeps the middle on the piece. `lengthen_op` returns a `Result`;
  `set_station_props` refuses with its issue; `platform_cost` counts an `Err` as 0. Non-end anchors return unchanged,
  as today, and are refused by `check_anchor` as today.
- **wasm/edits.rs `anchor_moved_op`** (new, from `slid_inner`'s tail): node point (`geom::pos_at`), level
  (`level_of(height_at)`) and every `Where::Mid` set to `s`, one `Op::Batch`. `slid_inner` and `end_kept_op` call it.
- **app/src/map/stationSnap.ts `layoutIssues`** (the page's first guess, T-695): an edge candidate whose short side
  meets a loose end (`End`) takes the guess for that end node instead (`layoutIssues({ kind: "node", node }, ...)`), the
  same conversion as the sim's. Without it the ghost flashes red before the worker's answer.
- **Docs:** track-rules.md E14 code and check columns (`bare_end_at`, `loose_end_reached`, `planned_mid`,
  `layoutIssues`; the new test), E31 code and check columns (`lengthen_op`, `end_kept_op`; the new test), R42's check
  column (the End refusal now asserted by reach_tests `a_platform_lengthens_past_a_clicked_node`). ui-building.md
  :809-819 ("a click within 5 m of a loose end" becomes the reach rule; one sentence that lengthening an end station
  keeps its end). track-and-service.md :90-97 (the 5 m sentence, same change).

## Deletes
- wasm/stations.rs `station_ops_with`: the bare-end block (its own `anchor_clear_of`, `one_for_node`,
  `unjoin_near_after` and station push), folded into the node branch.
- `bare_end_at`'s 5 m; `anchor_clear_of`'s inline middle formula (now `end_mid`); `lengthen_op`'s "anchors need no
  joins" early return for anchors at a loose end (other anchors keep it).

## Readers, from a search (file:line on master)
| Thing | Readers | Owner |
|---|---|---|
| `bare_end_at` | wasm/stations.rs:740 (`station_ops_with`); new: `planned_mid` | wasm/stations.rs |
| `anchor_clear_of` | wasm/stations.rs:706 (node branch), :741 (bare-end block, goes) | wasm/stations.rs |
| `planned_mid` | wasm/across.rs:391 (`station_pick_with`); wasm/stations.rs:461 (`preview_way_for`); wasm/wedge.rs:724 | wasm/stations.rs |
| `lengthen_op` | wasm/stations.rs:1261 (`set_station_props`), :1694 (`platform_cost`) | wasm/stations.rs |
| `set_station_props` / `platform_cost` | app/src/workers/clockEdits.ts:283, :285 / app/src/workers/clockQueries.ts:40; tests reach_tests.rs:234, :243, :263 | wasm/stations.rs |
| `platform_walk_from` (read, unchanged) | net/stations.rs:1144, :1306, :1334, :1398, :1420, :1445; wasm/stations.rs:866; wasm/draw.rs:1128; wasm/polylines.rs:517, :701 | net/stations.rs |
| `slid_inner` (tail shared) | wasm/edits.rs:894 (`anchors_slid`) | wasm/edits.rs |
| `unjoin_near_after` (read) | wasm/stations.rs:762 (goes), :1420, :1643; world/join.rs:117 | world/join.rs |
| `layoutIssues` | app/src/map/stationTool.ts:914, :964; trainworld/checks/t671-station-snap-check.mjs:86, :89, :108, :117-120, :141 | app/src/map/stationSnap.ts |
| `danglingEndSnap` (unchanged: past-end clicks already arrive as node clicks) | app/src/map/trackSnap.ts:179 | app/src/map/trackSnap.ts |
| rule rows | docs/track-rules.md:106 R42, :108 E14, :165 E31; docs/ui-building.md:809-819; docs/track-and-service.md:90-97 | docs/track-rules.md |

## What the player will see
1. Station tool over double track, the pointer anywhere a platform would run into the end of the track: the blue ghost
   sits against the end, 3 m short of it, and a click puts the station there. Before, the ghost was red: "platform
   would run past the end of the track". Single track: the station goes on the end, its platform back from it, as a
   click on the end itself does today. The same when the last bit of track was drawn as a separate piece.
2. Past the end (up to 30 m, Ctrl off): unchanged, the station goes against the end.
3. The platform stepper on such a station: + makes the platform longer back along the track; the end against the
   buffer stays put, and the box and its S-curves move back with the rest. - shortens it from the back. A constructed
   station is charged for the added length as any lengthening is.
4. Refused only when the longer platform's back would meet a junction, another station, or a joint it can't run on
   across: the usual tag, red dot and "only room for N m".
5. A station whose platform stops more than 4 m short of the end lengthens both ways as today, and is refused at the
   end as today.
6. Known limit: where the last piece is shorter than half the platform, the ghost may show short of where the station
   lands (the joined piece isn't drawn yet). The station still lands against the end.
7. No new text. Changelog (area track, `--fix`, `--note "fixes T-5793/T-5127 regressions"`): "A station clicked near
   the end of a track goes against the end again, and its platform lengthens back from the end."

## Moves routes?
No. No path changes: an end station's middle slides along its own piece without passing another station, and joins
keep every line on the same track. A lengthened end station's stop point and catchment move back by half the change,
for that station only, as any platform edit moves them. Nothing changes on load; no NYC figure diff needed.

## Edit time and derived state
- One platform walk (a few hops) per click, hover candidate and platform edit, plus at most one sketch of joins per
  lengthen; no scan of the world, no loop over stops or lines, no cache skipped.
- Derived state: none new. The anchor's node point and its platforms' middles are both stored already and are written
  together by `anchor_moved_op`; the spread follows the platform edit (R8).

## Tests (wasm/tests/reach_tests.rs; fixture by the player's path as `a_station_near_a_bare_end_goes_on_the_end_...`
## there: `add_route` with `free_at`, a second `add_route` from `route_end()` for a joint, `add_station_as` with
## `TEMPLATE_SIDE` and the pointer, `set_station_props` for the stepper)
- **Step 1, before any production edit, on unfixed code** (premises): the click and the lengthen below are refused
  with `PlatformRoom:End`.
- `t6315_click_short_of_a_loose_end_places_an_end_station`: double track 0-3000 m; a 200 m station clicked 40 m from
  the end at 0: placed, an anchor, its walk stops at the end node with tip gap `END_PAD` (to 1 mm), one undo removes
  it. `preview_station_pick` at the same point: ok, and the picked track's middle in its rows is the placed middle.
  Again with the track drawn 0-30 m and 30-3000 m (joint at 30) and the click at 60 m: placed against the end.
- `t6315_end_station_keeps_its_end_when_lengthened_or_shortened`: a 100 m station placed by clicking the end node
  (`add_station_as` kind 1, as the app's past-end snap sends it, so the premise runs on master), a line ending at it; a
  joint at 150 m from the end (two `add_route`s). `set_station_props` to 300: accepted, tip gap unchanged to 1 mm,
  middle moved 100 m, pieces joined across the 150 m joint, the line valid and still ending at the station over the same
  track (same length to 1 m). Back to 100: gap unchanged. A junction at 250 m from
  the end, then 500: refused `PlatformRoom:Junction` with a room figure. Constructed: `platform_cost` for 100 to 300
  equals a mid-track station's (3 km from either end) on the same track.
- **Expected to change:** reach_tests.rs `platform_room_refusals_name_what_is_reached`, its first case (a 200 m
  station clicked 60 m from the end) now places: assert it lands against the end; R42's End refusal stays asserted by
  `a_platform_lengthens_past_a_clicked_node`. trainworld/checks/t671-station-snap-check.mjs :89 and :108 (the guess 60
  m from dead end 41) become node 41's guess (`[]`); add one assert there: with `platNext` blocked and a 400 m
  platform the edge spot's guess is node 41's `PlatformRoom:Joint:42`.

## Stop rules
- A premise fails on unfixed code: stop, report what it got.
- Any other existing test fails (station_tests.rs:130 free station, `t5127_*`, trackflip_tests.rs
  `t4765_a_lengthened_anchor_keeps_its_track`, passloop lengthening included): stop and ask with expected and got;
  never edit it first.
- The ghost check in the new test can't agree with placement on a single piece: stop and report; don't widen it to the
  short-piece case.

## Done commands and budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6315 -- --nocapture`, then
  `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`; `node trainworld/checks/t671-station-snap-check.mjs`;
  `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change fix`.
- Budget: "App logic" (the guess is app code): typecheck plus 1 game run on the tree's own Vite after
  `agent_cargo.py wasm`, through `node trainworld/checks/play.mjs`: double track drawn, station tool hovered 40 m from
  its end (ghost blue, against the end; one screenshot), clicked, stepper + twice (end stays). No benchmarks.

## Production files (for `--files`)
- trainworld/sim/src/track/net/stations.rs#loose_end_reached
- trainworld/sim/src/track/wasm/stations.rs#END_PAD#bare_end_at#station_ops_with#end_mid#anchor_clear_of#planned_mid#lengthen_op#end_kept_op#set_station_props#platform_cost
- trainworld/sim/src/track/wasm/edits.rs#slid_inner#anchor_moved_op
- trainworld/app/src/map/stationSnap.ts#layoutIssues
- trainworld/sim/src/track/wasm/tests/reach_tests.rs#t6315_click_short_of_a_loose_end_places_an_end_station#t6315_end_station_keeps_its_end_when_lengthened_or_shortened#platform_room_refusals_name_what_is_reached
- trainworld/checks/t671-station-snap-check.mjs
- trainworld/docs/track-rules.md, trainworld/docs/ui-building.md, trainworld/docs/track-and-service.md

## Overlap
- **T-6299** (notes/T-6299-plan.md): no shared function or file. Its files are LineData, the router, turns, mend and
  saves; this one is station placement and platform edits. Shared doc only: docs/track-rules.md (its D6 row, these
  E14, E31, R42). Rebase only.
- **T-6283** (notes/T-6283-plan.md): no shared function or file (runs.rs `autofill_in`, wasm/lines.rs `sort_stops`,
  tests/route_tests.rs); docs/track-rules.md different rows. Rebase only.
- T-6276 (building) reads `RUN_OUT_M` in wasm/stations.rs `extend_loop_op`, untouched here; whoever lands second rebases.

## Estimate and builder
Similar, launch to landing: T-5787 70 min (+43/-25), T-5793 48 min (+26/-145), T-5127 79 min (+133/-108), T-6067
104 min (+311/-121). This: about +220/-70 (two sim edits, the ghost, the guess, two tests and two test updates, a WASM
build and one game run): **about 100 min of one agent, one task. Builder: Astra.** Order, each compiling before the
next: (A) E14: `loose_end_reached`, `bare_end_at`, the node-branch fold, `end_mid`, `planned_mid`, `layoutIssues`, the
first test and both updates (about 50 min); (B) E31: `anchor_moved_op`, `end_kept_op`, `lengthen_op`'s `Result`, the
second test, docs, the game run (about 50 min). A run that outgrows its context lands (A) and leaves (B) as the task.

VERDICT: simplest
