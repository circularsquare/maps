# T-8041 plan: an island on a Y beside a station joins it with both legs

**Call made mid-build, 12-27 15:16 (orchestrator, to t8041):** Please start no more Rust runs until I write again: a release and a smoke run need the cores now. One that already compiles may finish; take one that only waits out of the queue. Go on writing and reading; when the code is written, report 'Code written' without the test run and say so.

**Call made mid-build, 12-27 15:33 (orchestrator, to t8041):** Good work: the review finds the production code right. Two fixes, then the closing runs. Rust runs are free again. 1. wedge_tests.rs, the three-track row: it panics in hover_is_click before it tests the rename, because the box is e1's (mid 505) and the click only places on e2 (500). Hover e2 instead: hover_is_click(&mut a5, e2, 500.0 * k5, -6.0 * k5, 100, TEMPLATE_ISLAND, 2, 500.0 * k5, -3.0 * k5, "Click"). Run it, and make sure by reading that on master it would fail at station_name(st_t) == "PlannedT". 2. docs/track-and-service.md about lines 931-933 and the comment on place_planned (across.rs about 405) still tell the old rule: end the doc sentence at 'takes its platforms on the tracks it lacks', and let the comment say new anchors go where PlannedPiece::joins says. 3. Changelog item t8041-1, new text: 'fixed island platforms on a Y not joining the blueprint station beside them, and blueprint stations sometimes taking the name of a built station nearby'. Then: check, the filtered test, test --full, gates. The review: artifacts/trainworld/review/t8041-T-8041-code-written-20261227153022851063-opus.md. End with the Fate line.

**Agreed (orchestrator, 12-27), with the check's fixes (T-8041-check.md, simplest, PASS WITH FIXES); these win over the text below.** 1. No new test function: the three cases of `island_wedge_joins_by_leg` go into `island_auto_wedge_in_y_and_undo` as rows, so no rule row changes. 2. One more row, for the rename fault on master, which needs no Y: three parallel single tracks, a planned station T on the first and a built station B on the third nearer to the click along the track; a click over tracks 1 and 2 keeps T's name and leaves B as it was. It fails on master. 3. The two changed expected results in WedgeBeside are approved: one island in hover and map, one station for both legs. 4. Changelog item with `--area track --fix`; it names both faults in one line. Starts when T-7827 is on master.


Read 12-27 in tree t7827 (8e0df3b8e), which must land first. Nothing was run. Files without a folder are in
`trainworld/sim/src/track/wasm/`. No goal is made less true, no rule row is added, removed or reworded, no new refusal.

## Rule
**Each new platform joins the station beside its own track, else one that another track of the same click joins. If that station can't take
platforms (built, or upgraded), the next one that can is used. If none can, all new platforms form one new station with the same name.**

It is worked out once, when the click is resolved, and stored on each planned part. Hover and click read it from there.

## What is true today
- `resolve_place` gives each leg one of four places: `Join` (a station on its own piece), `Beside` (one level with it on a track beside),
  `End`, `Here`. In the WedgeBeside test leg B is `Beside`, leg A is `Here`.
- The station a leg goes into is worked out in two steps: `join_target` for the whole click (first `Join`, else the facing side platform),
  then `leg_join` for the leg's own, laid over it. `Beside` is only in the second, so leg A never hears of it and gets the new station.
- With a **built** station beside leg B the click already gives one station: both legs share the new id and end up with the
  built station's name. Only the blueprint case splits.
- **A second fault in the same two steps, from reading:** when the click's target T is a blueprint and a leg's own station B is built, `joining` takes
  B's name but keeps T's id, and `Network::set_station` writes the name on the whole record, so T is renamed to B. Hover (`leg_station`) says
  T, with no rename. It is rare today (a `Join` and a nearer built `Beside` in one click). **Adding `Beside` to `join_target` alone, the
  one-line fix, would make it easier to reach**, on a Y between a planned and a built station. So the two steps become one.

## What the docs say
`docs/track-and-service.md`, "Across pieces":
- "A window covering another piece puts one anchor on each covered piece, all stop nodes of one station, one edit. A covered piece with a station
  aligned within 12% of platform length takes its platforms on the tracks it lacks and the new anchors join that station while it is a
  blueprint with no upgrades, else they are a station of their own named alike"
- "one aligned within 12% of platform length with a station on another piece of the tracks side by side, and none on its own, is placed level
  with that station's middle, a stop of it on the same rule"

And under "Joined island platforms": "Hovering **Island platform** between two tracks, joined in a Y or separate, auto-snaps a tapering wedge across both as
one station."

`docs/track-rules.md`: E15 "A click over another station's platform adds platforms to that station at its middle." (code: `anchor_joined`,
`beside_level`). R14 and R43 say nothing on which station.

Together they cover this case: the wedge is one station, and the leg beside M is a stop of M, so both are M. They do not say what happens
with **two different stations, one beside each leg**. Plain side-by-side tracks: each piece takes the nearest level station of its own
(`beside_level`), and that wins over the click's (`leg_join` first). Same here: each leg joins its own, so there are two stations and no island, as
today. A click never merges two existing stations; the player has `Join to station` for that. It is the reading of rules already there, so
only the doc's paragraph gets it, no row.

## Change
1. `across.rs` `PlannedPiece`: new field `joins`, the station node a new anchor there joins (None for a new station, and for `Place::Join`,
   whose node is in its place).
2. `stations.rs` `resolve_place`: set it to the `Beside` node, else None. This alone serves `free_station`.
3. `across.rs` `resolve_edge_pick`, after `facing`: set `joins` on every part that isn't a `Join`. The candidates in order: the part's own (its `Beside`
   node, or the facing partner for a `Here` part), every part's `Join` node, every part's `Beside` node, the facing partner. Take the first that
   `joins_into` allows, else the first. One list and one search, for one part or many.
4. `place_planned`: drop the `join_target` step; `st` keeps only the shared new id. It must still leave out full parts after `joins` is set, so
   a leg whose station is full still counts as a candidate.
5. `station_ops_with`: work out `st` from `part.joins` with `joining`, once, before the match on the place, so an `End` part gets it too. The
   neighbor's fare zone goes in before `joining`, as now, so a station joined keeps its own.
6. `leg_station`: the `Join` node's station, else `joins` where `joins_into` allows. `preview_shape` needs no change: its gate now opens.
7. Doc: in "Across pieces", after "all stop nodes of one station, one edit", say the Rule above and that legs beside two different stations join one each. In the
   template paragraph the `leg_station` mention stays true.
8. One raw changelog item: an island placed on a Y beside a planned station joins that station with both platforms, and the hover shows the island.

Leave `station_pick_with` alone: its `joined` (the hover tag's station) is the first `Join`, or `Beside` that can take platforms, and already names M.

## Deletes
`leg_join` and `join_target` (across.rs), and the `join_target` step in `place_planned`. No old path stays.

## Readers (grep in tree t7827)
| What | Where | After |
|---|---|---|
| `join_target` | across.rs:424 `place_planned`, :439 `leg_station` | gone, `PlannedPiece::joins` |
| `leg_join` | stations.rs:792 `station_ops_with`, across.rs:439 `leg_station` | gone, same |
| `joining` | across.rs:425, stations.rs:793 | stations.rs only |
| `joins_into` | across.rs:439, :452, :495, :525, stations.rs:809 | also `resolve_edge_pick` |
| `leg_station` | station_hover.rs:50 `preview_shape` | unchanged |
| `PlannedPiece {` | stations.rs:551, :573, :582, :589 (all `resolve_place`) | gain the field |
| `resolve_place` | across.rs:387, stations.rs:702 `free_station` | unchanged |
| `station_ops_with` | across.rs:404, :428, stations.rs:718 | unchanged arguments |

## The same blind spot elsewhere
Found by grep for these functions and for every place that sets a station's id; the code of each was not read through.
- **Clicks at a node, tram stops, end stations, free stations**: all go through `station_ops_with`, so they get the one rule. A tram stop and
  a train station side by side join as today.
- **Moving, lengthening, the platform picture's +**: none calls these functions, so none picks a station to join. No change.
- **Auto stops**: choose a platform within a station and never make one. A line already stopping at M may use the new platforms on its next
  routing, as after any platform added to M.
- **Bus stops, BRT stations, ports**: made by their own functions, one node each. `facing_island_partner` skips BRT stations and ports.
- **Join to station** (`joins.rs`) names its target outright. No blind spot.
- **Stops and waypoints**: not touched, nothing to mirror.
- **Undo**: one batch as now. `Op::Station` already puts back the fields of a station a node joined (T-4043).

## Built against blueprint
`joins_into` is false for a built or upgraded station, so a blueprint click never writes to its record. The legs become one new planned station
with its name. Its tracks can move only as they do today, by the spread (R16, R8), which goes by platforms side by side, not by station id.

## What the player will see
Today: with Island platform, hovering a Y where one leg runs beside a planned station shows two boxes and no island. The click makes one platform part of that
station and the other a separate station with its own name. After: the hover shows both boxes and the island between them, and the click puts both platforms in
the station beside, under its name and fare zone, so riders change across the island as within one station. The tag already names it.
The price is the same: it is counted per stop node by tracks, length and level (`station_cost_k`). Construct on that station now builds both platforms.
If the station beside is built, nothing changes. If each leg has its own planned station beside it, each platform joins its own and there is no island, as today.

## Not asked for
Nothing in the build.

## Edit time and derived state
Edit time: a pass over at most 16 parts per hover or click, no scan, no save work. Derived state: `joins` lives only inside one `StationPlan`, never stored
in the game. **Saves**: unchanged. Only new clicks differ; stations already split stay split until the player joins them.

## Tests
In `wedge_tests.rs`, scene `y_legs`:
- `island_auto_wedge_in_y_and_undo`, case WedgeBeside. **Expected results that change (approve with this plan):** no island in hover and map ->
  one island in both, equal by `hover_matches_built`; leg A in its own station -> leg A, leg B and the station beside are one station named "Beside". Then
  undo: only the station beside is left, its data as before the click.
- New, `island_wedge_joins_by_leg`: two double legs (a hovered single with a track beside it takes that track, not the Y), each with a
  single beside its outer side and a station on it level with the click. It first asserts that both legs stand level with their station.
  - Both planned: each leg joins its own, no island in hover or map.
  - Leg B's built, leg A's planned: both legs join leg A's, one island, **leg A's station keeps its name**, the built one's data is the same to the bit.
  - Leg B's built, none beside leg A: both legs are one new planned station with the built one's name, one island.
- Must pass unchanged: `station_join_tests.rs`, `across_tests.rs`, `tests/reach_tests.rs`, `template_tests.rs`, `tram_tests.rs`.
If any other expected result changes, stop and report it.

Done: `agent_cargo.py test --full` with no failure master doesn't have. No game check, no benchmark: the app only draws `preview_island`, which T-7827 proved.

## Production files
trainworld/sim/src/track/wasm/across.rs#PlannedPiece#leg_join#join_target#resolve_edge_pick#place_planned#leg_station
trainworld/sim/src/track/wasm/stations.rs#resolve_place#station_ops_with
trainworld/docs/track-and-service.md
trainworld/changelog/next.json

## Test files
trainworld/sim/src/track/wasm/wedge_tests.rs#island_auto_wedge_in_y_and_undo#island_wedge_joins_by_leg (the second is new)

## Size
About 45 minutes, Gemini Neon (T-7900, a similar change in `wedge.rs`, took 47 on Sonnet). About 35 lines added and 35 removed in the sim, 60 in tests. After T-7827 lands.

VERDICT: simplest
