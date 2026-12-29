# T-8251 plan: a planned station stays where it stands when its track is reshaped

By the track lead, 12-29, from the code, then run on master's sim (below). Checked (`T-8251-check.md`, pass with fixes, worked in; change 4 is newer than the check). Seen by T-8181's check in the game (tree t8181, `artifacts/trainworld/scratch/t8181/nd.js`, `nd2.js`): dragging the last corner before an end station is refused with "The platform would run past the end of the track." as soon as the last piece gets a few metres shorter. On rail and cable alike.

## Cause [read, then run 12-29]
A station inside a piece is stored as a distance along it from the piece's a end. Three paths reshape a piece under one:

| Track | Station | Where it goes | Code |
|---|---|---|---|
| built (a planned move) | any | the point of the new track nearest where it stood, kept off the ends | `wasm/move_plan.rs`, `clamp_anchor_on_piece` |
| planned, with a built station on the same piece | planned | the same | `wasm/edits.rs#built_stay` (T-8000) |
| planned, no built station on it | planned | **the same distance along as before** | `built_stay` returns early; `anchor_follow_ops` puts its node there |

So in the third the station slides along the map by whatever the track before it gained or lost. At the end of the track that is off the end, and `check_anchor` refuses. Further back nothing is refused, but the station moves without being touched, and after a longer way round it no longer reaches the end of its track.

**Run on master's sim** (`artifacts/trainworld/scratch/track-lead/e173.mjs`, output `e173.txt`): planned double, 1.8 km with one corner halfway, a planned 200 m station at the end (placed by a click on the end or on the track there: stored inside the piece both ways), then the corner dragged. The same track drawn from either end:

| Corner dragged by | Drawn towards the station | Drawn from the station |
|---|---|---|
| (4, 3) m | accepted, station moves 0.8 m, distance along unchanged | accepted, 0.2 m |
| (10, 8) m | **refused, `PlatformRoom:End`** | accepted, 0.4 m |
| (20, 15) m | **refused** | accepted, 0.8 m |
| (60, 40) m | **refused** | accepted, 2.5 m |
| (-20, -15) m, longer | accepted, moves 4.2 m | accepted, 0.8 m |

Same ground, same station: only the end the distance is counted from decides. With the station 300 m from the end nothing is refused, and it moves up to 35 m.

## Rule
**When blueprint track is reshaped, a station on it goes to the point of the new track nearest where it stood, with its platform kept off the piece's ends.** As on built track already. A piece that moves whole takes its stations with it, at their distance along.

## Change
1. `wasm/edits.rs#built_stay`: drop its two ways out for pieces without a built station (`!any_built`, `!*has_built`), so the part it has for a planned station holds on every reshaped piece with a station. Pieces with none are left out before `fit_line`, so a drag on plain track does no more work than today. The name no longer fits: `stations_stay`.
2. On a piece that moves whole, planned stations are left out. `moved_by_inner` already returns those pieces as its third value (`rigid`); its callers hand it on. **Built stations on them still go through the function:** it is the only guard that turns such a drag into a planned move (T-8000's case 4c).
3. Check that a station which the same edit has slid itself (`slid`) still stays out, as now.
4. `clamp_anchor_on_piece` keeps a platform off a piece's end only where that end needs it: the track stops there, or a station at that node takes the room. Where the track runs on over a plain joint a platform may stand across it, and today's clamp would push such a station 50 to 100 m along. One change in the function, so built track (`wasm/move_plan.rs`) gets it too. If an existing test shows a built station going elsewhere for it, stop and report.

Same function for the edit and the preview, for a corner drag (`set_edge_pis`, `preview_edge`), a node drag (`move_node`, `preview_move_node`) and a group drag (`move_nodes`, `preview_move_nodes`): all six already call it, so the hover and the drop agree.

**Still refused:** the platform has no room between the new bend and the end, the bend is too tight under it, it isn't level. Each with today's text.

## Stops and waypoints
Lines keep their stops: the station node stays. Waypoints on planned track are stored by distance too; whether they slide the same way is not looked at here. Say in the report what you see in the code (`TrackSpot`); change nothing.

## Not affected
Branches: a joint partway along a piece is only stored on built track (`blueprint_nodes`), where `joints_follow` does this. On planned track a branch cuts the piece.

## Tests
In the T-8000 test in `wasm/tests/blueprint_tests.rs`, new rows, no new test:
- planned track with one corner and a planned station at its end; the corner dragged so the last piece gets 10 m shorter, and 10 m longer: accepted, the platform within 1.1 m of where it was, the hover's answer the same;
- a planned station halfway along, a corner before it dragged: its node within 5 cm where the track under it didn't move;
- the whole track moved by a box: the station moves with it;
- the corner dragged so far that the platform has no room: refused as now.

- a planned station whose platform stands across a plain joint, a corner on one side dragged: it stays within 1 m.

**Approved change of an expected result:** `wasm/anchor_tests.rs`, "piece's west end dragged off the line", expects `anchor_of(m) == (piece, mid)`. That is the old rule. New: the point of the reshaped piece nearest where the station stood (about 2,030 m along for 2,000); the checks after it use that. Any other test that expects a station to keep its distance along: stop and report it with both figures.
In the game: no run needed beyond the budget row; the drag and its hover are in the tests.

## What the player will see
You drag a corner and the station stays where you put it. Only the bend moves.

## Not asked for
A station that follows the end of the track when the end itself is dragged away, other than by the nearest point.

## Edit time and derived state
One `fit_line` per reshaped piece that has a station, on the drag's hover too; nothing over the whole world. Nothing stored.

## Deletes
Two early returns.

## Rule rows
R78 names `built_stay` as code: the new name goes there, its wording stays. `docs/track-and-service.md` "Reshaping blueprint track": one sentence with the rule in place of the one on built stations.

## Production files
- trainworld/sim/src/track/wasm/edits.rs#built_stay#set_edge_pis#preview_edge#move_node#preview_move_node#move_nodes#preview_move_nodes#moved#moved_by

Docs: trainworld/docs/track-and-service.md, trainworld/docs/track-rules.md (code column). Changelog: one item, area track, a fix.

T-8179, T-8181 and T-8235 change other functions of `edits.rs`: start after they are in. Budget row "Trip figures, sim". `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test blueprint`, then `test --full`. About 50 minutes, Sonnet.

VERDICT: simplest
