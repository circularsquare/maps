# T-8571 plan: a ring whose feed stops one stop short is stored closed
Rewritten 2027-01-01 after the check (`T-8571-check.md`) found the first version wrong. The new rule was run over the stop lists of all 56 networks built from OSM, and five of the rings were laid whole in scratch
(`artifacts/trainworld/scratch/planrings2/`: `rings.py`, `all.txt`, `guard.py`, `build.py`; the Yamanote: `../plan-rings/yam.py`). Paths start at `trainworld/`.

**Settled (orchestrator, 2026-12-31):** two lines round one ring become one if it stays small: **it does, in here**. A ring that runs one way in reality runs one way in the game: **split off**, see "Split off". Melbourne's City Circle stays at its frequency.
Not for 0.6: the code can be built now, players get it with the next rebuild of the real networks, after T-8572.

## Where the gap comes from
1. **We cut the Yamanote ourselves.** `calib_tyo.py#paths` takes out a loop's least used segment "since the game's lines do not close". They do now. Of Tokyo's 139 lines it happens to this one alone.
2. **OSM lists a ring's stops once each.** The route's drawing closes, but the stop list doesn't name the first stop again.

Everything after that already runs trains round a line whose first and last stop are one (T-8551).

## Invariant
**A line whose own track runs on from its last stop to its first, past no other stop of its route, is stored with its first stop again at its end, and all rings of one route start at one stop.** Settled once, where the source is read.

The rule for OSM, all four needed:
1. One of the route's drawings ends where it starts (under 1 m, as `nearest_drawing` has it), and no stop of the line was left out for lying outside the area.
2. Turned to start at the line's first stop, the drawing passes the line's stops once each, in order, in one lap, none of them off it (`stops_along`, as the geometry step does).
3. The stretch from the last stop on to the first passes no other stop of the route, from any of its patterns (a pass counts as in `stops_along`, `PASS_M`).
4. Last and first stop are no farther apart than the route's longest hop.

| The check's case | Stays open by | Made-up shape tried (`guard.py`) |
|---|---|---|
| Part of a ring, on a route whose other pattern has the whole drawing | 3: it passes the stops left out | open |
| Lollipop, or out and back | 3: the way back passes the stick's stops | open |
| A horseshoe or ring with a real gap under a closed drawing | 4 | open |
| Ends 50 m apart; a stop far off | 1; 2 | open |

None of 2, 3 and 4 refuses a true ring in the 63. Distance alone, OSM's `roundtrip` tag or the extract's own ring flag don't work instead: nine other lines (Brussels 2, Delhi's Pink Line) have ends nearer than their longest hop, and several shipped rings have no tag.

## Every line it changes, in all 63
| Network | Line | Closes over | Trains an hour asked | |
|---|---|---|---|---|
| Tokyo | Yamanote | 1.4 km, Hamamatsucho - Tamachi | as now | not laid |
| Madrid | ML4, two lines -> one | 458 and 1,272 m | 5.0 + 4.5 -> 9.5 | laid, runs round |
| Wuhan | 12 | 734 m | 14.5 -> 14.6 | laid, runs round |
| Singapore | Circle Line, its two loop patterns -> one | 1,277 and 946 m | 3.75 + 4.0 -> 8.0 | not laid |
| Hiroshima | L, two lines -> one | 466 and 219 m | 4.75 + 4.75 -> 9.5 | laid, runs round |
| Istanbul | T3 | 188 m | as now | laid, runs round |
| Lisbon | 12E | 410 m | as now | not laid |
| Melbourne | CCL, City Circle | 1,315 m | as now | not laid |
| Moscow | 14, two lines -> one | closed already | 2.9 + 2.6 -> 6.4 | not laid |
| Shanghai | 4, two lines -> one | closed already | 9.0 + 8.25 -> 17.25 | not laid |
| Xi'an | 8, two lines -> one | closed already | 9.75 + 6.6 -> 15.4 | not laid |
| Zhengzhou | 5, two lines -> one | closed already | 9.75 + 6.75 -> 16.25 | laid, runs round |

All are rings in the real world. The only other open line with a closed drawing is Singapore's pattern to Dhoby Ghaut, which stays open, rightly (1.7 km off the ring). Every other line in the 56 comes out with the same stops and trains. Of the seven networks not built from OSM, only Tokyo changes.
In the laid cities every line runs. Hiroshima's tram 3 drops from 10.4 to 8.8 trains an hour, sharing the new stretch.

## Changes
1. **`pipeline/realnet.py#load_osm`**, second loop (by then all patterns of a route are known, and a nameless line keeps both end names), with a new helper `closes`:
   - a line that meets the rule gets its first stop again at the end;
   - a ring (closed here or before, no other stop twice) that doesn't start where the route's first ring does is turned to start there. `build_lines` then joins the two as it does any line's two directions. This is what joins the four shipped pairs;
   - **direction:** decided by the first two stops against the last two, so a ring's two directions get "0" and "1". Today both get "0", and a stated frequency would be halved. No ring in the 63 has one, so nothing changes, but it is one expression;
   - the build log names each line closed, and each with a closed drawing left open, with the reason.
2. **`pipeline/realnet.py#nearest_drawing`**: "closed" and "turned to start at a stop" become one small helper it shares with `closes`.
3. **`pipeline/calib_tyo.py#paths`**: a loop goes back to its first station. It walks stations in sorted order, since a Python set now decides which way round half of Tokyo's lines come out.
4. **`docs/architecture.md` "Real networks"**: the invariant in one sentence.

## Split off: "Rings mapped one way run one way"
Seven lines are rings with one direction mapped, and all seven run one way in reality: Berlin S41 and S42, Hong Kong 705 and 706, Istanbul T3, Lisbon 12E, Melbourne CCL. We add the way back. It needs the trains counted for one direction, a mark on the line, the save
builder to set it (`realsave.rs`, now T-8572's), track counted for one direction, and builds to prove it: bigger than all of the above. **Until then players see** trains both ways round on all seven, as today, and Berlin's ring with twice its trains, since S41 and S42 each run both ways.
Goal for it: "A ring mapped in one direction runs that way only, and Berlin's ring has the trains of S41 one way and S42 the other".

## Readers
A `stops` list with its first stop repeated is read as it is for today's shipped rings: `realnet.py` `nearest_drawing`, `stops_along`, `build_lines`, `cmd_geom`; `realcorridors.py#build`; `realshared.py#track_model` (`rings`); `realsave.rs` (`loop_kinds`); `realcompare.py`; `realconfig.py#line_key`.
`paths` is called once, in `cmd_trips`. No row of `realnet_ends.json` names one of these lines. Moscow's keep list names line 14 twice; both rows then pick the one line (`realauto.py#kept`).
Other tasks: no function shared with T-8572, T-8573 or T-8574. T-8593 edits `realnet.py#cmd_geom`: land one after the other.

## Deletes, rules, goals, edit time
Deleted: the cut in `paths`, `use`, the `riders` argument. 0 track rule rows, nothing refused, no edit code, no derived state. No waypoints in real networks.

## What the player will see
In a new game after the rebuild, trains on these lines run all the way round and the gap has track. Seven rings are one line where they were two. Games already started keep what they have. Changelog then: "the Yamanote Line, Madrid's ML4, Wuhan's Line 12 and other ring lines in real networks run all the way around". Not asked for: nothing.

## Tests and done when
- `pipeline/test_realauto_rates.py`, with its small extracts: one ring from two directions listed from different stops, full frequency, also when it is stated; each row of the check's table stays open. `calib_tyo.paths`: a loop with a branch gives the ring and the branch.
- `venv/Scripts/python.exe -m unittest` on that file and `test_real_line_names.py`; `node trainworld/checks/gates.mjs --change fix`.
- Without a track build: the network step over the 63 changes exactly the lines in the table. **Stop and report** otherwise.
- At the rebuild (`tyo mad wuh sin hij ist lis mel mos sha xia zhe`): each ring is a loop with one station where it closes, and no line stops running. Cities with a line fewer need `--accept` with the reason.

**From the check (01-01, "simplest"):** a route of fewer than three stops never closes (the trial script had it, the text above leaves it out), and the rule on the longest hop refuses; the trial only logged it. Any line closed beyond the table of 11 is a fault. The line graphs of all 39 countries are in data/work/realgraph-lines again, so Lisbon can be laid.

## Production files
- `trainworld/pipeline/realnet.py#load_osm#nearest_drawing#closes`
- `trainworld/pipeline/calib_tyo.py#paths#cmd_trips`
- `trainworld/pipeline/test_realauto_rates.py`
- `trainworld/docs/architecture.md`

## Estimate
About 50 lines and two tests, 45-60 minutes. Builder: Sonnet or Neon.
