# T-8593 plan: no line in a real network passes a limit under 5 km/h
Written 2027-01-01 from master's code, on top of T-8574's plan (built first, same function). Tried in scratch: three cities laid whole with the changes patched in, the rules counted on all 63 kept plans
(`artifacts/trainworld/scratch/planrings2/`: `build.py`, `short.py`, `spikes.py`, `cmp.mjs`). Paths start at `trainworld/`.

**Three causes, three small changes.** The list of four is from the plans players have now. In the 63 new plans New York's W is already gone, and nothing else is under 5 km/h but these and T-8574's.

| Where | Cause | Mended by | Tightest limit there, before -> after |
|---|---|---|---|
| Saint Petersburg, Korabelnaya ulitsa: 41; 52 and 60 | Two pieces turn aside 29 and 40 m from the stop, and its junctions stand 50 m out: trams run past and double back | change 1 | 1.2 and 1.7 -> 6.1 and 9.0. Round trips 5-6 minutes shorter |
| Rome Termini: FL4 | The junctions at the two ends of a 44 m piece have passed each other by 4 m, 14 m apart sideways | change 2 | 4.5 -> over 10. Frascati and Velletri round trips 6 minutes shorter |
| Stockholm, Sodertalje hamn: 41 (and 40 at 7.2) | Trains turn round there. OSM's drawing runs 504 m past the stop and back, so the line was laid out and back with a hairpin | change 3 | 4.6 -> over 10. Trains turn at the platform |
| New York, W near City Hall | The old plan's piece ran towards Canal St and back | nothing to do: the new plan runs City Hall - Canal St straight | 4.1 -> over 10 once New York is rebuilt from a new plan, which T-8572 allows |

Stockholm really turns there: the tracks to Ostertalje and to Sodertalje centrum both leave northwards. A turn takes 3 minutes, so the 40's round trip gets 3 minutes longer (155 -> 158) and the 41's 2.

## Invariant
**A junction stands on the track it joins: never past the other end of a piece, nor past the next junction along it; and a hop starts where the line last passes its stop.**

## Changes
1. **`pipeline/realshared.py#track_model`, which stops are built arm by arm** (`armed`): also a stop whose junction would stand farther out (`side_off`) than one of the pieces on that side is long. `side_off` only looks at
   pieces that run ahead, so it misses one that turns aside. The choice is made before any stop is built, so sides and headings are worked out in one helper, used by that test and by the loop. Found in the 63: this one stop. It spreads to no neighbour.
2. **Same function, T-8574's joining:** "no room" is measured along the piece alone; the 6 m sideways limit goes. In the 63 that adds Rome's piece and nothing else. Two things with it:
   - **A joined junction has one heading, used by every end on it** (`leaves`). Rome's two differ by 2 degrees, and without this the game refuses the junction and four lines don't run. T-8574's builder may have this already.
   - Two junctions of one station are never joined, straight or through a third. Without change 1, Korabelnaya's would be; change 1 comes first, this is the guard if arms can't be built.
3. **`pipeline/realnet.py#cmd_geom`, a hop's shape:** if the drawing, between the two stops, goes more than `PASS_M` (30 m) from the first and comes back within it, the hop starts at that last pass; the same from the other end for the
   stop it arrives at. Ten of 37,726 hops have this: Stockholm 40 and 41, Moscow trams 23 and 30 at Voykovskaya (7.2 km/h there), New York's Hempstead, Ronkonkoma and Far Rockaway at Woodside, Rome tram 19, Toronto 501 and 507 at their loops.
   Only Stockholm's were laid in the trial.
4. **`docs/architecture.md` "Real networks"**: the invariant, in place of T-8574's sentence.

Why nothing simpler: a lower junction distance for every stop moves junctions in all 63; mending the finished save repairs the result. Changes 1 and 2 alone leave Stockholm, which is a drawing's fault and not a junction's.

## Readers, other tasks
- `armed` is read only in the loop over groups; `g_side`, `node_of`, `arm_head` as in T-8574's table. The hop shapes are read by `realcorridors.py` (167, 215) and `realnet.py` (1358, 1463, 1485); all take any shape.
- T-8572 (`real_finish.rs`, `realsave.rs`) and T-8573 (`realcorridors.py`): no function shared. T-8571 also edits `realnet.py`, in `load_osm` and `nearest_drawing`: land one after the other.

## Deletes, rules, goals, edit time
Deleted: T-8574's sideways limit in its joining rule. 0 track rule rows. Nothing refused, no edit or preview code, no derived state. Real networks have no waypoints.

## What the player will see
In a new game after the rebuild: trams 41, 52 and 60 pass Korabelnaya ulitsa without crawling, FL4 trains run into Termini at normal speed, and Stockholm's 40 and 41 turn at Sodertalje hamn's platform. Games already started keep what they have. Not asked for: nothing.

## Tests (each must fail on master)
- `pipeline/test_real_tram.py`: a stop with a 30 m piece turning aside: no track doubles back; with a 200 m piece it is built as now. Two junctions past each other, 14 m apart sideways: one junction, and all its ends share a heading.
- `pipeline/test_realauto_rates.py`, with `geometry` as in `test_a_stop_passed_twice_takes_the_pass_in_order`: a drawing 500 m past the middle stop and back gives a hop without those 1,000 m. A ring and a plain out-and-back line keep their lengths.

## Done when
- Those tests and `test_realcorridors.py` pass; `node trainworld/checks/gates.mjs --change fix`.
- Without a track build: `track_model` on the 63 kept plans, T-8574's code against this: only Saint Petersburg (one stop) and Rome (one piece) differ. `cmd_geom` on the 63: only the ten hops above differ. **Stop and report** if anything else does.
- Three builds in scratch (`sai sto rom`, 1-2 minutes each on one core; Sweden's and Italy's line graphs are gone from `data/work/realgraph-lines`, copies are in `artifacts/trainworld/scratch/t8073/graphs`, `REALGRAPH_DIR`): no limit under 5 km/h, no line stops running. In the trial Rome's FL7 went from 4.8 to 3.7 trains an hour with everything else alike; the builder says why, or that T-8572 mends it.
- At the next rebuild: the same reading of limits over all 63.

## Production files
- `trainworld/pipeline/realshared.py#track_model`
- `trainworld/pipeline/realnet.py#cmd_geom`
- `trainworld/pipeline/test_real_tram.py`
- `trainworld/pipeline/test_realauto_rates.py`
- `trainworld/docs/architecture.md`

## Estimate
About 45 lines and three tests, 60-75 minutes. Builder: Sonnet or Neon, best the one that built T-8574. `sai`, `sto`, `rom`, `nyc`, `mos` and `tor` change at the next rebuild.
