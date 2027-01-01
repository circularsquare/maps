# T-8593 plan: no line in a real network passes a limit under 5 km/h
Written 2027-01-01 on top of T-8574's code as it stands in `.tw-trees/t8574` (same function, lands first). After the check: all six cities these changes touch were laid whole, with and without them, and the rules counted on the
63 kept plans (`artifacts/trainworld/scratch/planrings2/`: `build.py`, `count.py`, `geoms.py`, `cmp.mjs`, `putall.mjs`, `w.py`). Paths start at `trainworld/`.
**Three causes, three small changes; all three stay.** New York's W is already gone in the 63 new plans, and nothing else there is under 5 km/h but these and T-8574's.

| Where | Cause | Mended by | Tightest limit there, before -> after |
|---|---|---|---|
| Saint Petersburg, Korabelnaya ulitsa: 41; 52 and 60 | Two pieces turn aside 29 and 40 m from the stop, and its junctions stand 50 m out: trams run past and double back | change 1 | 1.2 and 1.7 -> 6.1 and 9.0. Round trips 5-6 minutes shorter |
| Rome Termini: FL4 | The junctions at the two ends of a 44 m piece have passed each other by 4 m, 14 m apart sideways | change 2 | 4.5 -> over 10. Frascati and Velletri round trips 7 minutes shorter |
| Stockholm, Sodertalje hamn: 41 (and 40 at 7.2) | Trains turn round there. OSM's drawing runs 504 m past the stop and back, so the line was laid out and back with a hairpin | change 3 | 4.6 -> over 10. Trains turn at the platform |
| New York, W near City Hall | The old plan's piece ran towards Canal St and back | nothing to do: the new plan runs City Hall - Canal St straight | 4.1 -> over 10 once New York is rebuilt from a new plan, which T-8572 allows |

Stockholm really turns there: the tracks to Ostertalje and to Sodertalje centrum both leave northwards. A turn takes 3 minutes, so the 40's round trip gets 3 minutes longer (155 -> 158) and the 41's 2.

## Invariant
**A junction stands on the track it joins: never past the other end of a piece, nor past the next junction along it; and a hop starts where the line last passes its stop.**

## Changes
1. **`pipeline/realshared.py#track_model`, which stops are built arm by arm** (`armed`): also a stop whose junction would stand farther out (`side_off`) than one of the pieces on that side is long. `side_off` only looks at
   pieces that run ahead, so it misses one that turns aside. The choice is made before any stop is built, so sides and headings are worked out in one helper, used by that test and by the loop. Found in the 63: this one stop. It spreads to no neighbour.
2. **Same function, T-8574's joining:** the two junctions of a piece are one when they stand less than `NUDGE` (6 m) apart along the piece, as now, and **nearer to each other than the piece is long**. This second part takes the place of the 6 m
   sideways limit. In the 63 it adds Rome's piece (44 m long, junctions 14 m apart) and nothing else. Headings stay as T-8574 has them: one for each joined junction.
   - **What keeps far junctions apart:** that same distance, whatever group, station or stop they belong to, and whether or not change 1 could build the stop arm by arm. Junctions farther apart than the piece between them is long aren't its two
     ends but something built beside it. Korabelnaya's two are 54 m apart on a 29 m piece and 50 m on a 40 m one: with no sideways limit at all both would be joined, with this one neither is, also with change 1 switched off. No further guard is needed.
3. **`pipeline/realnet.py#cmd_geom`, a hop's shape:** if the drawing, between the two stops, goes more than `PASS_M` (30 m) from the first and comes back within it, the hop starts at that last pass; the same from the other end for the
   stop it arrives at. Nine of 37,726 hops change: Stockholm 40 and 41, Moscow trams 23 and 30 at Voykovskaya, New York's Hempstead, Ronkonkoma and Far Rockaway at Woodside, Rome tram 19, Toronto 507. All were laid, so it isn't narrowed to Stockholm.
4. **`docs/architecture.md` "Real networks"**: the invariant, in place of T-8574's sentence.

Nothing simpler does it: a lower junction distance for every stop moves junctions in all 63; mending the finished save repairs the result. Changes 1 and 2 alone leave Stockholm, which is a drawing's fault and not a junction's.

## What each change does to the trains (trains an hour, all lines, without -> with)
| | Laid with master's `realsave` | With T-8572's |
|---|---|---|
| 2, Rome | 214 -> 212: FL7 4.8 -> 3.7, FL6's two 3.6 -> 3.1 | 231.0 -> 231.4: FL7 7.43 -> 7.40, FL4 Frascati 3.2 -> 3.5, Velletri 2.6 -> 2.75 |
| 3, Moscow, New York, Toronto | 822, 432, 229, no line moves over 2%; Moscow's 7.2 km/h is gone | not laid |
| 3, Rome and Stockholm | 212 and 185, unchanged; tram 19 5.5 -> 5.1 (one train fewer on a trip 4 min shorter); Stockholm 40 3.1 -> 3.0 | Rome with 2 and 3: 231.0 -> 231.2, tram 19 5.4 -> 5.0; Stockholm 201.2 -> 201.1 |
| 1, Saint Petersburg | 740 -> 739: one suburban line 3.9 -> 3.15 | 783.1 -> 783.2: 41 and 23 up 5%, 52 and 60 down 4-5%, the suburban line keeps its trains |

**Why FL7 fell:** nothing at the junction. FL7 runs the same pieces as before. Nine lines share one track past Colli Albani and ask for more than it holds, so `real_finish.rs#fit_once` cuts them and rounds each line down to whole trains. FL7's round
trip got shorter (50 -> 49 min) and it came out at 3 trains where it had 4, FL6's at 6 where they had 7 (the rounding is read from the code, not logged). Given those trains back in the joined save, the fullest place is 84% full, under the 90% aimed at: there is room. T-8572 spreads the lines over the other
tracks and the loss is gone. The 9 m curve in the trial's log is in the build without any change too, at the same place. So T-8572 should be on master before Rome is rebuilt. Rounding down where there is room is a fault of its own, for a separate task.

## Readers, other tasks
- `armed` is read only in the loop over groups; `g_side`, `node_of`, `arm_head` as in T-8574's table. The hop shapes are read by `realcorridors.py` (167, 215) and `realnet.py` (1358, 1463, 1485); all take any shape.
- T-8572 (`real_finish.rs`, `realsave.rs`) and T-8573 (`realcorridors.py`): no function shared. T-8571 also edits `realnet.py`, in `load_osm` and `nearest_drawing`: land one after the other. T-8574 lands first.
## Deletes, rules, goals, edit time
Deleted: T-8574's 6 m sideways limit in its joining rule. 0 track rule rows. Nothing refused, no edit or preview code, no derived state. Real networks have no waypoints.

## What the player will see
In a new game after the rebuild: trams 41, 52 and 60 pass Korabelnaya ulitsa without crawling, FL4 trains run into Termini at normal speed, and Stockholm's 40 and 41 turn at Sodertalje hamn's platform. Moscow's trams 23 and 30 no longer run past Voykovskaya and back, nor Rome's 19 past P.za Cinque Giornate. Games already started keep what they have. Not asked for: nothing.

## Tests (each must fail on master but the one marked)
- `pipeline/test_real_tram.py`: a stop with a 30 m piece turning aside: no track doubles back; with a 200 m piece it is built as now. Two junctions past each other, 14 m apart sideways on a 44 m piece: one junction. 54 m apart on a 29 m piece, in two groups: two junctions (this one guards, it passes on master).
- `pipeline/test_realauto_rates.py`, with `geometry` as in `test_a_stop_passed_twice_takes_the_pass_in_order`: a drawing 500 m past the middle stop and back gives a hop without those 1,000 m. A ring and a plain out-and-back line keep their lengths.

## Done when
- Those tests and `test_realcorridors.py` pass; `node trainworld/checks/gates.mjs --change fix`.
- Without a track build: `track_model` on the 63 kept plans, T-8574's code against this: only Saint Petersburg (one stop) and Rome (one piece) differ. `cmd_geom` on the 63: only the nine hops above differ. **Stop and report** if anything else does.
- Three builds in scratch with T-8572's code in (`sai sto rom`, 1-2 minutes each on one core, graphs in `data/work/realgraph-lines`): no limit under 5 km/h (read so far only on master's `realsave`), no line stops running, FL7 and the totals near the right-hand column above.
- At the next rebuild: the same reading of limits over all 63.

## Production files
- `trainworld/pipeline/realshared.py#track_model`
- `trainworld/pipeline/realnet.py#cmd_geom`
- `trainworld/pipeline/test_real_tram.py`
- `trainworld/pipeline/test_realauto_rates.py`
- `trainworld/docs/architecture.md`

## Estimate
About 45 lines and three tests, 60-75 minutes. Builder: Sonnet or Neon, best the one that built T-8574. `sai`, `sto`, `rom`, `nyc`, `mos` and `tor` change at the next rebuild.
