# T-8410: real networks keep the bends in their track

One function in `realshared.py`, one constant, one test, one doc sentence. No change anywhere else, so it needn't wait. Lands after T-8395's first
landing and before the rebuild of the 63. T-8474 doesn't touch `realshared.py`: the two can land in either order (both add a test to
`test_real_tram.py`, in different places).
## Why it happens
Every edge leaves its node along the node's heading for up to 80 m (the lead). `add_edge` then drops mapped points next to the lead until one
lies within 45° of it. Where the track leaves its junction at a wide angle and goes on bending away, no point ever does, so the loop runs on:

| Edge | Track leaves its node's heading by | Turn at the lead, by distance past it | Dropped today | Drawn |
|---|---:|---|---:|---:|
| Jakarta CB, Taman Mini - Cawang | 62° | 66° at 55 m, 83° at 424 m, 50° at 2 km, 43° at 3,476 m | 29 of 36 points | 3,476 m straight, 456 m off |
| Hamburg A3, Alveslohe - Henstedt-Ulzburg | 37° | 49° at 118 m, 107° at 1.1 km, never under 45° | 34 of 34 | 4,361 m straight, 332 m off |

On A3 the trimming doesn't even help: with every point gone the lead turns 91°, against 49° at the best mapped point. The loop never looks at that.
It is a general fault. In 66 kept city builds, 16 edges run straight for over 3 km where the mapped track is over 20 m away. The loop makes 11 of them
(Beijing Line 1 16.9 km, Washington's Brunswick Line 16.9 km, Changsha's maglev 6.5, Paris Orlyval 5.3, Toronto RH 5.2, London SWR 4.7 and 3.8
and GWR 3.4, New York N 4.1, and these two). The other 5 have no mapped bends in their input (last section).
## The rule
**Trimming may cut a corner, but the cut stays within 50 m of the points it drops. Where nothing that near turns gently, the gentlest is next, and
every bend past it stays.** The far lead counts as the last candidate, so a short piece can still lose all its points as today.

Nothing simpler works. Stopping the loop at a fixed distance is the same size, but keeps sharp points that today are rightly dropped (Berlin: 114 edges
tighter at 160 m). Shorter leads would move every junction. A cut limit of 20, 30, 40 or 50 m mends the same long straights; 50 changes least.
## Change
- `realshared.py` `track_model`, inside `add_edge`: a small helper `trim(points, node, lead, far lead)` replaces both `while` loops and `sharp`. It walks out from
  the lead, stops when the straight from the lead to the point passes over `LEAD_CUT` from a dropped point, and returns the points from the first that turns
  within `LEAD_TURN_COS`, else from the one with the smallest turn. Called for the start, then on the reversed points for the end. Points under 1 m apart at the start still
  go, between the two calls, as now. New constant `LEAD_CUT = 50.0`. About 13 lines for 10.
- Written out in `artifacts/trainworld/scratch/t8410plan/realshared_final.py` (whole module; diff it against master's).
- `docs/architecture.md` "Real networks", after "Between stations it follows the real track": one sentence with the rule.

Readers: `add_edge` is called only inside `track_model` (station edges, links, arms, pieces). `track_model` is called by `realcorridors.py` `build` and three
tests. The output's form is the same, so `reallevels.py`, `realauto.py` and `realsave.rs` need nothing.
## What changes, by city (kept inputs, old rule -> new)
| City | Edges changed | Bent track drawn straight >1 km | Longest | Curves under 60 m | All lines, one way, min |
|---|---:|---:|---:|---:|---:|
| Jakarta | 2 of 177 | 1 -> 0 | 3,476 -> 436 m | 28 -> 30 | 583 -> 585 |
| Hamburg | 6 of 341 | 4 -> 0 | 4,361 -> 535 m | 54 -> 53 | 966 -> 968 |
| Sydney | 5 of 598 | 3 -> 0 | 1,468 -> 476 m | 138 -> 137 | 1,537 -> 1,537 |
| Taiwan | 11 of 715 | 5 -> 1 | 2,861 -> 1,144 m | 104 -> 107 | 4,013 -> 4,016 |
| Beijing | 3 of 597 | 3 -> 1 | 16,957 -> 1,138 m | 22 -> 21 | 1,439 -> 1,443 |
| Berlin | 78 of 2,070 | 1 -> 0 | 1,356 -> 900 m | 425 -> 462 | 5,270 -> 5,297 |
| Tokyo | 36 of 2,171 | 27 -> 23 | 6,166 -> 6,166 m | 322 -> 333 | 4,075 -> 4,081 |
| All 66 | 559 of 36,435, in 53 cities | 129 -> 49 | | 4,889 -> 5,088 | |

- Saves were built for those seven with the 12-29 `realsave.exe`: every line still runs, none is lost, no "curve too tight", capacity rows the same.
- **Sharper turns:** of the 559 changed edges 299 leave their lead more gently than before, 37 the same, 223 more sharply. 119 of those were under 45° and now aren't
  (46 on trams, 73 on other lines): there the 45° was reached only by cutting over 50 m off the track. Leads over 45° in all: 1,142 -> 1,254.
- The cost is real bends: Beijing L1 takes 3.5 min longer, Jakarta CB 1.8, Taiwan's Shen'ao 1.6, Hamburg A3 1.0. In Berlin 25 lines change by over half a
  minute, M4 most (1.5 of 40): its trams now turn street corners they used to cut across blocks.
- Sydney needs only the rebuild: with master's `geom` step BMT Lithgow - Rydal (11.5 km straight in the kept build) follows its track, and so does Jakarta A.
  Hamburg's other straights over 3 km (RB61, RB71, RB81, RB82) lie on track that is straight.
## Tests
New in `test_real_tram.py`, class of `test_a_line_end_has_room_to_turn`, `test_a_branch_keeps_its_bends`, citing `docs/architecture.md` "Real networks": a straight
metro line, and a second one leaving it at a junction (no stop there) at 60°, on a branch that bends away for 90° at 1,500 m radius. With the branch drawn from the
junction and towards it, the laid edge has no straight over 1 km and stays within 60 m of the branch. Master fails both ways (2,080 m straight, 382 m off);
the new rule gives 392 m and 47 m. The scene is in `scratch/t8410plan/proto.py`. No expected result changes: all 102 tests pass on the trial module.
Worker's check: `venv/Scripts/python.exe -m unittest discover -s trainworld/pipeline -p "test_real*.py"`.
## Proof world data runs, before landing (about 5 minutes, one core)
In `artifacts/trainworld/scratch/t8410plan/`: copy the tree's `realshared.py` there as `realshared_tree.py`, then run `venv/Scripts/python.exe cmpr.py tree jak,ham,syd,tw,ber,tyo`. It must
give the edges changed and longest straights of the table. It compares with master's file, so run it before the landing. After the rebuild: Jakarta CB and Hamburg A3 on
8800, and the lines of every city still all running.

Deletes: the `sharp` helper and the two loops. Edit time: none, this runs only when networks are built. Derived state, track rule rows, goals: none touched.
## What the player will see
In a game started from a real network, track that ran dead straight across the map follows the real line's bends: Jakarta's CB, Hamburg's A3, and Beijing Line 1 and others
after the rebuild. Trips on those stretches take a little longer. The worker adds no changelog item: the rebuild does.
## Not this task
Seoul's Airport Railroad (47 km) and Seohae Line (6.3 km), and Tokyo's Yokosuka and Shonan-Shinjuku lines (6.2 km), are straight because the kept input is
a piece of two points there, so it can't say whether the real track bends. Look at Seoul's Airport Railroad after the rebuild.
## Production files
- `trainworld/pipeline/realshared.py#track_model`
- `trainworld/pipeline/test_real_tram.py`
- `trainworld/docs/architecture.md`
**Time:** 25 minutes for the worker, 5 for the proof. Builder: any; the code is written.
VERDICT: simplest
