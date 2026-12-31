# T-8410: real networks keep the bends in their track

**Call made mid-build, 12-30 20:06 (orchestrator, to t8410):** World data's proof passed on nine networks, so realshared.py stays exactly as it is. The code review (Neon) asks for one test, and I agree: test_a_branch_keeps_its_bends would also pass if trimming did nothing. Add a neighbouring case in test_real_tram.py where trimming must still act: a sharp kink near a lead whose cut stays within LEAD_CUT and whose track then goes on gently, asserting that the kink's points are dropped. Check that it fails when trim returns its points unchanged. No other change; then report again.

**World data orchestrator, 12-30:** settled at 80 m. The check's points (T-8410-check.md) are in. World data's proof also covers Washington and London (`jak,ham,syd,tw,bei,ber,tyo,was,lon`). It lands once the Indonesia run has ended.

One function in `realshared.py`, one constant, one test, one doc sentence. No change anywhere else, so it needn't wait. Lands after T-8395's first landing and before the rebuild of the 63. T-8474 doesn't touch `realshared.py`: the two can land in either order (both add a test to `test_real_tram.py`, in different places).
## Why it happens
Every edge leaves its node along the node's heading for up to 80 m (the lead). `add_edge` then drops mapped points next to the lead until one lies within 45° of it. Where the track leaves its junction at a wide angle and goes on bending away, no point ever does, so the loop runs on:

| Edge | Track leaves its node's heading by | Turn at the lead, by distance past it | Dropped today | Drawn |
|---|---:|---|---:|---:|
| Jakarta CB, Taman Mini - Cawang | 62° | 66° at 55 m, 83° at 424 m, 50° at 2 km, 43° at 3,476 m | 29 of 36 points | 3,476 m straight, 456 m off |
| Hamburg A3, Alveslohe - Henstedt-Ulzburg | 37° | 49° at 118 m, 107° at 1.1 km, never under 45° | 34 of 34 | 4,361 m straight, 332 m off |

On A3 the trimming doesn't even help: with every point gone the lead turns 91°, against 49° at the best mapped point. The loop never looks at that. It is a general fault. In 66 kept city builds, 16 edges run straight for over 3 km where the mapped track is over 20 m away. The loop makes 11 of them (Beijing's Capital Airport Express, L1 in the build and not Line 1, 16.9 km; Washington's Brunswick Line 16.9; Changsha's airport maglev 6.5; Paris Orlyval 5.3; Toronto's Richmond Hill line, RH, 5.2; London's SWR 4.7 (Bagshot - Ascot) and 3.8 (Virginia Water - Chertsey) and GWR 3.4 (Slough - Windsor); New York's N 4.1; and these two). The other 5 have no mapped bends in their input (last section).
## The rule
**Trimming may cut a corner, but the cut stays within 80 m of the points it drops. Where nothing that near turns gently, the gentlest is next, and every bend past it stays.** The far lead counts as the last candidate, so a short piece can still lose all its points as today.

Nothing simpler works. Stopping at a fixed distance keeps sharp points that today are rightly dropped, and shorter leads would move every junction.

**Why 80 m.** All 66 cities, every limit mending the 11 (none is left over 3 km). "Cut" counts points the trimming dropped:
| Limit | Edges changed | Leads newly over 45° (trams) | Straights over 1 km cutting a bend by over 50 m | Longest straight across a bend | Refused hops, Berlin / Tokyo |
|---|---:|---:|---:|---|---:|
| master | | | 76 | 16,957 m, 1,661 m off | 102 / 161 |
| 50 m | 559 | 119 (46) | 0 | 1,769 m, 45 off | 131 / 166 |
| **80 m** | 449 | 75 (26) | 12 | 2,120 m, 69 off (SWR, Virginia Water) | 108 / 165 |
| 100 m | 417 | 59 (22) | 16 | 2,357 m, 99 off (same) | 107 / 165 |
| 120 m | 383 | 42 (16) | 20 | 2,357 m, 99 off (same) | not built |
| 150 m | 359 | 26 (8) | 24 | 2,884 m, 146 off (same) | not built |

80 takes nearly all the gain in the saves: at 100 the refused hops and line minutes are the same, and more bends are cut. No limit above 50 is free of cut bends: at 80 nothing is over 80 m off, which shows close up at some tram corners (below).
## Change
- `realshared.py` `track_model`, inside `add_edge`: a small helper `trim(points, node, lead, far lead)` replaces both `while` loops and `sharp`. It walks out from the lead, stops when the straight from the lead to the point passes over `LEAD_CUT` from a dropped point, and returns the points from the first that turns within `LEAD_TURN_COS`, else from the one with the smallest turn. Called for the start, then on the reversed points for the end. Points under 1 m apart at the start still go, between the two calls, as now. New constant `LEAD_CUT = 80.0`. About 20 lines for 10, comments included. A point on the lead itself counts as a full turn back (cosine -1), so it goes, as `sharp` had it.
- Written out in `artifacts/trainworld/scratch/t8410plan/realshared_final.py` (whole module; diff it against master's).
- `docs/architecture.md` "Real networks", after "Between stations it follows the real track": one sentence with the rule.

Readers: `add_edge` is called only inside `track_model` (station edges, links, arms, pieces). `track_model` is called by `realcorridors.py` `build` and three tests. The output's form is the same, so `reallevels.py`, `realauto.py` and `realsave.rs` need nothing.
## What changes, by city (kept inputs, old rule -> new)
| City | Edges changed | Bent track drawn straight >1 km | Longest | Curves under 60 m | All lines, one way, min |
|---|---:|---:|---:|---:|---:|
| Jakarta | 2 of 177 | 1 -> 0 | 3,476 -> 436 m | 28 -> 30 | 583 -> 585 |
| Hamburg | 6 of 341 | 4 -> 0 | 4,361 -> 535 m | 54 -> 53 | 966 -> 968 |
| Sydney | 3 of 598 | 3 -> 0 | 1,468 -> 917 m | 138 -> 137 | 1,537 -> 1,537 |
| Taiwan | 10 of 715 | 5 -> 2 | 2,861 -> 1,145 m | 104 -> 106 | 4,013 -> 4,016 |
| Beijing | 3 of 597 | 3 -> 2 | 16,957 -> 1,138 m | 22 -> 21 | 1,439 -> 1,443 |
| Berlin | 48 of 2,070 | 1 -> 0 | 1,356 -> 900 m | 425 -> 446 | 5,270 -> 5,288 |
| Tokyo | 31 of 2,171 | 27 -> 23 | 6,166 -> 6,166 m | 322 -> 332 | 4,075 -> 4,081 |
| All 66 | 449 of 36,435, in 51 cities | 129 -> 60 | | 4,889 -> 5,040 | |

- Saves built for those seven with the 12-29 `realsave.exe`: every line runs, no "curve too tight", capacity rows the same, no new validation error (Beijing's two and one of Tokyo's clear).
- **Hops the tracer refuses** (drawn through their raw corners): Jakarta 10 -> 9, Hamburg 15 -> 15, Sydney 55 -> 57, Taiwan 46 -> 48, Beijing 73 -> 74, Berlin 102 -> 108, Tokyo 161 -> 165.
- **Slowest place on an edge**, from each save's 25 costliest: Tokyo 899 (Arakawa tram) 21 -> 18 km/h (12 at 50 m), 931 24 -> 29, and 1266 (29) and 1904 (22) join the list; Berlin 67 29 -> 26, 510 41 -> 39 (19 at 50 m); Jakarta CB 38 -> 25 and edge 7 21 -> 25; Hamburg 282 34 -> 43.
- **Sharper turns:** of the 449 changed edges 293 leave their lead more gently, 34 the same, 122 more sharply; 75 of those are newly over 45° (26 on trams). In all 1,142 -> 1,209.
- **Lines slower by over half a minute:** Beijing L1 3.4 min (of 19) and Xijiao 0.6, Jakarta CB 1.8, Taiwan's Shen'ao 1.6, Hamburg A3 1.0, 5 in Tokyo (0.8 at most) and 13 in Berlin (M4 most, 1.3 of 40).
- **Pictures** of the saved track, master left, new right (`scratch/t8410plan/pic_*_c80.png`): Jakarta CB lies on its mapped track all the way and joins smoothly. Berlin 510 (lines 16 and M6) still cuts its S-bend by about 80 m, a little nearer than master. Tokyo 899 is nearer its track, with one tight corner. None looks broken. Corners were rounded by the drawing script.
- Sydney needs only the rebuild: with master's `geom` step BMT Lithgow - Rydal (11.5 km straight in the kept build) follows its track, and so does Jakarta A. Hamburg's other straights over 3 km (RB61, RB71, RB81, RB82) lie on track that is straight.
## Tests
New in `test_real_tram.py`, class of `test_a_line_end_has_room_to_turn`, `test_a_branch_keeps_its_bends`, citing `docs/architecture.md` "Real networks": a straight metro line, and a second one leaving it at a junction (no stop there) at 60°, on a branch that bends away for 90° at 1,500 m radius. With the branch drawn from the junction and towards it, the laid edge has no straight over 1 km and stays within 60 m of the branch. Master fails both ways (2,080 m straight, 382 m off); the new rule gives 392 m and 47 m. The scene is in `artifacts/trainworld/scratch/t8410plan/proto.py`. No expected result changes: all 102 tests pass on the trial module. Worker's check: `venv/Scripts/python.exe -m unittest discover -s trainworld/pipeline -p "test_real*.py"`.
## Proof world data runs, before landing (about 3 minutes, one core)
In `artifacts/trainworld/scratch/t8410plan/`: copy the tree's `realshared.py` there as `realshared_tree.py`, then run `C:/Users/anita/projects/maps/venv/Scripts/python.exe cmpr.py tree jak,ham,syd,tw,bei,ber,tyo`. It must give the edges changed and longest straights of the table. It compares with master's file, so run it before the landing. After the rebuild: Jakarta CB, Hamburg A3 and Tokyo's Arakawa tram on 8800, and the lines of every city still all running.

Deletes: the `sharp` helper and the two loops. Edit time: none, this runs only when networks are built. Derived state, track rule rows, goals: none touched.
## What the player will see
In a game started from a real network, track that ran dead straight across the map follows the real line's bends: Jakarta's CB, Hamburg's A3, Beijing's Capital Airport Express and others after the rebuild. Trips on those stretches take a little longer. The worker adds no changelog item: the rebuild does.
## Not this task
Seoul's Airport Railroad (47 km) and Seohae Line (6.3 km), and Tokyo's Yokosuka and Shonan-Shinjuku lines (6.2 km), are straight because the kept input is a piece of two points there, so it can't say whether the real track bends. Look at Seoul's Airport Railroad after the rebuild.
## Production files
- `trainworld/pipeline/realshared.py#track_model`
- `trainworld/pipeline/test_real_tram.py`
- `trainworld/docs/architecture.md`
**Time:** 25 minutes for the worker, 5 for the proof. Builder: any; the code is written.
VERDICT: simplest
