# T-8551 plan: a real ring runs round

Written 12-31 against tree t8533 (T-8518 with T-8533 on top). Line numbers are that tree's. Scripts and trial builds: `artifacts/trainworld/scratch/t8551/`.

**30 lines in 19 of the 63 networks have this fault, not six in three.** The T-8518 trial looked at nine cities.
**A draft of the rule was run in scratch and closes all 30** (it told rings by an angle below 0, which picks the same lines as the 25° test below). Berlin needs a second small change (part 2), or its Ring gets eight full places.

## Where the two ends part
The stop list is right: every one of these lines has the same station first and last. Placing them on corridors is right too: 29 of the 30 have both ends on one corridor node.
They part in `pipeline/realshared.py` `track_model`, which turns a corridor node into platforms:

1. **Two groups.** Track ends become one station where a line runs from one to the other (`realshared.py:147-150`). That loop only takes neighbours along the path, so it never
   joins a ring's last piece to its first. One corridor node becomes two groups, each with its own platform.
2. **Pushed aside.** The second group's platform would stand on the first, so it moves 8 m over (`:501-502`). That is the 8 to 10 m seen in most cities. Each then counts as a line
   end short of room to turn and is moved farther out (`:566-593`): Berlin 31 and 39 m in the model, 51 and 64 in the save's stretched metres.
3. **Two platforms in one group.** Where another pattern runs through and joins the groups (Shanghai 4, Zhengzhou 5, Xi'an 8), the ring's start and its end are still two visits
   (`:183-187`), each charged as a train turning (`platform_s`, `:189-197`). With enough trains `share` (`:357-377`) gives them separate platforms.

Later steps only read the result. `realsave` takes the stops as given (`realsave.rs:475`), `loop_kinds` needs first stop = last stop, and `merge_old_stations` never joins two stations.

**Why the ten right ones escape.** Only two are rings: Moscow's two 14s. Each runs through the other's first station, which joins the groups, and they have few enough trains for one
platform. The other eight aren't rings. They come back on the very piece they left by, so both ends are one piece end: Dubai's tram, four London lines (two from Cannon Street, two from
Waterloo), Melbourne 35, Osaka P and Shanghai T2.

## Every line with this shape in the 63
From the 63 shipped saves (`scan.py`) and the kept plan of each city (`why.py`). "Angle" is the cosine between the track it leaves by and the track it comes in by: -1 straight on, 1 back along the same track.

| | Lines |
|---|---|
| Rings stored open (30) | Beijing 2, 10. Berlin S41, S42. Chengdu 7. Chongqing Loop. Guangzhou 11. Hong Kong 705, 706. Kaohsiung C, and again in the Taiwan network. Madrid L6, L12. Moscow metro 5, 11. Nagoya M. Osaka O. Saint Petersburg tram A. Sapporo SC. Seoul 2. Shanghai 4 (two patterns). Singapore SKLRT (two loops), PGLRT (two loops). Xi'an 8 (two patterns). Zhengzhou 5 (two patterns) |
| Rings stored right (2) | Moscow 14 (two patterns) |
| Come back on the same track and turn, stored closed (8) | the eight above |
| Comes back on the same track and turns, stored open (1) | Singapore BPLRT at Choa Chu Kang, angle 1.0. Stays as it is |
| Two stations of other names, stay two | Brussels 2 (Simonis, Elisabeth), Saint Petersburg T1, Istanbul T3 (241 m), Hiroshima L (252 m) |

- Rings have angles from -1.0 to about -0.5, except Sapporo, which closes at a street corner: -0.05. Everything that turns back has 1.0. Nothing lies between.
- Singapore's PGLRT west loop is the 30th ring. One end is on mapped track and the other is not, so it has two corridor nodes 12 m apart.
- Istanbul T3 is a ring in reality, but its route doesn't list the first stop again. Not covered here.

## The rule
**A line whose first and last stop are one station runs through it like any other stop, unless it comes back along the track it left by.**

It already holds for every stop between the ends ("A line that runs through a junction leaves it by another side than it came in"); this drops the exception for the closing stop.
Nothing simpler works. Joining the two stations afterwards needs the pushed-aside track undone. Joining by name would need a distance, and would join Choa Chu Kang's two platforms.

### Part 1, the network step
1. `realshared.py#track_model`: find the rings once, where each line's piece ends are listed. A ring's first and last corridor node are the same, and its two tracks there don't lie
   side by side (within 25°, the angle `realcorridors.PARALLEL` already uses for that; one constant, shared).
2. For a ring, the move from last piece to first counts like every other move: in the grouping, in `through` (which puts the two on opposite sides) and as one visit with an
   arriving and a leaving end. Its last stop takes the first stop's platform.
3. `share`'s hold for that visit reads both the last piece and the first, as other visits read the pieces either side.
4. `realcorridors.py#build`: a line whose first and last stop are one station has one corridor node for both. Only PGLRT west changes.

### Part 2, Berlin's trains
S41 and S42 are each stored both ways, asking 18.25 trains an hour each, so the Ring is full whatever we do. With part 1 alone, 8 places at high and 8 at medium go to 92-100% used, with
waits of 3 to 5.6 minutes at each. Under today's rule there are 0.

`fit_trains` (`real_finish.rs:120`) cuts lines to 90% once, and counts trains from a round trip that seems to include waits at the full places. Running `--resave --finish` on the built
Berlin, which fits once more, brings it to 0 places. Loading it and saving again without the fit leaves all 16, and the reroute in that step changed no line, so it is the second fit. **The change: `fit_trains` repeats while a place is still over its target, with a fixed most.** A city with no such place after the
first pass is not touched.
That fit ran on a network loaded from its save, not straight after the first one. The builder checks first that two in a row do the same; if they don't, stop and report.

### From the plan check (12-31, notes/T-8551-check.md), all four taken
1. `realcorridors.py` imports from `realshared.py`, so the shared angle is defined in `realshared.py` and imported by the other. A ring is told by `u_a @ u_b <= cos(25°)`, never with the
   absolute value (a ring that runs straight through has -1).
2. A line counts as a ring only when both its first and its last stop were matched to the track and both lie on the same node.
3. `fit_trains` also stops when a pass changed no line's trains. The builder counts, on three networks without a ring, whether a place is over target after the first pass (then they change too): in the report.
4. Commands: `venv/Scripts/python.exe -m unittest trainworld/pipeline/test_real_tram.py`, `agent_cargo.py test real_finish`, `agent_cargo.py cargo build --bin realsave`; the trial through a script in the tree's own scratch folder.

## Trial, in scratch (corridors step again, then T-8518's realsave; old rule -> ring rule)
| City | Trains/h, whole network | Terminals | The rings, trains/h |
|---|---|---|---|
| Berlin, part 1 only | 838.9 -> 841.3 | 183 -> 179 | S41 9.7 -> 10.1, S42 9.1 -> 9.0. S8 and S85 gain, S46 10.5 -> 8.0 (asks 8.75) |
| Shanghai | 359.5 -> 359.2 | 55 -> 51 | 4: 7.4 -> 7.3 and 6.4 -> 6.3 |
| Zhengzhou | 194.3 -> 195.0 | 24 -> 20 | 5: 9.8 -> 10.2 and 6.9 -> 7.1 |
| Hong Kong | 302.5 -> 303.1 | 56 -> 52 | 706 10.2 -> 10.3, 705 10.4 -> 11.1 |
| Sapporo | 106.1 -> 106.6 | 17 -> 15 | SC 10.3 -> 10.8 |
| Singapore | 152.2 -> 165.1 | 29 -> 21 | asking 4.75 to 6: 5.1-6.8 -> 6.4-11.1 (whole pairs of trains, the rule rings already have) |
| Moscow | 857.3 -> 859.5 | 145 -> 141 | 5: 18.9 -> 20.9, 11: 14.6 -> 14.7, both 14s the same |
| Beijing | 520.7 -> 520.1 | 71 -> 67 | 2: 18.5 -> 18.1, 10: 20.2 -> 20.0 |
| Madrid | 391.9 -> 392.9 | 59 -> 55 | L6 18.3 -> 18.7, L12 14.5 -> 15.2 |
| Osaka, Seoul, Chengdu, Chongqing, Guangzhou, Xi'an, Kaohsiung, Taiwan | each within 0.7 | 2 fewer each, Xi'an 4 | each within 0.7 |

Every line runs, no turnback refused, 0 full places outside Berlin. Berlin fitted again: 20 and 18 trains on S41 and S42 instead of 28 and 26, 0 full places.
Nagoya and Saint Petersburg were tried in the network step alone. There, in all 19 cities: the same lines, the same number of stops on every line, no new reversal. London, Dubai and Melbourne come out identical.
Shanghai is compared with the T-8518 trial's build, the others with the old rule run the same way.

## What else the rule touches
- Stations of one name stay as they are. The rule reads one line's own first and last stop, never names, and joins nothing between lines.
- Other lines at a ring's station: one platform pair fewer there where the ring had two.
- Names and keep lists go by station name, and those don't change. `realauto.retry_ends` already skips a line whose ends are one node.
- Stops and waypoints: real networks have no waypoints, so nothing to match.

## Readers (grep in `realshared.py`)
| Thing | Read at | After |
|---|---|---|
| groups (`find`) | 148, 170, 180, 187, 582, 672, 735 | gains the ring's closing move |
| `through` | 171-176, 341, 347 | the same |
| `visits` | 182-187, 200, 265, 392, 525 | a ring has one visit fewer |
| `plat_of` | 209, 450, 529, 726 | the last stop has the first's |
| `line_ends`, `line_stops` | 141, 151, 161, 165-187, 331, 431, 709 | unchanged |
| `gstops` | 177-180, 404, 504, 587, 764 | unchanged: both stops, one group |

Owner of all of them: `track_model`. `fit_trains` is called at `realsave.rs:641` and `:986`.

## Deletes
- Nothing to delete: no repair or name list exists for this. The rule adds none.

## What the player will see
In a new game from one of the 19 networks, trains on these lines run round without stopping to turn, and the line has one station where it closes, not two side by side. The Terminal there goes if no other line ends there.
Games already started keep what they have (T-8550 is the same for Moscow 14). No new text. One changelog item: ring lines in real networks run round instead of turning back.

## Not asked for
- Berlin's S41 and S42 are one direction each in reality, but each is stored both ways, so the Ring has twice its trains. The same goes for Hong Kong 705 and 706. Should such a pair be one line? Its own task.

## Edit time, derived state, rule rows, goals
No edit or preview code. No derived state. 0 rows added to or removed from `docs/track-rules.md`. No refusal added.

## Production files
- `trainworld/pipeline/realshared.py#track_model`
- `trainworld/pipeline/realcorridors.py#build`
- `trainworld/sim/src/real_finish.rs#fit_trains`
- `trainworld/pipeline/test_real_tram.py`, new test beside `test_a_line_end_has_room_to_turn`
- `trainworld/docs/architecture.md`, "Real networks": the rule at "A line that runs through a junction leaves it by another side", and the repeat at "At each demand level, lines share room"

## Tests
- Python, with that test's hand-made corridors: a ring of four pieces has one node for its first and last stop and no end moved out; the same with a second pattern through it and
  enough trains for two platforms; a line out and back on two pieces side by side keeps two.
- Rust, in `merge_shares_room_without_cutting_a_separate_line`: its last assertion (no place over target) also on `scenes::double_ring` with more trains than fit.
- Done: Berlin, Shanghai and Singapore built in scratch. All their rings closed, as many lines and stops as with the old rule in the same run, and no more full places than the old rule has.

## Minutes and when
- Build 40, plan check and review 20, three-city trial 10, landing after that: about 75 to 90 in all. Estimates, from the size of the change and my trial's times.
- **Not before 9:45.** Part 1 alone could be written and tried on Berlin by then, but Berlin would ship with eight full places, and part 2 is Rust, still to be proved in the program itself, with the tests to run while the cores are taken.
- **Rebuild the 19 on their own afterwards:** `bei ber chg cho gua hon kao mad mos ngo osa sai seo sha sin spk tw xia zhe`. About 30 to 40 minutes, a guess from their share of today's 1 h 45.
  Cheaper if it suits: put these 19 last in today's run. If this lands before the run reaches them, they are built once.
- Builder: Neon, or Sonnet. The rule is settled; part 2 has the one stop condition above.

VERDICT: simplest
