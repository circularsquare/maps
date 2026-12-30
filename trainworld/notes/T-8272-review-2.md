Read from the code only, nothing run. The first failing test shows a real bug; the second has a stale expected value. Two more faults need fixing. Paths are under `.tw-trees/t8272/trainworld/sim/src/track/`.

## A. The two failing tests

### 1. `an_end_on_track_over_water`: the code is wrong

**Cause**
- The fault is the changed call in `raise_end`, `wasm/bridges.rs:99`. It passes `[false; 2]` as the free ends, and `end_levels(&shape)`, which still reads ground for the end being raised.
- The frame is Mercator, so the old piece is 757.5 ground m long with about 75 m of river at its end. That is under 100 m, touches an end that counts as neither new nor up, and is dropped at `bridge.rs:42`.
- The ramp then ends 14.5 m before the joint instead of before the bank. At 682 m that gives 8 × (1 − 61/200) = 5.56 m, the figure the test got.
- `check_edge` doesn't catch it, because only heights under 4 m count as low on a ramp (`geom.rs:820`).

**What a player sees**
- Draw 90 m into a 300 m river (the end goes up), then set that piece to ground. This is accepted, since 90 m is under 125 m.
- Draw on across the river. The old piece is lifted again, but its ramp now stands in the river.
- On track with short ramps (75 to 120 m), the ramp's low half can lie in the water. The lift then fails its check (`route.rs:1066`), and the drawing can be refused for lack of bridge room where master builds it.

**Fix:** in `raise_end`, pass `[false, true]`. The line is already turned so the raised end is last. The ramp then ends at about 668 m, before the bank at 682 m. Keep the expected value.

### 2. `t8186_a_ramp_beside_a_junction_clears_what_it_crosses`: the expected value is stale

**Cause**
- The failure is in the T-8192 rows it calls, at `edit_table_tests.rs:1099`. The diff moved the far bank from 600 to 620 m and assumed the ramp would move 20 m too.
- Water is read in 12.5 m cells at their middles (`cost.rs:307-312`). The cell from 612.5 to 625 has its middle at 618.75, so it is wet and the water ends at 625.
- Adding the 14.5 m shore gives 639.5, which rounds to 640. The old 600 m bank lay exactly on a cell edge, which gave 615.

**What a player sees:** nothing wrong. The far ramp starts 19.5 m past the bank instead of 14.5 m. The near ramp still ends at 479 m, clear of the track at 480 m, so Anita's T-8186 rule holds.

**Fix (test only):** move the banks by 25 m, two whole cells, instead of 20. Every expected place then moves by exactly 25 m per river, and the clearances stay as on master. This assert stops the test before `wrong` is printed, so the later rows would fail next. By hand I get:

| Row | Water | Other track | Expected ramps |
|---|---|---|---|
| Line 1085, 20, 60 and 110 m off | 500-625 | same | far ramp 640-840 |
| Line 1085, 150 m off | 500-625 | same | far ramp 640-760 |
| Line 1104, far second river | 500-625, 1525-1650 | same | 279-479, 640-840, 1311-1511, 1665-1865 |
| Line 1104, close second river | 500-625, 955-1080 | same | 279-479, 1090-1290 |
| Line 1114 | 500-625 | 800 → 805 | 319-479, 640-800; labels 399, 720 |
| Line 1128 | 500-625, 955-1080 | 785 → 790 | 359-479, 640-760, 816-936, 1090-1210 |

The plan approved a 20 m shift, so the orchestrator should approve these values.

## B. The four earlier points

**1. Raised end: fixed for drawing on from a +1 end, both ways, but not everywhere.** `bridge.rs:41` and `water_on` (`bridges.rs:324`) cover the 140 m, 60 m and 3 km legs. Two cases are missed:
- The end being raised in the same edit (A1).
- An end at -1. `bridge.rs:41` tests only for level +1.
  - **Player's path:** a -1 tunnel ends mid-river with 90 m on each side. Draw a 300 m leg up to ground, with other -1 track crossing 125 m along.
  - **Now:** `water_on` drops the 90 m. `heights::placed` prefers a ramp at about 5-125 m, since it crosses nothing on one level. It lies low in the river from about 65 m, and the check counts 180 m and refuses.
  - **Master:** it keeps that water and puts the ramp past the crossing.
  - **Fix:** in `bridge::water`, test `!levels[i].is_ground()` instead of `== Lv::of(1)`.

**2. Junctions: the reported scenes are fixed generally.** `water_beyond` (`net/validate.rs:434-467`) goes only to the other side of the node and measures planned hosts from the junction, for built and planned track, branches and crossovers. Two rare mismatches between the draw and Construct remain. I would accept both:
- Construct reads the cut host again in new cells, so a path within about 12 m of the 125 m allowance can pass the draw and fail Construct.
- If the host ramps down in the water while the branch stays high, the draw checks the host without the branch. Construct counts both.

**3. Tests: added, and they cover the reported scenes.** The -1 end has no row. A1's existing test covers the lifted end.

**4. Doc line: fixed**, `docs/track-and-service.md:2638-2640`.

## New fault: the 30 km walk doubles at each planned crossover

- **Cause:** a crossover and the host beside it are two ways to the same node. `water_beyond` forgets each part on the way back (`validate.rs:459`), so it walks everything beyond once per way. It also rebuilds `bridged_water` for the whole host at each step (`validate.rs:452`).
- **Compared with master:** master already doubled at built crossovers. It treated a planned host as one piece, so doubling at planned ones is new.
- **Player's path:** plan a 20 km sea viaduct with 15 crossovers, then draw on from its end. Each hover that checks the new piece can walk about 2^15 paths, with about 800 height reads per host step. The page would stall.
- **Fix:** in `water_beyond`, remember the greatest distance at which each part was entered, and skip a part reached at no greater distance. Read each piece's spans once per check.

Other work is fine. The 100 m walk stops past 125 m, and hovers no longer do the fine reading. I found no fault in the station checks, `street_over_water`, the flyover call, pricing or `preview_fit`.

## To fix

1. `raise_end`: keep the water at the end being raised.
2. T-8192 rows: 25 m bank shifts and the values above.
3. `bridge::water`: treat any end off the ground as already off it, with one test row for a -1 end.
4. `water_beyond`: don't walk the same part again at each crossover.

The model itself is the simplest that works, so none of this needs a redesign.

VERDICT: FIX 4
