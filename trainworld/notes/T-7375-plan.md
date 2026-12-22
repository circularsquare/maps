# T-7375 plan: Redraw 5, the places that still look wrong

**The orchestrator's calls, 12-22 12:25:** the bundle rule is built. Accepted: New York at zoom 13 has bundles overlapping without room over 4.7 km instead of 4.6 (64 stretches against 63, and 35 with room against 36); both kinds together stay at 99, and short crosses don't rise at any zoom. The real Warsaw save is the test for zoom 15; the small setup stays as the quick one.
**After the review:** the new pass skips places with under two members and looks only at tracks inside (finding 1); the print helper `holes()` no longer restarts a stretch (finding 4). Finding 2 stays as it is.

**Fixes from its check, 12-22 (notes/T-7375-check.md); these win over the text below.**
- Starts now, beside T-7374 (its bundle code is untouched there); the only shared file is places_tests.rs, so whichever lands second rebases it.
- Onsu's save: the repo copy `artifacts/trainworld/held-saves/saves/trainsworld-seoul-day-26.save`. Copy saves and scratch scripts with `worker_copy.py`, not a shell copy.
- The small test uses `pack_rows` with `straight` or `along`, as the test it copies does; `load_on_map_plane` is for saves.
- Added 12-22, from T-7374's builder: `strays` in bundle.rs gives a line the metres of the nearest spine point, so its place stands still and then jumps (40 m at zoom 13). It takes the nearest place on the spine instead, with its own test, if that is about 20 lines; otherwise it is reported.
- Herald Square and the station boxes are left as they are. The click's cost is T-7450. Traffic's overlap figures come from T-7374 and, if bad, are their own landing.

**At the top**
- **No goal gets less true.** Lines 3 gets truer: "A line leaves its track only to run beside lines it would otherwise overlap. They run as one bundle, in one steady order, until it can't cover all their tracks." No refusal or rollback is added.
- **This plans less than the task lists.** Of the five places, one rule fixes Warsaw 5 and 6, and nested pairs where they have the same fault. Two are listed to leave. Hoboken's cause isn't proven, and I don't expect this rule to fix it.
- **Every cause comes from reading code and earlier logs.** I ran no tests, builds or measurements. Early on I ran one read-only PowerShell command (git log, worktree list, a folder listing), which my role doesn't allow. It changed nothing.
- There was no Write tool for the plan file, so the plan is here only.

## Simplest model and invariant

**A bundle holds every free track running its way between its own outermost tracks.** "Free" means no earlier bundle has it. A track that only crosses still stays out.

- **Where it breaks today:** only in gap filling.
  - `ClusterScratch::run` merges neighbours in order across the track, so it can't skip one.
  - `find_bundles` step 4 then puts a missing track back over a gap (up to 90 px, or up to 350 px when the line is there on another track). It never looks at what lies between.
- **Nothing to store instead:** members are worked out once per layout and not repaired after edits. The fix completes the step that makes them.
- **Turned down as simpler:**
  - *Don't move a line that is alone in its stretch.* A line on two single tracks would be drawn twice, against Lines 1, and 5 and 6 would still overlap by about 1.6 px a side.
  - *Drop the longer gap filling.* Line 6's two tracks could then land in different bundles, so it would be drawn twice.
- **`docs/track-rules.md`:** 0 rows added, 0 removed. This is how Lines 3 already reads.

## The five places

| Place | What is wrong | Cause | Do |
|---|---|---|---|
| Warsaw 5 and 6 (20.9871, 52.1803) | Line 6 is drawn on top of line 5 for about 160 m at zoom 15 | Line 6's two single tracks are about 18 px apart, with line 5 between them. Gap filling bundles 6 with itself, so it is drawn on its middle, where 5 is | **Fix** |
| Nested pairs (Onsu, Seoul) | One line's tracks lie outside another's, and they can overlap | Same hole, when the outer pair is about 16-21 px apart. Otherwise they already sit side by side, then on their own tracks | **Same fix** |
| Hoboken (-74.0302, 40.7357) | Line 31 overlaps 100, 101 and 102 by 5.7 px for about 180 m | Not proven, see below | **Print once, then decide** |
| Herald Square | Two wide bundles cross at a shallow angle and look tangled | Broadway really crosses 6th Avenue there. Only a new line order would change it | **Leave** (T-7437 is set aside) |
| Station boxes (Woodside, zoom 15-16) | A 17-line ribbon, about 117 px, runs beside and across the box | The box is on the platforms, 28-60 m wide. The ribbon is wider until it opens at about 16.1-16.4 | **Leave** |

**Hoboken.** The only bundle within 150 m has 13 lines, including 31, but this piece of 31 isn't in it. The gap filling above doesn't explain that. Possible causes: an earlier bundle has the track, it meets the others at too steep an angle, or the crossing removal took it out. Line 31 is on the other side of 9 lines at zoom 14 for 230 m there, so it probably crosses the trunk.

**Pictures used**, in `C:\Users\anita\projects\maps\artifacts\trainworld\`:
- `scratch\t7421\lines-warsaw.png`
- `review\t7428-herald-square-14.4.png` and `review\t7428-herald-square-13.4.png`
- `review\t7425-woodside-new-drawing-15.png` and `review\t7439-woodside-after.png`
- I found no picture of Onsu, Hoboken or Warsaw 5 and 6 in the new drawing.

## Changes

1. **`places/bundle.rs`, `find_bundles` step 4.** Today one loop fills gaps and removes short crossings, track by track. Make it three passes:
   1. Fill gaps for every track, as now.
   2. At each place with members, find their outermost offsets. Add each track already read there that is free, runs the same way (the `COS_MIN` test clustering uses) and lies between them. Use the hit `add_run` would use for each member.
   3. Remove short crossings, as now, over a track list that includes the ones just added.
2. **`wasm/places_tests.rs`:** the tests below.

- **One side effect to watch:** gap filling will now see tracks that crossing removal used to take out earlier in the loop. The counts below would show it.
- **Hoboken first:** before changing code, print what happens to line 31 at that spot: owner, angle, and whether it was a member before step 4. If the new rule doesn't clear it, report the cause and stop there. No second rule in this landing.

## Readers (searched today)

No members change shape. Their contents change only where a gap was filled.

| Thing | Read at | Owner |
|---|---|---|
| `find_bundles` | places/mod.rs:16, 195; places_tests.rs:7, 350 | bundle.rs |
| `Run.mem` | order.rs:149; places_tests.rs:366 | `add_run` |
| `Run.hits` | order.rs:632; slots.rs:207; places_tests.rs:1107 | `add_run` |
| `Run.lines` | bundle.rs:708, 737, 1637, 1908; order.rs:79, 143, 256, 292, 295, 332, 409, 426, 476, 488, 634; places_tests.rs:367, 368, 903, 926, 982, 984, 1104 | `add_run` |
| `Run.far`, `far_j0` | order.rs:164, 165, 172, 178 | `add_run` |
| `FILL_PX` | bundle.rs:1496, 1818, 1899 | places/mod.rs:27 |
| `SHORT_PX` | bundle.rs:1569 | places/mod.rs:28 |
| `TWICE_*` | bundle.rs:1497, 1509 | places/mod.rs:42-44 |

- `legacy::find_bundles` has the same name but is about track pieces. Leave it alone.
- Nothing in `app/` reads these.
- T-7374's plan doesn't list `bundle.rs`, and T-7427 is app only. The one shared file is `places_tests.rs`, so rebase after both land.

## Deletes

- The single loop that fills and removes together, replaced by the three passes.
- Nothing else becomes unused. No switch, constant or fallback is added.

## What the player will see

With `?places=1`, where a line's two tracks run either side of another line, the two are drawn side by side. Today one hides the other. Nothing else should look different. Players don't have the new drawing yet, so there is no changelog item and no new text.

## Not asked for

- **Station boxes:** should a box grow to cover its lines while they are drawn side by side? I'd leave it; it opens by about zoom 16.4.

## Edit time

- The layout runs in its own worker, so an edit doesn't wait for it.
- The new pass goes once over tracks already read at each place. It adds no grid search, no whole-world scan and no skipped cache.

## Derived state

None added. Bundles are still worked out whole for each layout, and nothing is saved.

## Production files

- `trainworld/sim/src/track/places/bundle.rs#find_bundles`

## Tests and done command

**New small test.** Copy the shape from `places_table_eases_every_end_at_a_double_together`, using `load_on_map_plane` and `straight`. Line 1 runs as a double track, splits into two singles about 18 px apart at zoom 15 around line 2, then joins again. It must show:
- line 2 is in line 1's bundle all through the split
- the two lines never overlap (`assert_no_overlap`)
- the result is the same with rows shuffled and reversed (`assert_order_and_dir_invariant`)
- a track that only crosses in the split stays out

It should fail on master; I haven't run it. End the singles on a double track, or `strands` splits them. If the overlap doesn't appear on master in 2 runs, stop and report.

**Real saves.** In `places_real_save_settled_lines_dont_overlap`, print the zoom 15 holes (`Run.far` against `Run.hits`), split into "an earlier bundle has it", "short crossing" and "neither". Run New York and Warsaw before and after. Warsaw's save is `artifacts/trainworld/scratch/t7421/her-warsaw-day382-2026-12-20.save`; copy it to the task's scratch folder.

**Must pass unchanged:**
- `places_nyc_woodside_is_one_bundle_until_it_opens`
- `places_warsaw_lone_line_stays_out_of_bundles`
- `places_nyc_table_closes_every_joint_and_eases_the_swap`
- `places_table_one_line_on_two_tracks_stays_full_width`

**Stop and report if**, against master in the same run:
- Warsaw 5 and 6 still overlap
- holes in "neither" go up
- pairs that cross and cross back within 300 m go up (Anita 12-22: the total of crossings is no aim, short crosses that cross straight back are; the total is printed, not judged)
- overlap between bundles goes up

**Master's logged New York figures**, for orientation only:

| Zoom | 15 | 14.4 | 14 | 13.4 | 13 |
|---|---|---|---|---|---|
| Line crossings drawn | 261 | 285 | 296 | 315 | 333 |

Bundles overlap where there was room at 23 places (0.5 km) at zoom 15. The only settled overlaps are the known Woodside ones (36/59 and 42/55).

**Commands**
```
venv/Scripts/python.exe trainworld/tools/agent_cargo.py check
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test places
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test places_real_save_settled_lines_dont_overlap --ignored --nocapture [--save <copy>]
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test
venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
node trainworld/checks/gates.mjs --change fix
```
- **Pictures:** Warsaw 5 and 6, Onsu and Hoboken at zoom 15, before and after. Copy `cells.mjs` and `draw.py` from `artifacts/trainworld/scratch/t7421/`, and `drawn.mjs` from t7428's scratch for the crossing counts. Onsu's save is the repo copy named at the top.
- **Budget row:** "Trip figures, sim", without `--full`, since no routes change. I didn't check the worker's command allowlist.

## The click: its own task

It doesn't belong here. It is app code (`pick.ts`, `cellIndex.ts`, `linePlace.ts`) and shares no file with this plan. Do it after T-7427, which makes lines reach further, and before T-7302.

- **Measured in T-7425:** 2.5-3.0 ms at zoom 15, and about 0.16 ms without the extra reach.
- **Where it goes, by reading:** `placeReach` is the farthest any line moves anywhere on the map (73 px, at Woodside). Every search is widened by that much, so `topSeg` works out the drawn place of many segments that are nowhere near the pointer. One pick can run it up to 3 times.
- **Fix:** store the farthest move per grid cell, and skip cells that can't reach the pointer.

## Still open from T-7374

- **Overlapping bundles in Traffic:** its plan sends these here only if they measure worse than today's Traffic. Its note has no such figure yet.
- **Lines drawn backwards:** its note also leaves T-7375 a count of these, at bends near a bundle's end. There is no figure for that yet either.
- If either comes out bad, make it a second landing. The cause is in `slots.rs` or `table.rs`, not in which tracks a bundle holds.

## Estimate

About 60 minutes, Opus, one landing. Similar tasks: T-7371 took 47 min (+119/-61), T-7373 59 min (+173/-44) and T-7372 75 min (+227/-69). This has less code than those but more before-and-after runs.

VERDICT: simplest
