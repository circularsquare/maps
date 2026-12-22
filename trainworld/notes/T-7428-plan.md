# T-7428 plan: one order for a bundle's lines at zooms 13, 14 and 15

**Call made 12-22 (orchestrator, on t7428's final report):** accepted: where a line's track isn't read at a place but zoom 15's bundle there lists it, it counts as in that bundle and takes its order. A bundle staying whole wins over an unread line keeping its previous side, which holds for lines in no bundle. The bar of 0 km on opposite sides is met well enough at 4.7 and 3.8 km (287.6 and 181.0 before).

**Call made mid-build, 12-22 (orchestrator, to t7428), after its review:** back to the plan's sort: zoom 15's groups are ordered first and stay whole, then the lines inside each group take zoom 15's order. Pair by pair sorting goes, since three lines can go in a circle and fall back to line numbers. A tie in offset (0 included) keeps the order there was. Ranks are read once per place, so a place costs at most the square of its lines.

**Call made mid-build, 12-22 (orchestrator, to t7428), on the counts and pictures:** go on as it stands. The stop rule on side changes is lifted: counted alike, zooms 14 and 13 draw 11% and 27% more crossings than 15 (291 and 332 against 261), and 12 to 23 fewer pairs cross straight back at 14.4 and 13.4. The hand-over rule stays out. Jamaica and Mott Haven look worse zoomed out, because zoom 15 puts a crossing where the tracks don't cross and 14 and 13 now copy it: T-7437, before T-7302.

**Call made mid-build, 12-22 06:50 (orchestrator, to t7428), after its stop on the side changes (512/405/575 to 520/1,044/1,235 at zooms 15/14/13):** the approach stays for now; it is judged on pictures. First count the changes where a line enters or leaves a zoom 15 bundle at zoom 15 too, so the three zooms are compared alike. Where two lines are each in a zoom 15 bundle, a hand-over from one bundle to the next may read either bundle's order (one rule, no distance limit, about 40 lines at most). A line whose track isn't read at a place keeps its previous side: confirmed. Then pictures, master against the tree, at Woodside and the worst places.

**Fix from its check (notes/T-7428-check.md):** the timing worker copies `time.mjs` to `artifacts/trainworld/scratch/t7428/` and builds with `--label t7428` first.

Written 12-22 from tree t7421's uncommitted files. Start once T-7421 is on master, and re-read the names below then. Rust paths in the text are under `trainworld/sim/src/track/`.

## Know first
- **Not all of the task's Goal is reached.** Below the opening zoom, no two lines swap sides between zooms any more. While a bundle opens (0.2 of a zoom), lines still pass each other where their tracks lie the other way round from the bundle's order. Avoiding that means drawing every track crossing inside the bundle, which weaves Woodside (T-7174) and breaks Lines 3, "in one steady order".
- **Goals:** none less true if the crossing count under "Stop rules" holds. Lines 3 gets truer.
- **One landing**, no split.

## How much of the fault has a reason
- **At both named places, none of it.** I read the drawn positions in `cells-nyc.json`:

| Place | Zoom 14, west to east | Zoom 15 |
|---|---|---|
| Woodside, 11 lines | 37 54 55 38 46 **48** 43 62 63 64 61 | 37 54 55 **48** 38 46 43 62 63 64 61 |
| Times Square, 7 lines | 0 1 2 29 **27 26** 25 | 0 1 2 29 **26 27** 25 |

- **All of New York** (T-7370, before T-7421 widened bundles): 180 of 1,504 pair-stretches differ between 15 and 14, and 198 of 1,664 between 14 and 13. Ties explain only 8 and 7. The rest come from each zoom voting again.
- **No difference is needed.** A side belongs to two lines, so a third line joining doesn't change it, and the side a line leaves on is the same on the ground at every zoom. The one exception is a line whose two tracks fold into one slot further out.
- **The 85 km is not split yet.** The note says those layouts "order the two differently", but the test's `Look::Changing` also counts pairs that only one of the two zooms bundles. Step 1 splits it.
- **Times Square at 15.6 is a different case.** The bundle has 0 1 2, and the opened look has 2 1 0. Lines 0 and 1 still touch at zoom 18, so they appear to share a track, where the ground doesn't decide the order.

## Simplest model
**Invariant: which of two lines lies left at a place is decided once, at zoom 15. Zooms 14 and 13 copy it.**
- Lines in one bundle at 15 keep that bundle's order. Lines apart at 15 keep the side their tracks lie on, which is how 15 draws them.
- With the same side at both ends, two lines are at least a slot apart at every zoom between, because places are read by map scale.

| Candidate | Woodside | Times Square | Lines leaving a trunk | Verdict |
|---|---|---|---|---|
| **Zoom 15's order, copied outward** | 48 stays 4th | 26 and 27 stay put | leave on the side 15 has | **picked** |
| One order for the opened look too | weaves | nothing passes | every track crossing drawn in the bundle | breaks Lines 3 |
| Decide at 13, copy inward | steady | steady | lines apart at 15 must follow the ground, so 15 needs a repair | no |
| Lean harder on the next zoom in | fewer swaps, not none | same | same | no |
| Change order quickly at one zoom | 48 still jumps over two lines | same | same | hides it, adds keys |

- **Why T-7370 turned down a fixed order per bundle:** it forces crossings where lines join and leave a long trunk. This isn't that: the order still changes along the bundle, at the same ground places at every zoom.
- **Cost:** 14 and 13 now draw every side change that 15 draws.
- **Track rules:** 0 rows added, 0 removed.

## Changes, in this order
1. **Measure first, no drawing change** (`wasm/places_tests.rs`, `places_real_save_settled_lines_dont_overlap`). Run once on New York and keep the output as "before". Print:
   - `Changing` split into "other order" and "only one zoom bundles them";
   - metres where two lines have opposite sides between 15 and 14, and between 14 and 13; lines with two tracks counted apart;
   - metres where the bundle and the opened look disagree, split into: tracks lie the other way; one shared track whose two ends differ; one shared track whose ends agree;
   - side changes along the tracks at 13, 14 and 15, for the whole save;
   - the bundles and their lines at Hoboken. Run the test on Warsaw too, for lines 5 and 6.
2. **`places/order.rs`**
   - New `carry_order`: at each place, group the lines by their zoom 15 bundle, a lone line being its own group. Sort groups by the mean offset of their tracks, and lines inside a group by 15's order, turned if that bundle runs the other way.
   - A line with two tracks goes by the first that has a zoom 15 place, as today.
   - Lines on one track with no zoom 15 bundle keep the order of the place before.
   - `order_bundles` serves zoom 15 only and loses `nearer`.
3. **`places/mod.rs`, `Laid::settle`**: order 15, then 14 and 13 straight from 15.
4. **Zoom 15 reads as far past a bundle's end as 13 did** (`leave_reach_px`: 120 px at zoom 13, which is 480 px at 15). Otherwise a parting 600 m on, which only 13 could see, is lost.
   - `BundleParams` says whether a layout keeps `Run.far`. Only 15 does, so 14 and 13 stop storing it.
5. **`places/slots.rs`, `PairSides::close`**: where two lines must change sides on a shared track, change at the first place where the bundle has them the next way, else at the stretch's end. This replaces the midpoint.

## Readers, from a search (tree t7421)
| Thing | Readers | Owner |
|---|---|---|
| `order_bundles` | mod.rs:18, 218; places_tests.rs:9, 895 | order.rs |
| `Nearer`, `NearerSides` | mod.rs:18, 216; order.rs:51, 231-303, 477-500 | deleted |
| `tied` | order.rs:24, 220, 269, 450-451, 558-576 | deleted |
| `pairs`, `side_changes` | order.rs:26-27, 551; places_tests.rs:748, 1009-1010 | one test helper |
| `LaidZoom.orders` | mod.rs:158, 204-226; table.rs:396, 433, 450, 561; places_tests.rs:144, 733-746, 817, 874, 896, 921, 979, 1009-1028, 1514 | `Laid::settle` |
| `cuts`, `stretches`, `lines_at`, `stretch_at` (unchanged) | slots.rs:30, 176, 374; table.rs:396, 453-454, 561; places_tests.rs:733, 749, 819, 1515-1517 | `BundleOrder` |
| `Run.far`, `far_s_m`, `far_j0` | bundle.rs:613-617, 1718-1738, 1855-1857; order.rs:153-175, 346 | `add_run` |
| `leave_reach_px` | mod.rs:111; bundle.rs:10, 1718; order.rs:11, 147 | mod.rs |
| `BundleParams` | bundle.rs:564, 886, 1076, 1153, 1185, 1650, 1870; mod.rs:16, 193; places_tests.rs:7, 339 | bundle.rs |
| `PairSides::close` | slots.rs:169, 255, 261, 275 | slots.rs |

Nothing in `app/` reads any of these.

## Deletes
- `Nearer`, `NearerSides`, `NEARER_PX`, `NEARER_MAX`, `NEARER_WEIGHT`, and the lean on the next zoom in `settle`.
- `tied` and the evidence sum that made it; `BundleOrder.pairs` and `side_changes`.
- Voting at zooms 14 and 13, and `Run.far` there.
- The midpoint in `PairSides::close`.
- No old path or switch stays. Saves hold none of this, so none convert.

## What the player will see
Nothing yet: the new drawing is off everywhere and the game doesn't call it. Once it is on, lines keep their places from zoom 13 until a bundle opens. While it opens, some lines still pass each other for 0.2 of a zoom. No text, no changelog item.

## Not asked for
- **A bundle that opens by itself:** once you zoom past its opening zoom, it would finish in about 0.2 s, so nobody can stop with a line hidden. Do you want that? I'd wait until you have seen T-7427's pictures.

## Edit time and derived state
- **Edit time ok.** Nothing here runs on an edit yet. The new step sorts each bundle's own lines and adds no search.
- **Derived state: none kept.** 14 and 13 are worked out from 15 in the same call.
- **For T-7399:** an edit reorders only bundles it touches, or whose lines it changes within 120 px at zoom 13 of an end (about 870 m in New York). Zoom 13 reaches that far today. Redoing a zoom 15 bundle means redoing the 14 and 13 bundles over it.

## The two unexplained overlaps: another cause
- Both show at zoom 15 itself, where only one layout is read, so orders that differ between zooms can't cause them.
- **Warsaw, lines 5 and 6:** they overlap by 10.6 px, exactly a lone line's full width, so both are full width and dead on each other. In the code, a bundle moves a line at full width only when it holds that one line's own two tracks and draws it midway between them. Likely line 6 runs in that middle; not proven.
- **Hoboken, 31 and 100:** two bundles, each placed around its own smoothed middle without checking the other. Read from the code, not proven.
- Both belong in T-7375. Step 1 prints what it needs.

## Tests (`wasm/places_tests.rs`, exempt from the rule table; cite docs/ui-map.md "High-speed track and lines sharing track")
- **New, small:** lines in one bundle at 15 and a line on its own track beside them have the same sides at 13, 14 and 15, with the rows shuffled and turned too.
- **New, small:** two lines share a track between ends that lie opposite ways. On the shared part the opened look has the bundle's order.
- **Real New York:** opposite sides between 15, 14 and 13 come to 0 m, two-track lines apart.
- **Unchanged and passing:** the Woodside test (17 lines, opens between 16 and 17, no crossings within 1 km at 14, 15 and 16), the Warsaw lone line, the joints test, `places_order_is_the_same_whichever_line_has_the_lower_number`.
- **Changed, approved here:**
  - `places_order_reads_past_the_bundle_to_where_two_lines_part` loses its "z13 by itself" half, since 13 no longer orders by itself. Its wanted orders stay, and are checked at 15 too.
  - The single side change in `places_order_puts_a_line_on_the_side_it_leaves_to` is counted by the helper; still 1.
  - Any other changed result: stop and ask.
- **Fixtures:** `pack_rows`, `scramble_polylines`, `curve_with_a_line_joining`, `load_on_map_plane`. If a shape doesn't reproduce in 2 runs, stop and report the shape needed.

## The bar that ends the task (New York, one run)
- Opposite sides between 15, 14 and 13: 0 m.
- Overlap inside bundles at 13.4 is no more than the larger of 13's and 14's. The same for 14.4 against 14 and 15.
- Opening: 0 m on shared tracks whose ends differ, and the total no higher than "before". Report what is left, by reason.

## Stop rules
- Woodside's test fails after steps 2 and 3: stop and report the lines and place.
- It fails only after step 4: take step 4 out, stop, and ask about the 600 m parting.
- Side changes along the tracks at 13 or 14 are higher than "before": stop and report the count and the ten worst places.
- A bar is missed: report it. No repair pass and no moved constant.

## Commands
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py check`, then `... test places`, then `... test` once
- `... agent_cargo.py test places_real_save_settled_lines_dont_overlap --ignored --nocapture`, before and after; the same with `--save <Warsaw copy>`
- The same form for `places_nyc_woodside_is_one_bundle_until_it_opens`, `places_nyc_table_closes_every_joint_and_eases_the_swap` and, on Warsaw, `places_warsaw_lone_line_stays_out_of_bundles`
- Warsaw copy: `trainworld/tools/worker_copy.py` from `artifacts/trainworld/scratch/t7421/her-warsaw-day382-2026-12-20.save` to the same file name in `scratch/t7428/`
- Pictures: `... agent_cargo.py wasm`, then copies of t7421's `cells.mjs` and `draw.py` in `artifacts/trainworld/scratch/t7428/`. Woodside at 13.4, 14, 14.5 and 15; Times Square at 14.5 and at 15.4 to 16 by 0.1.
- **Done:** `node trainworld/checks/gates.mjs --change feature`
- **Budget:** "Trip figures, sim" without `--full`. No game run, so no master result is needed. I did not run `worker_allowlist.py`; check these before launch.
- **Timing, a Helium worker:** t7421's `time.mjs`, New York and Asia, 3 rounds, through `bench_hold.ps1` as in T-7421's plan. Stop if the median against today's drawing in the same run is over 1.00. T-7398 had 48.9% and 76.9%; this task removes voting at two zooms.

## Production files
- `trainworld/sim/src/track/places/order.rs#BundleOrder#Nearer#NearerSides#Shared#Bundle#order_bundles#order_one#carry_order` (`carry_order` new)
- `trainworld/sim/src/track/places/mod.rs#Laid#leave_reach_px#NEARER_PX#NEARER_MAX#NEARER_WEIGHT#LEAVE_PAST_PX`
- `trainworld/sim/src/track/places/bundle.rs#BundleParams#Run#add_run`
- `trainworld/sim/src/track/places/slots.rs#PairSides`
- `trainworld/sim/src/track/wasm/places_tests.rs#*`
- `trainworld/docs/code-map.md`
- `trainworld/notes/T-7428.md` (new)

## Estimate
- **80 to 90 min, Opus** (guess): about 130 lines out, 90 in, and 120 of tests. The timing is extra.
- T-7370 took 2 h 42 from launch to landing for +1,134 lines, reviews included. If this runs long, stop after step 4 and hand over step 5 as its own small task.

VERDICT: simplest
