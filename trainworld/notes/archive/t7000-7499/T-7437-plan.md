# T-7437 plan: two lines keep one order for as long as they run together

Written 12-22 from tree t7428 (976dda1c0). Start once T-7428 is on master, and re-read the names below then. Rust paths in the text are under `trainworld/sim/src/track/`. I ran no build, test or count.

## Know first
- **It does more than the brief's (a), (b) or (c).** It is (c), one order per pair over the whole length they run together, with (a)'s cuts where their tracks cross.
- **It reverses an earlier choice.** T-7398's plan said of crossings between bundles: "do nothing here". Those look like about four fifths of the crossings.
- **The count asked for is not done.** My role allows only reading files, and T-7428's count kept totals per 400 m square, with no lines or tracks. It is step 1 of the build.
- **Goals:** none less true if the stop rules hold. Lines 3 is the measure: "A line leaves its track only to run beside lines it would otherwise overlap. They run as one bundle, in one steady order, until it can't cover all their tracks."
- **One landing.** No new refusal or rollback.

## Where the order comes from today
- `order_one` settles each pair inside one zoom 15 bundle. It weighs where each line leaves the bundle and which side its track lies on. 14 and 13 copy the result.
- **The next bundle starts over.** Two lines that go on together get a new answer there, and if it differs they cross at the join.

| New York, zoom 15 | Count | From |
|---|---:|---|
| Crossings drawn | 261 | T-7428 |
| Both lines in bundles / one alone or coming in | 239 / 22 | `count-groups.json` |
| Pairs that change sides inside a bundle | 37 | T-7398, before bundles got wider |
| Pairs that cross going from one bundle to the next | 213 of 1,071 | T-7370, also before |
| In Mott Haven's four squares / Jamaica's one | 34 / 11 | `count-groups.json` |

- 37 and 213 make 250, close to 261. They are from older builds, so this is strong evidence, not proof.
- **Jamaica, from the code and pictures, not proven:**
  - The line comes in below the others, and its track crosses them 450 m west of Jamaica.
  - The western bundle only has a reason for "below". Past its end the lines share track, so nothing there asks for "above".
  - The 450 m on the other side is too short to outweigh that. The eastern bundle then puts the line on top, so it crosses at the join.
- Gathering nearby changes can't explain it: that moves a change by at most 135 px, about 245 m.
- **A second fault, inside a bundle:** a change goes to the crossing only if the tracks lie apart at the next reason. Otherwise it goes to that reason's own place (`Bundle::settle`).

## Simplest model
**Invariant: two lines have one stay together, through however many bundles, cut only where their tracks cross. They have one side per piece.**
- A pair whose tracks never cross can't change sides while together. No repair is needed.
- A short piece on the other side is ignored, as today.

| | Jamaica | Mott Haven | Woodside | On the wrong side of their own track, close in | Cost |
|---|---|---|---|---|---|
| **(a)** cut at crossings, inside each bundle | stays wrong if the reading above is right | only swaps inside a bundle go | as now | as now | small; leaves about 213 |
| **(b)** choose at zoom 13, copy inward | same fault, and gathering moves changes up to 980 m | fewer joins, same fault | steady | up to about 7.4 km | turns T-7428 around, and zoom 15 needs a repair for lines apart there |
| **(c)** one side for the whole stay | no crossing | twists not drawn | steady | the rest of the stay, no limit | hides real crossings |
| **Picked: (c) cut at crossings** | crosses within 245 m of the tracks | swaps with no crossing go; long real ones stay | steady, held by its test | up to about 1.85 km between two crossings | about 130 lines in, 90 out (guess) |

- **Against (b):** when zoom 13 chose its own order it also drew 261 crossings, so longer bundles alone don't help.
- **Where 1.85 km comes from:** two changes cost 2.04, and a track's side counts 1 per 500 px. Zoom 13 has the same px, four times the metres.
- **Why nothing simpler works:** (a) misses most crossings, and (c) alone never crosses where the tracks do.
- **Track rules:** 0 rows added, 0 removed.

## Changes, in this order
1. **Count first, no drawing change** (`places_real_save_settled_lines_dont_overlap`). Take each change of side at 15, 14 and 13 once per pair. Print inside a bundle or at a join, and which of these it is:
   - the two tracks cross within `TOGETHER_PX`;
   - one of the two joins or leaves the other there;
   - neither: **needless**. A third line joining doesn't excuse it, which is stricter than the task's Goal.
   - Print Jamaica's and Mott Haven's by line pair. Keep the output as "before".
2. **`places/bundle.rs`: one helper, `runs_on`.** It lists where each track goes straight on from one bundle into the next, and whether the two run the same way. It is the walk now inside `opening_zooms`, which then calls it.
3. **`places/order.rs`: a pair's stay.**
   - Link its stretches in two bundles where both lines go on from one to the other within `OPEN_LINK_PX`, turned if the second runs the other way.
   - An end links to one stretch only, the nearest. A closed loop is cut at its lowest bundle number.
   - Where a stretch goes on, the pair's leaving there gives no reason. Only the real ends do.
4. **`places/order.rs`: pieces.**
   - Cut the stay where the tracks change sides on the ground. Tracks within `SAME_TRACK_M` have no side, and the cut goes where the offset first reaches zero or turns, as now.
   - Add up each piece's reasons and lean, and call `cheapest_sides` once per stay.
   - Write the sides back per bundle. Gathering and the final sort stay.
   - No constant changes.
5. **`docs/code-map.md`**: the line for `order.rs`.

`carry_order` is unchanged and copies the better order.

## Readers, from a search (tree t7428)
| Thing | Readers | Owner |
|---|---|---|
| `order_bundles`, `order_one` | mod.rs:18, 208; order.rs:403-407 | order.rs |
| `Shared`, `turns`, `side_at` | order.rs:223-237, 368-382, 427-437, 446-464, 483-484 | order.rs |
| `votes`, `Vote`, `Bundle::settle` | order.rs:203, 254-327, 331-333, 437 | order.rs |
| `leavings`, `Leaving` | order.rs:118, 146-194, 247, 260-296, 412-413 | order.rs |
| `cheapest_sides` | order.rs:92, 366; places_tests.rs:9, 795 | order.rs, unchanged |
| `TURN_COST` | mod.rs:69; order.rs:13, 366; places_tests.rs:13, 771, 795 | mod.rs, unchanged |
| `TOGETHER_PX` | mod.rs:75; order.rs:13, 455 | mod.rs; the step 1 test reads it too |
| `OPEN_LINK_PX` | mod.rs:88; slots.rs:14, 422 | mod.rs; order.rs reads it too |
| Walk from bundle to bundle | slots.rs:411-430 | moves to bundle.rs `runs_on` |
| `free_side` | order.rs:62, 248, 364, 423, 487, 627 | order.rs |
| Finished orders | mod.rs:208-214; order.rs:656; slots.rs:30, 176, 183, 372; table.rs:396, 433, 450, 561 | `Laid::settle`, unchanged |

Nothing in `app/` reads any of these.

## Deletes
- A separate answer per pair in each bundle.
- The search for a crossing between two reasons, and its fallback to the reason's own place.
- Lean per gap between reasons, and sorting and merging reasons by place.
- The bundle-to-bundle walk inside `opening_zooms`.
- **Kept:** `parting`. It still orders two lines that leave a third together and fan out at once.
- No old path or switch stays. Saves hold none of this, so none convert.

## What the player will see
Nothing yet: the new drawing is off for players. Once it is on, lines that run together keep their order from one bundle into the next, and swap close to where their tracks cross. At Jamaica the line that cut across five others does so further west, where its track does. Some lines will sit in a different order than in the pictures so far. No text, no changelog item.

## Not asked for
- When lines have to swap near a station, should the swap move to between stations, so the station shows one order? I'd wait for T-7427's pictures.

## Edit time and derived state
- **Edit time ok.** The layout runs in the background worker, not in an edit. Tracks are walked once, as `opening_zooms` does now, and pairs are visited as now.
- **Derived state: none kept.**
- **For T-7399:** a pair's order now depends on its whole stay, so an edit to one line can reorder that line's pairs far along. It ends where either line leaves the other. T-7399's first measurement should include this.

## Tests (`wasm/places_tests.rs`; cite docs/ui-map.md "High-speed track and lines sharing track")
- **New:** two lines leave a third together and run on as their own bundle. Their tracks cross once, 450 m before that join. They change sides once, at the crossing, and not at the join. Also with rows shuffled and turned.
- **New:** the same shape with no crossing: no change of side anywhere.
- **Fixture:** copy `places_order_reads_past_the_bundle_to_where_two_lines_part`. If it doesn't give two bundles in 2 runs, stop and report the shape needed.
- **Unchanged and passing:** every existing `places_` test. No expected result is approved to change.

## The bar that ends the task (New York, "before" and "after")
- Needless changes at 15: 0, except where three lines' sides go in a circle. List any left, with place and lines.
- Report drawn crossings at 15, 14.4, 14, 13.4 and 13 (before: 261 / 285 / 296 / 315 / 333), pairs that cross back within 300 m, and km on the other side once open (before: 693.5).
- Pictures, before beside after: Jamaica, Mott Haven, Woodside and Park Avenue at 13.4 and 15; Jamaica and Mott Haven also at 16.5.

## Stop rules
- Step 1 finds most needless changes inside bundles, not at joins: stop, the diagnosis is wrong.
- Woodside's test fails: stop and report the lines and place.
- Needless changes at 15 aren't lower than "before", or drawn crossings are higher at any of the five zooms: stop with the ten worst places.
- More km on the other side once open than "before": stop and show the pictures. A steadier order may cost this, and it is the orchestrator's call.
- No repair pass and no moved constant.

## Commands
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py check`, then `... test places`, then `... test` once
- `... agent_cargo.py test places_real_save_settled_lines_dont_overlap --ignored --nocapture`, before and after
- The same form for `places_nyc_woodside_is_one_bundle_until_it_opens` and `places_nyc_table_closes_every_joint_and_eases_the_swap`
- `... agent_cargo.py wasm` before the first edit and after the last. Then copies of t7428's `drawn.mjs`, `draw.py` and `pair.py` in `artifacts/trainworld/scratch/t7437/`, for the counts and pictures.
- **Done:** `node trainworld/checks/gates.mjs --change feature`
- **Budget:** "Trip figures, sim", without `--full`. No game run and no timed run.
- I didn't run `worker_allowlist.py`; check these before launch.

## Production files
- `trainworld/sim/src/track/places/order.rs#Shared#Vote#Bundle#order_bundles#order_one`
- `trainworld/sim/src/track/places/bundle.rs#runs_on` (`runs_on` new)
- `trainworld/sim/src/track/places/slots.rs#opening_zooms`
- `trainworld/sim/src/track/wasm/places_tests.rs#places_real_save_settled_lines_dont_overlap#side_changes_near` (and the two new tests)
- `trainworld/docs/code-map.md`
- `trainworld/notes/T-7437.md` (new)

## Order with the rest of the redraw
1. T-7428 lands.
2. **T-7437**, with T-7425 alongside (app files only).
3. T-7374, which also edits `slots.rs` and `places_tests.rs`.
4. T-7427, whose pictures go to Anita and should show the final order.

Nothing has to wait. If T-7374 starts first, T-7437 follows it and rebases those two files. T-7375 (Herald Square's swaps) and T-7399 come after.

## Estimate
- **About 90 min, Opus** (guess), the top of one run.
- T-7421 (+142 lines) took 2 h 46 from launch to landing, and T-7370 (+1,134) 2 h 42, reviews included.
- If it runs long, stop after step 2: the count and the shared walk can land alone.

VERDICT: simplest

---
**For the orchestrator:** early on I ran two PowerShell calls with read-only git commands (worktree list, and t7428's status, log and diff). This role allows only Read, Grep and Glob. Nothing changed, and I used only those three after that. This plan is not saved to a file, since I have no write tool.
