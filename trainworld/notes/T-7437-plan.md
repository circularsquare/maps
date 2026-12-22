

**At landing (orchestrator, 12-22 14:08):** review passed, nothing changed in production code after it. New York at zoom 16.5 goes from 194 short crosses to 102, and up to 5.5 m over from 125 to 42; those left are circles of three (T-7467). The 6.7 m on the wrong side, past 5.5 m, comes from the same circles and is accepted.
# T-7437 plan: zoomed in, lines ignore a short, shallow cross

Paths are under `trainworld/sim/src/track/` unless whole. Start after T-7374 and T-7375 land, and re-read the names then.

## Anita's answer and the orchestrator's calls, 12-22
- **Answered yes** (a-2026-12-22-8, asked with goal Lines 3 quoted): "yes line can stay on its own side." So 5.5 m and 300 m at every zoom. It is lasting, recorded in DECISIONS.md; the goal's own words stay as they are.
- **Landing order:** after T-7374 and T-7375, before T-7427.
- **Pictures (the check's gap):** copy the scripts into the builder's own scratch folder, add zoom 18.5, Forest Hills and Mott Haven to that copy's `places.json`, and give the before and after runs their own output folders, so neither overwrites the other.

## Know first
- **One question goes to Anita before the build, because it touches a goal.** Lines 3: "A line leaves its track only to run beside lines it would otherwise overlap. They run as one bundle, in one steady order, until it can't cover all their tracks."
  - A steady order means a line is drawn on the wrong side of its neighbour for a short stretch. From about zoom 16.8 in, two tracks 5.5 m apart have room for both lines, so there the first sentence gets slightly less true.
  - **The version that keeps the goal:** a separate order for each stored zoom, so the cross appears once there is room. I'd advise against it. Between zooms 17.2 and 18.5 the lines would slide through each other, hiding one another on the way.
  - `Ask Anita:` when a line's track moves over its neighbour's by up to 5.5 m and back within 300 m, may the line stay on its old side at every zoom, even close up where both would fit? I'd say yes.
- **It is a partial fix.** At zoom 16.5 I expect about 100 of New York's 194 to go, both of the worst places (Vernon Blvd and Forest Hills) included. This is read from the list's "over" column, not measured.
- **The task's Goal isn't fully met.** Its count calls anything up to 11 m "barely". Crosses of 5.5 to 11 m stay (about 70), and so do the ones the drawing makes itself.
- **Nothing changes at zoom 15 and further out.**

## Simplest model
**Invariant: zoomed in, two lines in a bundle change sides and change back within 300 m only if their tracks go more than 5.5 m past each other in between.**

- **How:** each pair picks its sides along the bundle for the least cost, using `cheapest_sides`, which the zoom 15 order already uses.

| At each place | Cost |
|---|---|
| Tracks within `SAME_TRACK_M` (2.5 m) | a tiny price per metre for differing from the bundle's order |
| Drawn on the wrong side, tracks up to 5.5 m apart | the metres it lasts |
| Drawn on the wrong side, tracks further apart | never allowed |
| Each change of side | 150 m |

- **Why a short cross can't happen:** undoing one saves two changes, 300 m. A shorter, shallow one never pays for itself.
- **Real crosses stay:** any that goes deeper than 5.5 m, or lasts over 300 m.
- **Why 5.5 m:** it is one line width at zoom 16.5 in New York (5.4 m), and more than the 4 m between two tracks.
- **Why nothing simpler works:**
  - Raising `SAME_TRACK_M` in this step from 2.5 to 5.5 is one number. But a line that crosses to the next track 4 m away and stays for kilometres would never be drawn crossing.
  - Always keeping the zoom 15 order pulls lines far off their tracks wherever the tracks lie the other way for long.
- **Track rules:** 0 rows added, 0 removed. R39 describes the old drawing, and T-7302 rewords it.

**On the wrong side, at most:** 5.5 m, for stretches under 300 m.

| Zoom | 5.5 m on screen |
|---|---|
| 16.5 | about 9 px |
| 17.2 | about 14 px |
| 18.5 | about 34 px |

This comes on top of the usual fanning out of lines that share a track. At Vernon Blvd it is 2.9 m, about 18 px at 18.5.

**One limit:** three lines whose sides go in a circle are still settled by a sort, as today. That could leave a short cross, so the real-save test lists any.

## Why this can't tangle Woodside again
- The stopped build changed the zoom 15 order. It cut each pair at every crossing and let each piece choose for itself, so pairs that weave changed sides more often.
- This plan doesn't touch how that order is made.
- Within a bundle, no pair can change sides more often than now. Today's answer is one of the choices being priced, and it already pays 150 m per change.
- Woodside's existing test must pass unchanged, at zooms 14, 15 and 16.

## Changes, in this order
1. **Count first** (`places_real_save_settled_lines_dont_overlap`), with no drawing change. For the opened look, print:
   - pairs that change sides and change back within 300 m, split at 5.5 m and at 11 m
   - all changes of side
   - the furthest any pair is drawn on the wrong side
2. **`places/mod.rs`:** two new constants, the 5.5 m and the 300 m.
3. **`places/slots.rs`, `PairSides`:** holds the two costs for each place of an unbroken stretch together. A stretch still ends where either track leaves.
4. **`places/slots.rs`, `own_look`:**
   - Fill the costs in the existing loop over places and pairs.
   - Call `cheapest_sides` once per stretch and store the sides in the form read today.
   - Read each line's place in the bundle's order once per order stretch, not once per pair.
   - The sort, `turn_m` and the pushing apart stay as they are.
5. **`wasm/places_tests.rs`:** the tests below.

## Readers, from a search of master
| Thing | Read at | Owner |
|---|---|---|
| `PairSides` | slots.rs:156, 167, 234, 249 | `own_look` |
| `own_looks`, `own_look` | mod.rs:19, 218; slots.rs:200, 201, 204 | slots.rs |
| `cheapest_sides` | order.rs:92, 366; places_tests.rs:823 and its import | order.rs, unchanged |
| `side_in` | order.rs:53; slots.rs:12, 176, 183 | goes |
| `SAME_TRACK_M` | mod.rs:62; order.rs:13, 419, 626; slots.rs:15, 238; places_tests.rs:13, 1142, 1175 | mod.rs, unchanged |
| `turn_m` | slots.rs:58, 116, 220, 310 | `own_look` |
| `groups_at` | slots.rs:89, 109, 385; table.rs:487, 493; places_tests.rs:912, 987, 1071, 1173, 1178 | `OwnLook`, same shape |

- `opening_zooms` compares this order with the bundle's (slots.rs:385), so some pieces may open at another zoom. The report says how many.
- I expect nothing in `app/` to read these. The builder confirms with one search.

## Deletes
- `PairSides::close`, its `open` stretch and running `side`: the rule that settled a shared track from what comes after it.
- `side_in` in `order.rs`, once nothing reads it.
- No switch, old path or fallback stays. Saves hold none of this, so none convert.

## What the player will see
Nothing yet, since the new drawing is off for players. With `?places=1`, zoomed in past about 15.5, a line whose track shifts a few metres and comes back runs straight along its neighbours. It no longer cuts across them and returns. At Vernon Blvd line 61 stays on the outside of the other eight. Crosses that last, or go further over, look as they do now. No new text and no changelog item.

## Not asked for
- **Should the limit be 11 m?** That would clear about 170 of the 194, including line 46 at Woodside and line 66 at Mott Haven. Close up, lines could then be 69 px on the wrong side, so a train would run well away from its visible track. I'd ship 5.5 m and look at the pictures first.

## What it leaves
- **Joins at zooms 13.4 to 15 (15 in New York):** leave them.
  - They come from the zoom 15 order and from where one bundle meets the next, so this rule can't reach them.
  - In all 15 the lines go less than one line width past each other.
  - In the pictures several sit at a corner between two bundles. The cause isn't proven, so a task for it should start by finding that.
- **One shared track, order swaps for nothing (3):** `order.rs` changes sides at a reason's own place when the tracks never cross. Small, and separate.
- **Woodside's tiny ones at 16.5 (about 10):** the tracks jog sideways within 25 m, and the table has a place only every 10 m.
- **Terminal loops (9):** left alone, as briefed.

## What the two open tasks change here
- **T-7374** spaces neighbours in `places_px` by half of each width. It keeps `own_look`'s pair code, and Traffic uses the same order, so it gains this too.
- **T-7375** can add tracks to a bundle, which means more pairs and the same rule. Its `strays` fix has already landed.
- **T-7427** comes after, so its pictures show the final look.

## Edit time and derived state
- **Edit time ok.** The layout runs in the background worker. Pairs are visited at the same places as now, plus one pass over each pair's own places. No new search, whole-world scan or skipped cache.
- **Derived state: none.** Sides are worked out whole in each layout, and nothing is saved.

## Tests (`wasm/places_tests.rs`, citing docs/ui-map.md "High-speed track and lines sharing track")
**New test.** Copy the fixture in `places_own_look_keeps_the_bundles_order_on_a_shared_track`. Several lines share one track, and one line beside them goes over and comes back. It must show:

| How far over | For how long | Zoomed in |
|---|---|---|
| 4 m | 200 m | the order never changes |
| 4 m | 600 m | changes twice, where the tracks cross |
| 8 m | 200 m | changes twice, where the tracks cross |

- The result is the same with rows shuffled and turned.
- The first case should fail on master. If the shape doesn't show the cross there in 2 runs, stop and report the shape needed.

**Must pass unchanged:** every `places_` test, including the ignored `places_nyc_woodside_is_one_bundle_until_it_opens` and `places_nyc_table_closes_every_joint_and_eases_the_swap`. No expected result is approved to change.

**Stop and report if, against step 1's figures from the same tree:**
- short crosses up to 5.5 m aren't lower
- short crosses over 5.5 m, or all changes of side, go up
- any pair outside a three-line circle breaks the invariant
- new settled overlaps appear

## Commands and budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py check`, then `... test places`, then `... test` once
- `... agent_cargo.py test places_real_save_settled_lines_dont_overlap --ignored --nocapture`, after step 1 and at the end. The same form once for each of the two ignored tests above.
- `... agent_cargo.py wasm` before step 2 and at the end
- **Goal count and pictures:** copy `grab.mjs`, `count.mjs`, `list.mjs` and `places.json` from `artifacts/trainworld/scratch/t7437b/` with `worker_copy.py`. Run them on New York with the new drawing, before and after. Pictures at 16.5 and 18.5: Vernon Blvd, Forest Hills, Mott Haven and Woodside.
- **Done:** `node trainworld/checks/gates.mjs --change fix`
- **Budget:** "Trip figures, sim", without `--full`. The two game loads for the count are beyond that row, so the brief must grant them.
- **Master's results, 12-22:** 194 short crosses at 16.5. I have no fresh run of the ignored tests, so the step 1 run is the baseline.
- I read `worker_allowlist.py` and these forms look allowed, but I didn't run it.

## Production files
- `trainworld/sim/src/track/places/slots.rs#PairSides#own_look`
- `trainworld/sim/src/track/places/mod.rs#OWN_OVER_M#OWN_BACK_M` (both new)
- `trainworld/sim/src/track/places/order.rs#side_in`
- `trainworld/sim/src/track/wasm/places_tests.rs#places_real_save_settled_lines_dont_overlap#places_own_look_ignores_a_short_shallow_cross` (second one new)
- `trainworld/notes/T-7437.md`

## Estimate
**About 70 min, Opus, one landing.** Roughly 120 lines added and 50 removed (guess). Similar finished tasks: T-7373 took 59 min (+173/-44) and T-7372 took 75 min (+227/-69).

When it lands, the task stays open or closes on Anita's view of the 5.5 to 11 m crosses. The joins would be a new task, if they are worth one.

VERDICT: simplest
