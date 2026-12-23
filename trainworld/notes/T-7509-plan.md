# Plan for T-7509: lines keep their order from zoom 13 to 15

**Mid-build calls (orchestrator, 12-23), over anything below:**
- The rule built is: a line goes by the fullest zoom 15 bundle it is in, and stays with one it just left only where a track of its own runs on there in no zoom 15 bundle. "Fullest" alone gave Warsaw 48 side changes at zoom 13 (42 before), because yellow left its bundle for 170 m at Reduta and came back.
- "Clear" counts only pairs that share a bundle at both zooms; a far track that slides over as it joins is counted beside it. Neither is 0 in Warsaw, so the save test prints them and doesn't assert 0.
- Accepted: New York 1,166 side changes at zoom 13 (1,164 before), and yellow over green and back within 330 m near Reduta (T-7527).

**Settled (orchestrator, 12-23), after notes/T-7509-check.md.** Starts once T-7513 is on master.
- Warsaw save: `artifacts/trainworld/scratch/t7513/warsaw.save`. `shoot.mjs` is beside it and loads `warsaw.save` from its own folder: copy it to your scratch folder and point it at that path.
- Pictures at 13.5 and 16 are after-only; the others have a before in `artifacts/trainworld/scratch/t7513/shots/`. One Warsaw game run, after `agent_cargo.py wasm`.
- The T-7523 comment in the save test comes with T-7513. New York's 2 places by Woodside at 15 and 15.4 belong to T-7523 too: don't count them as new.
- If step 1 shows yellow and red are read from the same bundle at Reduta, stop and report what they are read from.
- If step 1 shows the 39 places at 15.8 are all lines splitting around a neighbor, T-7523 closes with this and the test stops printing them as faults.
- "Drawn once near 14.5" goes to Anita in the morning; not in this build.

I read the code, notes, pictures and the T-7513 agent's logs. I ran nothing.

## What I found
**1. The counts in the brief measure something else.** Warsaw's 49 and 42 and New York's 1,050 and 1,164 are the test's "SIDE CHANGES along the tracks" lines. They count two lines changing sides along the map at one zoom, once from each line's track. Zoom 15 has them too (23 and 519). T-7428 found that many are never drawn as a crossing.

The same test prints the count we want, "OTHER SIDE": stretches where two lines are ordered differently at neighboring zooms.

| New York | Stretches | Length | Clear of a side change along the line |
|---|---:|---:|---:|
| 14 against 15 | 136 | 2.34 km | 0.53 km |
| 13 against 14 | 241 | 4.30 km | 1.68 km |

None of New York's stretches involve a line with two tracks. I found no Warsaw figures in the logs.

**2. Reduta is a wrong pick in `carry_one` (`order.rs:645`).**
- Red and yellow each have two tracks there: one in the southern curve with green and purple, one further north.
- Zoom 13 joins all of them into one bundle and copies zoom 15's order. A line with two tracks takes its side from "the first that is in a bundle", which means the lowest track number.
- If yellow is read from the north and red from the curve, the result is yellow, red, green, purple. That is exactly the zoom 13 picture. It's inferred, so step 1 prints it.

**3. T-7523 is probably not a wrong order.** T-7514 guessed that the bundle's order is the reverse of the tracks', and marked it "not checked". Of the 10 worst places:

| Places | Lines | What is there |
|---|---|---|
| 3 | 5 and 6, near 20.987, 52.18 | Line 6 has a track on each side of line 5; an existing test says so |
| 4 | 3 and 4, 20.928 to 20.936 | The zoom 14.5 picture shows green on both sides of red |
| 1 | 3 and 5, at the station | The zoom 16.6 picture shows red, yellow, then red, yellow again |
| 2 | 3 and 4, near 21.068, 52.256 | Not known |

A line drawn once must split around its neighbor when the bundle opens. No order avoids that.

## The rule
**Lines in a bundle keep one order at every zoom until it opens, and change sides only along the line. When it opens, each line goes to its own tracks, so a line with a track on each side of another splits around it.**

- **Should be seen:** a crossing along the line, and a line splitting or joining as she zooms.
- **Should not be seen:** two lines trading places while both stay in the bundle.

**Why this is enough:** between two stored zooms, each place moves in a straight line. If two lines have the same order and at least a slot between them at both, they can't cross in between.

## The change
In `carry_one`, a line with tracks in several zoom 15 bundles takes its side from **the one holding the most of the lines here**. On a tie, it's the bundle found first, which follows the longer, steadier track.

- **Deleted:** the "first one wins" check and its comment.
- **Added:** a count of lines per zoom 15 bundle at each place, before the groups are made. About 15 lines.
- **Unchanged:** the zoom 15 order, bundles, table, shader and app.

## Reduta, north to south

| Zoom | Before | After |
|---|---|---|
| 12 | yellow, red, green, purple | **red, green, yellow, purple** |
| 13 | yellow, red, green, purple | **red, green, yellow, purple** |
| 14 | red, green, yellow, purple; red and yellow also on their northern tracks | same |
| 15 | same as 14 | same |
| 16 | about half open, lines on the way to their tracks | same |

**Still visible:** between 13 and 14, yellow's northern copy slides over green as it joins the bundle. Yellow has tracks on both sides of green, so one copy has to.

## The ideas in the brief

| Idea | Answer |
|---|---|
| Hold the zoom 13 bundle until later | No. At zoom 15 lines would be drawn tens of pixels off their tracks, against her goal ("until it can't cover all their tracks"). |
| Order lines by where they really run | No. T-7437 tried it: New York went from 259 side changes to 576, and Woodside became a weave. |
| Take in the far track | Not without her answer. At Reduta the northern track would have to move about 60 px at zoom 14. |
| Drop the zoom 14 layout | No. Far copies would slide over their neighbors from 13 all the way to 15. |

## Can one change do both?
No. T-7509 is a wrong copy at zooms 13 and 14. T-7523 happens after 15, when bundles open. I'd close T-7523 if step 1 shows its 39 places are all lines with a track on each side of another. Otherwise it keeps only the rest.

## What may get worse
- **Lines could change sides more often along the map**, where the fullest bundle changes from place to place.
- **New York should barely move**, since none of its stretches involve a two-track line. Its zoom 15 can't change.
- **Stop and report** if the along-the-track counts rise above 1,050 (zoom 14) or 1,164 (zoom 13) in New York, or 49 or 42 in Warsaw.

## Steps
1. **Before changing anything**, run `places_real_save_settled_lines_dont_overlap` on Warsaw with two temporary prints:
   - at Reduta, which zoom 15 bundle each line is read from at zoom 13. **Stop if yellow and red are not read from different ones.**
   - for each of the 39 places at 15.8, whether either line has tracks on both sides of the other.
2. **New test, which must fail first:** `places_order_line_with_two_tracks_goes_by_the_fuller_bundle`.
   - Four lines run 4 m apart, in the order 1, 3, 2, 4. Lines 1 and 2 also share a track about 110 m north, which is separate at zoom 14 and joined at 13.
   - Line 2's northern track starts furthest west of its two, and line 1's southern one does. That gives them different first tracks.
   - `swapped` must find nothing clear of a side change.
3. Make the change and remove the prints.
4. In the save test, assert that two-track lines have 0 m "clear" on the other side. Reword its T-7523 comment to what step 1 found.
5. Add the rule to `docs/ui-map.md`, in the part on lines sharing track.

## Proof
- **The one count:** "OTHER SIDE", km clear of a side change, 14 against 15 plus 13 against 14.
  - Warsaw: from step 1's figure to 0 for two-track lines.
  - New York: no higher than 2.21 km.
- **Also unchanged:** settled overlaps up to 15.4, and the Woodside test.
- **Pictures:** Reduta at 12, 13, 13.5, 14, 15 and 16, before and after, from a copy of `scratch/t7513/shoot.mjs` in the worker's own folder. Before exists except at 13.5 and 16.
- **Runs:** the save test twice on Warsaw and once on New York, Woodside once, the Rust suite once and one Warsaw game run.

**Landings and time:** one landing, after T-7513, about 60 minutes on Opus. T-7437's last build took 43; T-7478 and T-7513 took 162 and 180 but changed far more.

## For Anita
Ask Anita: in Warsaw around zoom 14.5, blue has two tracks about a line's width apart with yellow between them, so blue is drawn on both sides of yellow. It becomes one line by zoom 13. Is that fine, or should it be one line until closer in? I'd leave it, since both tracks are really there. Picture: `C:\Users\anita\projects\maps\artifacts\trainworld\scratch\t7478\shots\warsaw-line-6-over-5-z14.5.png`

This is the first half of T-7509's goal ("each line is drawn once there"). It stays open until she answers, and the build doesn't wait for it. If she wants one line, that is a second, separate rule in `cluster`.

## Production files
- `trainworld/sim/src/track/places/order.rs#carry_one`
- `trainworld/sim/src/track/wasm/places_tests.rs#places_real_save_settled_lines_dont_overlap`, `#places_order_line_with_two_tracks_goes_by_the_fuller_bundle` (new)
- `trainworld/docs/ui-map.md` (lines sharing track)
- `trainworld/notes/T-7509.md` (new)

VERDICT: PASS - simplest: replace one wrong pick in `carry_one`, with no new layout, stored number or app change. On the edge: Reduta's cause is inferred from the code and pictures, so step 1 must confirm it first.
