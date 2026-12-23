# Plan for T-7513, T-7514 and T-7453: sides, station boxes and gaps in the new line drawing

**Added while building T-7514 (orchestrator, 12-23):** `lift_px` in table.rs keeps a single track's whole shift when it sits in a slot, scaled by share: the review named this cause and Warsaw showed it at 2 places. The overlap test on Warsaw fails the same way at 3.0 m, so it doesn't hold this landing; the place by Warsaw Central, the 41 places left at zoom 15.8 and the test's new measure go to T-7513 (notes/T-7514.md "Left for T-7513").

## Context
With `?places=1` in Line view, Anita sees three faults:
- Lines cross to the other side of their bundle as she zooms out.
- Lines go very thin inside station boxes.
- Lines break off or jump.

These are three separate causes, each with a small fix: one stored move, one cap removed, one number corrected. Written from reading only; nothing was run.

**Decided (orchestrator, 12-22), over anything below:** full-width lines may cover the riders' fill in a station box from zoom 14 to 15.5 (Anita: "we generally dont need to worry about showing everything ... they can zoom in or out"). Landings 1 and 2 go in together (T-7514, T-7453), landing 3 after (T-7513). The check's missing files and tests (T-7513-check.md item 6) are part of landing 3.

## Causes

### 1. The side (proven from code, not traced on her exact red and yellow lines)
- **Order:** it is decided once, at zoom 15, by the side each line leaves to, with ground order as a lean (`places/order.rs`). Layouts 14 and 13 copy it for lines that share a zoom 15 bundle. Direction doesn't flip.
- **Offset:** it already counts from the bundle's middle. The table stores "middle + slot − own track" in line widths (`places/table.rs:396-407`).
- **Fault:** the "middle − own track" part should shrink as you zoom out. `placeAt` stops at zoom 13 (`linePlace.ts:65-73`, shader copy at 117-127), so further out a line keeps zoom 13's pull and lands past the middle.

| Zoom | Pull needed, against zoom 13 | Pull drawn |
|---|---|---|
| 13 | 100% | 100% |
| 12 | 62% | 100% |
| 11 | 42% | 100% |
| 10 | 32% | 100% |

At Warsaw, a track 100 m off the middle needs 1.7 line widths at zoom 12 and gets 2.7. That is one whole line too far, which matches her "overshoot by ~100%".

**What this doesn't explain:** between 13 and 15 the three layouts can have different bundles, and blending them can carry a line over a neighbour. That is T-7509.

### 2. Width in a station box (proven from code)
Lines are drawn a second time through the box's white, capped at 30% of it (`rendererDraw.ts:93`, `:453`, `:990`; `TRACK_IN_BOX`, `rendererParts.ts:163`). The line keeps its screen size while the box grows with the ground. Calculated at normal line size:

| Zoom | Cap in the box | Line in a bundle | Line alone |
|---|---|---|---|
| 14 | 2.6 px | 5.9 px | 9.2 px |
| 15 | 2.6 px | 6.9 px | 10.6 px |
| 16 | 6.3 px | about 6.9 px | up to 10.6 px |
| 17 | 13.9 px | cap no longer bites | cap no longer bites |

Below 14 there are no boxes. That gives her "1 to 10 to 1", though the real ratio peaks at about 4.

### 3. Gaps and jumps (proven for the shape, very likely for 30 of her 34)
- `pair_crossings` cuts a double into two singles where its rails are 7 m apart (`polylines.rs:643`, `PAIR_COVER_M`).
- The double ends in the middle and each single starts 3.5 m to the side. `find_joints` only joins ends within 3 m (`places/mod.rs:29`, `near.rs:239`), so **a cut at 7 m can never join**.
- Each side then gets its own bundle and slot, so a 3.5 m miss can be drawn several slots apart.
- **The numbers fit:** all 30 "found later" gaps are inside one piece, beside a double. Lines 11 and 12 break at the same point by 31.3 and 38.2 px. The 6.9 px between them is exactly one slot.
- This is the same cause as Warsaw's 3.5 m gaps, and not the same as cause 1.
- **Not explained:** the 4 "since opening" gaps. They are exactly 4.00 m (line 15, twice) and 2.00 m (line 2, twice), between different pieces.
- **Astangu's side change** is probably this too, since a new bundle starts where the join is missing. That is a guess until landing 2 prints it.

## The rules

| Rule, as a player would say it | Exceptions | Without it |
|---|---|---|
| Zoomed out, a line sits in its own slot beside the bundle's middle, at every zoom. | Between 13 and 15, where bundles differ (T-7509) | Lines swap sides as you zoom |
| A line is equally wide inside a station box and outside it. | Traffic keeps today's cap until T-7433 | Lines pinch at stations |
| A double and the singles it splits into meet at one point. | None | Lines break off or jump |

**On the orchestrator's lean:**
- **(a) is half right.** Counting from the middle is already true. Don't switch to pure ground order: lines on one track have none, and it would add crossings where they leave.
- **(b) is right.**
- **"One continuous function along a line"** is already how the model works wherever ends join. It needs the right joining distance, not a gap repair.

## Landings

**1. Station box (app only, about 40 min)**
- When `c.setup.placed`, `drawLines` in the box pass gets cap 0. Bare track keeps its cap.
- Passing 0 also brings back the casing and the high-speed middle, so the inside matches the outside.
- Reword the `stationBox` entry in `WIDTH_CHANGES`.

**2. Joining (Rust, about 60 min)**
- First print, for Helsinki's 34 and Warsaw's remaining places, the ground distance, the angle and whether the ends share a joint.
- Set `JOINT_M` to `0.5 * PAIR_COVER_M + 0.1`, which is 3.6 m. It stays under the 4 m between two parallel tracks.
- This replaces the older per-double rail gap rule in tree t7453. Drop that tree's version.
- **Stop and report the shape** if any of the 30 is not a missing joint. The 4 others need their shape printed before anyone fixes them, so this landing may not clear the banner alone.

**3. Zoomed out (Rust and app, about 120 min)** Replaced by notes/T-7513b-plan.md.
- Store one more move per point: the slot offset alone, from layout 13. Put it in words 12 and 13, after the present 12, so no existing index moves. It uses zoom 13's share. `STRIDE` becomes 14, which stays even as the shader needs.
- Below 13, blend from that move to zoom 13's by `placeScale(zoom) / placeScale(13)`. This is exact, not an estimate.
- In `table.rs`, only the ground part is zero for this move. Jump spreading must keep zoom 13's pixels, or it divides by zero. `row` must add no lift to it.
- Read places by scale instead of zoom. This removes the floor at 13, which would also be wrong at other line sizes.
- `placeLodError` and `placeReach` must include the new move, or far copies and clicks go wrong.
- Cost: the place table grows by a sixth.

**Production files**
- `trainworld/app/src/map/rendererDraw.ts#trackStrokes`, and where `rnd.placeZoom` is set and passed on
- `trainworld/app/src/map/strokeWidth.ts#WIDTH_CHANGES`
- `trainworld/sim/src/track/places/mod.rs#JOINT_M`
- `trainworld/sim/src/track/places/table.rs#STRIDE`, `#KEY`, `#to_slot`, `#store`, `#row`
- `trainworld/sim/src/track/wasm/places.rs#line_place_layout`
- `trainworld/app/src/map/linePlace.ts#placeAt`, `#PLACE_GLSL`, `#placeLodError`, `#placeReach`
- `trainworld/app/src/map/strokeLod.ts#LOD_KEY_SCALE`
- `trainworld/app/src/map/rendererStrokes.ts` (the `PLACE_COPY_ZOOM` check)
- `trainworld/app/src/map/drawnJoins.ts#bandView`
- `trainworld/app/src/map/oneWayMarks.ts`, `renderer.ts`, `rendererShaders.ts` (the place zoom uniform)
- `trainworld/docs/ui-map.md`, the lines sharing track and station box parts

**What can be deleted**
- Now: `placeZoom` with its 16-step search, and the shader's copy of the line width ramp.
- With T-7302: the line cap and its `stationBox` entry.

## Effects on other work
- **New York (Hoboken, Canal Street):** order and slots at 13 and closer don't change from landing 3. Landing 2 can lengthen bundles, so recount short crosses there.
- **T-7509:** not solved, stays open. T-7513's goal is met below 13 only, so close it with the 13 to 15 part moved to T-7509.
- **T-7461:** still needed. It fixes widths that differ between stretches in Traffic, not at a box edge. Its tree rebases after landing 3, since both change `table.rs`.
- **Traffic:** looks the same now, because it doesn't draw from places yet. It gets rules 1 and 3 with T-7433, which should also drop the cap.
- **Without `?places=1`:** nothing changes. Every change is behind `placed` or in the place table.
- **Goals:** I found none that gets further away.

## Checks
Each script should take about a minute. Run each test by name with `agent_cargo.py test <name>`, adding `--save <Warsaw save> --ignored` for the save tests.
1. **Side:** on the Warsaw save, at zooms 9, 10, 11, 12 and 13, every two lines in one layout 13 bundle keep their drawn order. It must fail before landing 3. Extend `Drawn::at` in `places_tests.rs` below 13.
2. **Width:** in `strokeWidth.test.ts`, a placed line has one width with the box pass on and off, from 14 to 18.5. Capped cases without places keep their expected results.
3. **Joining:** a 7 m double splits into two singles beside a second line, and the drawn gap is under the banner's own limit at every key. It must fail before landing 2.
4. **Expected results that change:** the table layout `[12, 1024]` becomes `[14, 1024]`, and any test that holds a place still below 13.
5. **Game run:** her Helsinki and Warsaw saves open with no drawn gap banner once every line is checked. The banner samples zooms 12 to the opening point itself, so also step through 12 to 18.5 by eye.
6. **Pictures, before and after:** her four Warsaw views, Hoboken, Astangu and Betooni põik. Reuse `shoot.mjs` and `grab.mjs` in `artifacts/trainworld/scratch/t7478/`, adding a Helsinki entry.

If a fault doesn't reproduce in 2 runs, stop and report the shape you need.

**Time:** about 220 minutes of one agent. Similar finished work: T-7371 39, T-7461 56, T-7427 59, T-7375 126.

Ask Anita: from zoom 14 to about 15.5, full-width lines will cover most of the grey and red fill that shows riders waiting in a station box. Is that fine? I'd say yes, since the fill shows again closer in.

VERDICT: PASS - simplest for all three causes. On the edge: the 4 Helsinki gaps between different pieces, which landing 2 must print first.
