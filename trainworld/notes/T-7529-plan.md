# T-7529: no line vanishes while bundles open

**Settled (orchestrator, 12-23), after notes/T-7529-check.md (PASS):**
- T-7523 is merged into this task: Warsaw's 39 places and Helsinki's 30 (notes/T-7453.md) are its cases too, so step 2A prints them beside 7th Avenue.
- Step 2A also prints Helsinki's lines 55 and 56 at zoom 15 (24.72843, 59.43782): they overlap for 120 m on one shared track while bundles are still closed. Say what causes it; it may be another fault (notes/T-7453.md).
- Landing 1 starts once T-7376 and T-7450 are in. Step 2A once T-7509 and T-7453 are in; it is a print and a count only, and reports before 2B.
- The HIDDEN test mixes Traffic's width by `closed`, as landing 1 does (`Drawn::width` gives the riders' width alone).
- The question for Anita waits for 2B's pictures.
- **Also to ask her then:** in Traffic, crowded lines lose their red edge once zoomed in, because the pale band covers it (from about zoom 16 now, from 16.7 before). Keep the edge at every zoom, or leave it?
- **Order of work:** the app part of landing 1 first, with its unit tests and pictures. The HIDDEN count and step 2A's print need `places_tests.rs`, which T-7503 holds: they are written once it has landed, so landing 1 can go in without them.

From reading and arithmetic only; nothing was run. px figures and zooms marked "about" are my own sums for New York at normal line size.

## Answer first

- **Teal is hidden because the bundle's order is the reverse of the tracks' order.** This is T-7523's fault. It affects both views.
- **Traffic has a second, smaller cause:** lines keep their riders' width after they have reached their tracks.
- **One width rule fixes the second cause for certain, but won't show teal at 16.3.** Only the order can do that.
- **So there are two landings.** The order one starts with a print and a count, because fixing the order everywhere was tried before and made New York worse.

## 1. Why teal is hidden

| 7th Avenue, west to east | Order |
|---|---|
| Bundle at zoom 15 (`new_line_times_15.png`) | red, teal, blue |
| Own tracks at 17.2 (`new_line_times_17p2.png`) | blue, teal, red |

- **Teal shares no track here.** At 17.2 each line has its own double track: blue about 8 m from teal, red about 17 m. Hiding teal is wrong at every zoom.
- **Sources disagree:** `T-7428-plan.md` line 31 saw this reversal but guessed that two of the lines share a track. The 17.2 picture shows they don't.
- **Line view:** the bundle opens from about 15.9 to 16.7. Red passes over teal at about 16.1 and blue at about 16.2, so teal is mostly covered from about 16.0 to 16.4.
- **Traffic:** the same crossing lasts longer, because red is about 37 px wide and teal about 22.
- **Traffic's second cause:** places finish moving when 4 m is 7 px (about 16.7). Widths only start to change there and finish at 10 px (about 17.2). In between, busy neighbours overlap even in the right order.

**T-7523's count misses this.** Its "2 places in New York" come from zooms 15 and 15.4. The test stops at 15.8, and New York's bundles only start opening at about 15.9. An older build measured 693 km of line pairs on the wrong side once open (`T-7437.md`).

## 2. The width rule (landing 1)

**A Traffic line's solid width follows the same share as its place: its riders' width in the bundle, Line view's width on its own track.** The pale riders' ribbon fades in by that share too.

**Why neighbours can't overlap:** place and width then change in step. If two lines are in track order and their tracks are at least a line's width apart, they touch in the bundle and only move apart from there.

| | Now | After |
|---|---|---|
| Line view | already follows the share (`bandWidth`) | no change |
| Traffic, bundled | riders' width | same |
| Traffic, 15.9 to 16.7 | slides at full riders' width | slides and thins together, ribbon fading in |
| Traffic, 16.7 to 17.2 | wide lines overlap | exactly Line view's lines, with the ribbon behind |
| Traffic trams, zoomed in | as wide as trains | 0.75 of that, as in Line view |

**What goes away:**
- No constant. The 7 px and 10 px limits still part bare track and doubles.
- With places on, Traffic no longer has its own width timing or tram width.
- The old timing stays for `places` off until T-7302 deletes it.

**Don't move the opening to 10 px instead.** It would keep lines off their tracks for longer, and the last stored zoom (17.2) would have to change in Rust and the app.

**Build:**
1. `strokeWidth.ts`: one helper with its shader twin, `mix(Line view's width, riders' width, closed)`.
2. `rendererShaders.ts`: use it for `lineWidth`, `loneW` and the crowded red edge. The ribbon keeps the riders' width. Its gate and fade read `1 - closed` in place of `t`.
3. `rendererDraw.ts`: in Traffic, draw the ribbon's pass (`laneModes`, `linesApart`) once `closed < 1`.
4. `pick.ts`: `loneW` uses the helper. A click hits the wider of the solid line and the ribbon.
5. Station boxes keep their limit and Line view's places.

## 3. The order (landing 2, takes over T-7523)

**It can't be one step with landing 1.** That one is app drawing; this one is Rust layout. But T-7529's goal in Line view is the same thing as T-7523, so merge the two tasks.

**Using track order everywhere is already ruled out.** T-7437 built it: side changes along the lines at zoom 15 went from 259 to 576, and Woodside became a weave. It also goes against goal Lines 3, "in one steady order".

**Likely cause, not proven:** `order.rs#settle` adds up which side the tracks lie on over the whole gap between two "reasons" (mostly where a line leaves). Red seems to cross the other two north of Times Square, around 48th to 50th Street. A long stretch on each side of one real crossing then cancels out, and one side wins for the whole trunk.

**Step A, before any change:**
- For red with teal and teal with blue, print the reasons, the lean in each gap, the track crossings and the side chosen.
- Run the count in section 4.

**Step B, only if the print shows one real crossing cancelled out:**
- **Rule:** if a gap's tracks lie clearly one way before a crossing and clearly the other way after it, the lines may change sides there.
- "Clearly" is the existing price of a side change (`TURN_COST`), about 920 m on each side. There is no new constant.
- Split the gap at its best single crossing, never at every crossing. Tracks that weave to and fro, as at Woodside, still cancel out.
- About 15 lines in `settle`. Zooms 14 and 13 copy the result.

**Stop and report if:**
- the print shows another cause;
- `places_nyc_woodside_is_one_bundle_until_it_opens` fails;
- drawn crossings in New York at zoom 15 rise by more than 10%, measured on master first;
- the hidden count falls by less than a third.

**If it stops, some passing is unavoidable.** Two lines in reverse order must cross as the bundle opens. T-7529 then closes with landing 1, and Anita is told that a line can be covered for about 0.4 of a zoom level.

## 4. Proof

**One count, "HIDDEN"**, a new ignored test in `places_tests.rs`: km of line with under 2 px of its width showing beneath all other lines together, where its track is at least a line's width from each of theirs.
- Zooms 15 to 17.2 in steps of 0.1, on New York and Warsaw, in both views.
- New York's Traffic uses the real riders in `scratch/t7461/riders.txt`; Warsaw's uses the test's made-up ones.
- It prints the ten worst places, and 7th Avenue from Penn to 50th Street separately.

| | Expected |
|---|---|
| After landing 1, Traffic from the end of opening to 17.2 | 0 km |
| After landing 1, Line view | unchanged |
| After landing 2, 7th Avenue, both views | 0 km at every zoom |
| After landing 2, whole saves | lower; report what is left |

**App tests:**
- Two Traffic lines in track order never overlap at any share.
- At share 0, Traffic's solid width equals Line view's for trains, trams and high speed.
- One changed result: with places on, the ribbon's fade is `1 - closed`, where it was `t`.

**Pictures**, before and after: Times Square and Penn at 15, 16, 16.3, 16.5, 16.7, 17.2 and 18 in both views; Woodside at 14, 15 and 16.3; Warsaw Reduta at 15, 15.8 and 16.3.

## 5. What players have now

| Place at 16.3, Traffic | Players now | New drawing |
|---|---|---|
| Times Square, north side | teal shows between blue and red | teal hidden |
| Times Square, south side | teal mostly covered | teal hidden |
| Penn | a thin strip of teal | teal hidden |

- **At this spot the new drawing is worse** until landing 2. At 15 it is better: teal shows, and lines no longer jump over each other.
- Across New York it was far better at 16.5: 3 km hidden against 1,049 km. That count is older than T-7477, which changed how bundles open, so don't rely on it. HIDDEN replaces it.

## Landings and minutes

| Landing | After | Minutes, Opus (guesses) |
|---|---|---|
| 1. Traffic's width follows the share, plus the HIDDEN count | T-7376 and T-7509 | about 80 |
| 2A. Print and count | T-7509 and T-7453 | about 30 |
| 2B. Split at one real crossing | 2A, if it confirms | about 60 |

- Landing 1 shares `pick.ts` with T-7450, so don't run them together.
- T-7523 closes into T-7529. T-7527 stays separate.

## For Anita, with the pictures from 2B

Ask Anita: On 7th Avenue the red line's tracks really cross the blue and teal ones near 48th Street. Zoomed out, the new drawing leaves that crossing out, so lines pass over each other as you zoom in and teal vanishes for a moment. Should the crossing be drawn zoomed out too? I'd say yes for long, clear crossings like this one, and no where tracks weave back and forth.

Don't send this if 2A finds another cause.

## Production files

Landing 1:
- `trainworld/app/src/map/strokeWidth.ts`
- `trainworld/app/src/map/rendererShaders.ts#STROKE_VS`
- `trainworld/app/src/map/rendererDraw.ts#strokeDraws`
- `trainworld/app/src/map/pick.ts#topSeg`
- `trainworld/docs/ui-map.md`
- `trainworld/docs/ui-demand-views.md`

Landing 2:
- `trainworld/sim/src/track/places/order.rs#settle`
- `trainworld/docs/ui-map.md`

Tests and notes:
- `trainworld/app/src/map/strokeWidth.test.ts`
- `trainworld/app/src/map/crossoverPick.test.ts`
- `trainworld/notes/T-7529.md` (new)

**On the edge:** landing 2B. Its cause is inferred from pictures and code, so 2A must confirm it first.

VERDICT: PASS - simplest: Traffic's width follows the share that already moves the line, and the reversed order is fixed at its source in `settle`, only if a print confirms it
