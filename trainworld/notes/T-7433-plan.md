# T-7433 plan: Traffic draws from its own places, widths included

**The orchestrator's calls, 12-22 (after the check, notes/T-7433-check.md; these win).**
- **Order:** T-7374, T-7437, T-7427, then landing 1 (its own task, T-7461, with the count first), then T-7433 (landing 2). Landing 3 only if its count asks.
- **The count uses real riders.** `checks/t4153-net.mjs` makes widths up, so read them from the game after final trips (`renderer.lineWidths`, filled in `demandLayers.ts`). It also counts the players' ribbons (`trafficBands.ts`), the only honest "today".
- **Tests that should fail first:** if one doesn't in two runs, stop and report the shape you need.
- **Commands:** landing 1 `agent_cargo.py test places`, the named `--ignored` ones, one full suite, `wasm`, gates. Landing 2 typecheck, `npm run test:ts` on the two test files, one game run, gates with `--change feature`.
- **Memory:** judged as bytes above master in the same `perf_bench` run.
- `trafficHold.test.ts` starts with the pointer `docs/ui-demand-views.md "Line width by riders"`.
- **Anita is asked about the purpose filter just before landing 2**, not now.
- **Files landing 2 must also cover**, from the check: **Missing Production files and Readers for Landings 2 and 3:** only Landing 1 lists production files ([T-7433-plan.md]). Landing 2 must list its touched files and readers: `linePlace.ts` (including `placeLodError` at [linePlace.ts] / [strokeLod.ts], where Traffic's 3rd word is width in line widths rather than share weighted by `1 - BAND_SHARE`), `rendererShaders.ts#STROKE_VS#TRAIN_VS` (`STROKE_VS` currently computes one segment-wide `wmul`/`loneW` at [rendererShaders.ts] instead of per-end width, and `TRAIN_VS` at [rendererShaders.ts] needs Line's share), `rendererParts.ts#viewStrokeSetup` (must become `traffic && !placesOn && !flags.hasTrafficBands` at [rendererParts.ts], with `hasTrafficBands: false` tested in [strokeWidth.test.ts]), `rendererDraw.ts` (new `trafficWidths` lines need `// view: <key>` per [strokeWidth.test.ts]), `renderer.ts`, `pick.ts#topSeg` ([pick.ts]), `drawnJoins.ts` ([drawnJoins.ts]), `oneWayMarks.ts` ([oneWayMarks.ts]), `demandViews.ts`, `demandLayers.ts`, `clockClient.ts`, and `docs/ui-map.md`.

Written 12-22 by reading only: nothing was run or built. App paths are under `trainworld/app/src/`, Rust under `trainworld/sim/src/track/`. It replaces landing B in T-7374-plan.md. Start after T-7374, T-7437 and T-7427 land, and re-read the names then.

## Know first
- **The main fault is that place and width are two separate things.** A line's place eases past a station while its width jumps there. Storing the width beside the place removes that overlap, and also the page's "held figures".
- **Landing A's three counts mix causes** (section 2). Split them before building anything beyond landings 1 and 2.
- **"Traffic today" in T-7374.md is not what players have.** It is `?places=1` as it stands, every line on its own track. Players have the ribbons in `trafficBands.ts`, which nobody has counted. "Far below today's" is unproven for players, so landing 2 takes pictures of both.
- **Goals:** none gets less true against `?places=1`. Against the players' ribbons it is unknown until landing 2's pictures.

## 1. Invariant and model
**Invariant: at every point a line's place and width are the same mix of two arrangements, and in each arrangement no two lines of a bundle overlap.**

If neighbours are clear in both arrangements, they are clear in any equal mix, so there is nothing to repair. Lines that swap sides are the exception: they have to cross.

**Model:** Traffic's row stores the line's width in the seven numbers that now hold its share. `ease`, `meet` and the blend between zooms then move both together. The table's row size doesn't grow.

| Choice | Removes | Cost in Line view |
|---|---|---|
| **1. Store width with place** (landing 1) | Overlap at width changes, whole | None: Line's rows stay the same |
| **2. Cut slots at the station itself** (landing 1) | Slots changing up to 50 m from the station (100 m at zoom 14) | None |
| **3. Keep room for every pair where two lines close up** (landing 1) | Part of the 26 km past the opening | None: with equal widths the sums are the same |
| **4. In Traffic a line keeps its slot until its own track is clear** (landing 3, only if the count asks) | Joins and leaves, and the part of "separate bundles" that is really a line about to join | None |
| End every move before the join (T-7374.md's idea) | Joins only, and not near-parallel ones | Every line leaves its track 30 px or more earlier. **Not taken** |
| Bundles of Traffic's own | Most of all three | None, but lines change bundle when you switch views, and small rider changes flip bundles (measured, T-7302). **Not taken** |

**Why nothing simpler works:** easing only on the thin side of a station fails where one line widens and its neighbour narrows at the same place.

**Track rules:** 0 added, 0 removed. T-7302 rewords R39.

## 2. Where each overlap comes from
**Joins, leaves and width changes: 131 / 79 / 8 km at zooms 14 / 15 / 16, up to 30 px**
- *Proven:* `ease` moves the place on both sides of a station, while the width is one number per row. On the wide side the neighbours have made only part of the room.
- *Proven:* `Slots::by_width` cuts halfway between two places. Away from joins those are 100 m apart at zoom 15 and 200 m at 14, and `find_bundles` adds none where a width changes. So the cut can be about 28 px off, with the full overlap in between.
- *Proven:* at a join the place is halfway between the slot and the line's own track, which can lie under a wide neighbour.
- *Guess:* width changes are the larger part, because the made-up widths change by up to 29% at every station.

**Past the opening: 26 km at zoom 16, up to 22 px**
- *Proven:* the count's `look` returns "own tracks" before it checks for joins or width changes. So these 26 km include the causes above.
- *Proven fault, share unknown:* `side_by_side` keeps only next neighbours apart. Where A and B close up to swap, C is held clear of B only. If A is wider, it covers C by half the difference, up to 17 px. Equal slots never show this.
- *Guess:* closing up over a fixed 60 px (`SIDE_RAMP_PX`) is too short for wide lines. Landing A's note suspects this too.

**Separate bundles: 89 / 27 / 3 km**
- *Proven:* bundles are found with Line's widths, so wide ones can reach the next street's.
- *Proven:* a line that hasn't joined yet has no bundle, so the count files it here too. T-7374.md blames only the next street.

**Ragged ends at Penn Station**
- The picture was drawn by a Python script (`midtown.py`) with flat ends, not by the game, whose shader extends its caps. Check the game's picture first.
- *Guess:* past a bundle's end `spine_on` stands still, so the last short piece points backwards. If the game shows it, let the spine run straight on past its ends.

**Are real widths milder? Probably (guess).** The made-up ones spread evenly on a log scale, with a middle of about 1.2 line widths. The game's rule is straight: 0.33 plus 4 times the share of the busiest stretch. A middle of 1.2 would need the middle stretch to carry 22% of the busiest one's riders. Midtown's trunks may still be as wide.

**Find out first, about 30 minutes, no production code:**
1. Open `T-007-real-nyc.save` with `play.mjs`, wait for final trips, and turn on Traffic.
2. Save each line's width by stretch, read the way `checks/t4153-net.mjs` reads Traffic.
3. Let `places_real_save_traffic_covers_less_in_its_own_slots` read that file, and keep the made-up widths when there is none.
4. Split its rows: width change, join or leave, third line at a swap, line about to join, two streets. Count overlaps over 4 px separately.
5. Run it once with each set of widths. That is the "before" for every stop below.

## 3. What stays accepted
New York has about 4,494 km of line. These figures are from the made-up widths.

| What | Most | Why a player wouldn't mind |
|---|---|---|
| Two lines swapping sides | 133 / 81 / 57 km | They have to cross somewhere |
| Two streets' bundles | 89 / 27 / 3 km, an upper limit | Mostly Midtown at zoom 14, and it clears as you zoom in. Anita judges the picture |
| A gap past the opening | 2.8 px on tracks 4 m apart | Thinner than the thinnest line |
| Joins, until landing 3 is decided | the count's figure | Short, and only beside a much wider line |
| Steps back | 19 on New York, 8.7 px at worst | Four places, seen only at some zooms |

The old "4 px at joins" is dropped. It came from a made-up network.

## 4. Landings
**1. Width stored with place (Rust), about 85 min with the count above, Opus.**
- `table.rs`: Traffic's third number is the width in line widths. Lines in no bundle get rows too. A width change counts as a jump, and so does every neighbour's move at that cut, however small. `meet` counts width in its length.
- `slots.rs`: `Slots` keeps each cut's metres, taken from where the stroke ends. `places_px` keeps every pair apart by half of both widths, times the largest closing-up factor between them.
- **Fails first:** `places_traffic_moves_neighbours_gently_where_a_line_gets_wider`, extended to ask for no overlap at any zoom. I expect several px today. If it doesn't fail, stop and report.
- **Second test:** three lines, a wide and a thin one swapping beside a third, which must stay clear.
- `places_line_view_is_the_same_whatever_the_riders` must keep passing. Traffic tests that read the share read the width instead; list each one.
- **Stop if**, against the count on the same tree just before:
  - overlap at width changes isn't under 1 km at zooms 14 and 15
  - any other row grows by more than 2%
  - Line's rows change
  - points grow by more than 5%
  - any value passes 32 line widths

**Production files**
- `trainworld/sim/src/track/places/table.rs#View#Look#to_slot#pushed#push_at#moves#meet#view_places#places#row#write_stroke#write_drawn`
- `trainworld/sim/src/track/places/slots.rs#Slots#by_width#places_px#side_by_side`
- `trainworld/sim/src/track/wasm/places_tests.rs`
- `trainworld/notes/T-7433.md` (new)

**2. The page draws it, about 85 min, Opus. Needs Anita's answer (section 5).**
- `linePlace.ts`: `placeAt` and its shader twin also return the width. In Traffic the share comes from Line's row, since the 1 px gap, parted doubles and trains still need it.
- Strokes, clicks, joins, arrows and trains read Traffic's row. Each stroke end uses its own width. No new texture, since 16 of 16 are used.
- A line with no places yet, just after an edit, keeps the width the page fills today.
- New `trafficHold.ts`: sends widths only once trips are final, after an edit that changes a line's stops, and after a load. It keeps the map in Line view until the first places arrive, and holds bus widths until the matching network arrives.
- If the first pass fails, the map stays in Line view until the next edit or final trips.
- **Fails first:** new `trafficHold.test.ts`. Nothing is sent while trips are calculating, and rail and bus widths change with the same network.
- **Approved change:** `strokeWidth.test.ts:158`. Traffic's setup with places on becomes the same as Line's.
- **Game run on New York:** the switch-off pictures match master's. With it on, Woodside, Times Square and Penn Station at zooms 14 to 18, beside the players' ribbons.
- **Stop if** the switch-off pictures differ, or a line moves before final trips other than the edited one.

**3. A line keeps its slot until its track is clear, about 90 min, Opus. Only if needed.**
- Build it if, with real widths after landing 1, joins and lines about to join overlap by more than 4 px on over 10 km at zoom 15. The 10 km is my judgement.
- It lives in `View::traffic`: the line keeps its position in the order while the bundle runs on beside it and its own track isn't clear at the widths drawn. Line view doesn't use it.
- **Fails first:** a line leaving nearly parallel to a wide neighbour.
- **Stop if** those kilometres don't halve, or side swaps grow.

**Memory, once Traffic has been opened**
- One copy is 21 MB more on New York and 44 MB on Asia. The clock, the page and the graphics card may each hold one, so perhaps 65 and 130 MB (guess). Anita was told about 12 MB.
- After landing 2, ask the orchestrator for one New York `perf_bench` run, judged on bytes. Stop and tell Anita if it is over 65 MB. Never opened, it costs nothing.

## 5. What the player sees
- **While trips calculate:** nothing moves or changes width. When they finish, lines, widths and buses change once, together.
- **At a station:** the width tapers over a short distance instead of stepping. The hover still gives each stretch's exact riders.
- **Purpose filter or kind of day:** the old widths stay until the new layout is ready.

`Ask Anita:` In Traffic view, when you pick another purpose (say, only work trips), lines need new widths and new positions, which takes about 3 seconds on New York (a guess). May they keep their old widths until then and change once, all together? I recommend yes: changing the widths at once would make lines cover each other for those seconds.

## 6. What changes for other tasks
- **T-7376:** waits for landing 2, and for 3 if it is built. Its plan adds Traffic cases for a stored width, and a failed first pass.
- **T-7399:** an edit can still be laid out locally, because widths hold while trips calculate. New final trips change every line's width, so they still need a whole pass in the background. If landing 3 is built, "nearby" must include lines that keep a slot past their bundle's end.
- **T-7302:** also deletes the Traffic width filling in `demandLayers.ts`, once lines without places have another width. Its line "only drawn widths change inside the slots" while trips calculate is void.

## Where the sources disagree
- **"Today":** own tracks in T-7374.md, ribbons in T-7374-plan.md.
- **The 26 km:** "not traced" in T-7374.md, but the count's own code shows it includes joins and width changes.
- **Overlap at joins:** 4 px accepted in the plan, 30 px counted on New York.
- **While trips calculate:** T-7302's plan lets widths change; T-7374's plan and this one hold them.
- **Memory:** 12 MB told to Anita, 18 MB guessed in the plan, 21 MB measured for one copy.

VERDICT: simplest
