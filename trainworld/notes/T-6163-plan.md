# T-6163 plan: lines in a ribbon ease apart together

**Orchestrator 11's call (12-11):** the open decision is decided: when a line has too little room on the side with fewer
lines, the ease moves to the side with more lines (her 12-11 rule: a line sits off its track only where other lines need
the room). Easing at the zoom in view is T-6166, not this landing.

Written 12-11 against master 0fd3d81e6 (T-6147 landed; its tree diff read before it landed is identical in lineBands.ts and
ribbonSlots.ts). Read-only. Paths are under `trainworld/app/src/map/` unless they start with `trainworld/`. Her save:
`artifacts/trainworld/scratch/t6147/fetched/trainsworld-new-york-boblovespi-day-506.save`. Scripts and outputs:
`artifacts/trainworld/scratch/plan6163/` (`mids.mjs`: each line's track, the middle it reads and where it is drawn, from
T-6147's own dump `scratch/t6147/tsq-rework2.json`; `tracks.mjs`: each piece's tracks and which one a line uses).

## Her question first: do tracks with no line take part? No (master and T-6147 alike)
- The ribbon walk skips any piece no line runs on (`lineBands.ts#bands` `ribbonAt`: `!on.has(f)`), and the side-by-side
  samples are built only from those pieces (`besideSamples(on, ...)`). `on` holds only lines that run and are not buses
  (`bandRuns.ts#expandRuns`). So a line-free track never counts toward a ribbon's middle, its fit (`fitGroups`) or where it
  starts.
- **The grey track beside the yellow pair is the pair's own track.** N and R both run on track 2 of their double (pieces 240,
  363). Between 280 and 340 m north of Times Sq-42 St the pair is drawn up to 10.6 m east of it at z15.5 (33 m at z14), so the
  double's grey rails show beside it.
- **Her LIRR N purple is the same cause.** The ease into a bundle sits wholly on the side with fewer lines, up to 250 m plus
  50 m per line (at most 800 m), so a line joining a big LIRR bundle leaves its track up to 800 m before anything is in its way.
  The slot part is in line widths and the middle part in metres, eased over two different windows, so the curve's shape
  changes with zoom.
- One way a track's width does count: a line's place in a ribbon is its piece's centre line, so a line on an outer track of
  a 4-track piece is counted 4-6 m from its own track. That's not this wiggle (N/R's pieces are doubles), and not checked
  against her LIRR spot.

## Diagnosis: the yellow wiggle is the per-line ease
From T-6147's own dump at z15.5 (`mids-z155.txt`; 0 m = Times Sq-42 St, across = metres left of the stretch):
- The ribbon goes 8 lines (to about 290 m), then 6 (1, 1X, 2, 3, N, R: about 290-330 m, by `fitGroups` at zoom 15), then
  N/R alone from about 330 m.
- **The N/R pair overshoots.** Its centre, measured from its own track, goes -6.5 m at 280, -10.6 at 300, -9.5 at 320, -6.7
  at 340, -2.7 at 360, +1.5 at 380, +2.4 at 400, then back to 0. The values it moves between are about -4 (8-line ribbon),
  +4 (6-line) and 0 (alone).
- **Cause: one line, two eases.** Its slot (in line widths) eases over its own window (on the narrower side, up to 450-550 m),
  and its metres to the middle over another (T-6147's `mc`/`mL`, 250 m). Where they should cancel, they don't.
- **Lines of one ribbon read different middles there.** At 300 m the red lines read 45-48 m and N/R read 33-34 m, a 14 m
  spread. T-6147's middle holds inside a ribbon; it breaks at the ribbon's ends because each chain places its own windows.
  The same goes for the anchor squeeze T-6147's notes name (1/1X's joint at 605/595, 22 m before the 4-to-8 change).
- **Left after this task, a separate cause:** the 6-line ribbon lasts only about 40 m. With one shared ease, N/R still nudge
  about 4 m toward the red lines and back (estimate, not run). That comes from `fitGroups` judging the fit at zoom 15, not the
  zoom in view, and belongs with the zoom landing below.

## Simplest model and invariant
- **Invariant (I-ease): each ribbon change has one ease, stored once and read by every line of both ribbons.**
  - The ease is one window: where it sits and how long it is.
  - A line's slot, its metres to the middle and its Traffic weights all move through that window together, with the same
    S-curve weight.
  - So at every place, all lines of a ribbon read the same middle, eases included.
  - Each line moves between its two values monotonically, and two neighbours stay one pitch apart, at every zoom.
- **Where the window is decided:** once per change, from what every line of the change proposes.
  - Each line's chain proposes a step: its place, the two ribbons' line counts, and how much straight room it has on each
    side before its own chain end, anchor or turn (`straight`).
  - The change keeps today's side (fewer lines), if every line has a full ease's room there.
  - Else it takes the side where the smallest room is larger. If neither has room, the ease is centred.
  - Its length is the smallest room on that side, from 30 m (`BAND_RAMP_M`) up to the full ease (250 m plus 50 m per line,
    at most 800 m).
  - So 1/1X's 22 m joint before the 4-to-8 change puts that change's ease inside the 8-line ribbon, for all four lines.
- **Keyed by the change itself.** The key is the change's member lines (the wider ribbon's lines, a stop not counting),
  whether the step enters or leaves that ribbon, and its place on the ground. Two members' steps lie within one sample
  (25 m) of each other, and a second run of the same ribbon is a whole gap away, so steps within 50 m are one change.
- **Why nothing simpler works:**
  - Putting slot and metres on one window per line only fixes the overshoot. Lines on different tracks still place their
    windows apart, by their own turns, ends and anchors. That is how T-6147's session 1 failed: metres rode each line's slot
    curve.
  - A window from the change alone, with no room limits, puts an ease across an anchor joint or past a chain end. Then the
    strokes meeting at a joint stop agreeing (T-2222's joined-segment check).
  - Storing the ease in lineBands' walk records would need ribbon runs followed across pieces there: a bigger change, and
    the rooms (chain ends, anchors) are only known per line in ribbonSlots.
  - Making the ease depend on zoom needs a different band format (below).

## Places that change
- **ribbonSlots.ts#lineSlots, `easeChain`.** Split it in two.
  - First half: build the pieces (as now) and the step proposals (place, the two line counts, the room on each side).
  - Second half: read each step's window from the change, then sweep.
  - Its own window rules go: the metres window, the `room`/`ms` code, and the slot side and length.
  - The pin steps stay as now: an anchor's pin is the widest ribbon's value at the joint, eased into the chain. Its room
    counts in its change's proposal.
- **ribbonSlots.ts#ribbonSlots.** Three passes:
  1. Every redone line proposes.
  2. Each change touched gets its window (in `SlotState`).
  3. Sweep every redone line, plus any kept line that reads a change whose window moved.
  - With `check`, the whole pass must equal the kept one (as now).
- **ribbonSlots.ts#sweepKnots.** One window per step.
  - `vm` becomes the pieces' own metres at that place, mixed by the same weights as `v` and the recipes.
  - `moves` reads a jump in metres at the step again, since metres now ride the step.
  - The separate metres windows go, and the order pass stays as it is. A stop's step that changes nothing still slots
    between the moving ones, so a stop never cuts a shared window.
- **ribbonSlots.ts#SlotState / `newSlotState`.** Add `eases`: change key to window, and the lines that read it.
- **ribbonSlots.test.ts.** New shape 18 (below). Some assertions change on purpose, each because a change's ease is now
  shared (name each in the report):
  - Shape 13: "line 1 still easing its slot at 800 m".
  - Shapes 3-5: the ease lengths, but only where a member's room now cuts them.
  - Every other shape must pass unchanged. If one fails, stop at that first failure and report it (CLAUDE.md).
- **trainworld/docs/ui-map.md**, side-by-side paragraph, the lines on the ease ("A line's metres follow the middle... both
  ribbons" and "Every change of a band's shift... common stretch"): one ease per ribbon change, stored once; slot and middle
  move through it together; its side and length are the smallest room any of its lines has.
- **trainworld/DECISIONS.md**, map look: why a change's ease is shared and sized by its tightest line (her Times Sq wiggle).

## Readers, from a search (owner after: the change's window in `SlotState.eases`, written by `ribbonSlots`)
- Step windows `sc`/`sL`/`mc`/`mL`: ribbonSlots.ts:453-482 (written in `easeChain`), :487 (the `sweepKnots` call), :566
  (`SweepIn`), :597-647 (`lo`/`hi`, the order pass, knots, `mLo`/`mHi`), :684-688 (`mix`, the S-curve), :710-715 (`vm`).
- `straight`, `TURN`, `HEAD_M`: ribbonSlots.ts:14-17, :435-452, :478. `BAND_RAMP_M`: bandConstants.ts:27, ribbonSlots.ts:446.
  These are the line's room. Kept as each line's proposal.
- `SMOOTH_M`, `SMOOTH_PER_LINE_M`, `SMOOTH_MAX_M`: bandConstants.ts:47-49 (owner), ribbonSlots.ts:392 (loop laps), :470-471
  (metres room, goes), :475 (full ease); ribbonSlots.test.ts:284, :297.
- Pins: ribbonSlots.ts:342-364 (`pins`, `outOf`, `pinFor`), :385, :410-412 (`pinA`/`pinB`), :461, :477.
- `sameLines`: ribbonSlots.ts:292-301 (context), :462 (a stop carries the metres on; kept).
- `metresAt`, `M_STEP`: ribbonSlots.ts:574-588, :635-652, :711-715, :783 (knot thinning; kept).
- Out of this file: nothing. The knots keep their format (`Strokes.band`, `a_band_m`), so the strokes, trains, picking and
  chevrons (`bandShiftAt`, `RIBBON_PULL_GLSL`) read them unchanged.

## Deletes
- `SweepIn.mc`, `SweepIn.mL`.
- In `easeChain`: the metres window (`room`, `ms`, `mc`/`mL`) and the per-chain slot side and length.
- In `sweepKnots`: `mLo`/`mHi`/`mMoves`, their order loops and knots, and the `done` loop in `mix`.
- The comment saying the middle moves over a window of its own.

## What the player will see
North of Times Square, as the red lines curve away, the yellow N and R pair no longer swings about 10 m east of its track and
back. Red and yellow part together, keeping one gap. Wherever lines join or leave a group drawn side by side, every line of the
group curves over the same stretch, so no line wanders off on its own. Where one line has little room (a joint, a turn), the
curve moves to where all of them have room. Still there after this landing:
- a smaller nudge of about 4 m in and back at Times Square, from the 40 m 6-line ribbon;
- the purple LIRR N leaving its track before its bundle begins.

No new controls or text. Changelog: one fix, map area: "Lines drawn side by side curve apart together where some of them
leave, instead of one line swinging out on its own" (`--fix`).

## Edit time and derived state
- **Edit time:** proposals are cheap, made per redone line as the pieces are now. The keyed windows add one map lookup per
  step. Kept lines are swept again only when a change they read moved. No whole-network pass.
- **Derived state:** `SlotState.eases` is new derived state, rebuilt from the proposals, and checked by `?patch=check` and
  t4153-net (kept equals whole). Storing it on the walk records instead would need ribbon runs there (see "Why nothing
  simpler works").

## Production files
- `trainworld/app/src/map/ribbonSlots.ts#ribbonSlots#lineSlots#sweepKnots#newSlotState`
- `trainworld/app/src/map/ribbonSlots.test.ts#*`
- `trainworld/docs/ui-map.md`, `trainworld/DECISIONS.md`

## Done command and tests
- **Shape 18, "Times Sq north end"**, shaped on her save (piece and track numbers from `tracks.txt`, places from
  `mids-z155.txt`):
  - **Tracks.** Four doubles, two lines each, straight and side by side for 200 m: Q/W at 0, N/R 12 m north, 2/3 27 m,
    1/1X 35 m. Then N/R splays 0.25 m per metre off Q/W, and 2/3 with 1/1X curve 0.6 m per metre off N/R. 1/1X has a
    3-ended joint (both tracks of a 4-track piece meeting a double) 22 m before the 2/3-and-1/1X ribbon widens, as at
    605/595.
  - **Assert 1:** at every knot of every line, lines in one ribbon at that place read one middle, within 0.5 m.
  - **Assert 2:** across each step, each line's drawn centre at line widths 11 m and 27 m (z15.5, z14) stays between its two
    pieces' values.
  - **Assert 3:** the eases of one change start and end within one sample for every line of it.
  - **On master first:** asserts 1 and 2 must fail (about 14 m spread and the overshoot). If they don't, stop and report.
- `npm run test:ts --prefix trainworld/app -- src/map/ribbonSlots.test.ts`, then `src/map/bandConstants.test.ts` and
  `src/map/corridors.test.ts`.
- `npm run check --prefix trainworld/app`.
- `node trainworld/checks/t4153-net.mjs 2 12 artifacts/trainworld/scratch/t6147/fetched/trainsworld-new-york-boblovespi-day-506.save --traffic`
  (kept equals whole; this matters more now that lines share windows).
- Her save: T-6147's `scratch/t6147/dump.mjs` from the tree, then `node artifacts/trainworld/scratch/plan6163/mids.mjs <dump>
  15.5 180 500 20`. Done when, at 260-400 m, lines in one ribbon read middles within 1 m, and N/R's centre never goes past -4
  or +4 m from its track.
- One game run: `node trainworld/checks/t2222-band-sweep.mjs http://localhost:<port>/ --line`. Joined-segment jumps must not
  go above master's 108 (real save) and 71 (Tokyo).
- `node trainworld/checks/gates.mjs --change fix`. Budget row: App logic.
- One before/after sheet of Times Sq at zooms 14, 15.5 and 17, as `artifacts/trainworld/review/t6163-tsq.png`, framed on her
  crop (`her-tsq-yellow-wiggle.png`: Times Sq-42 St to the N/R station north of it).

## Estimate and builder
- **Similar tasks:**
  - T-6147: lineBands and ribbonSlots, +311/-116 lines, several sessions over 12-11.
  - T-6077: ribbonSlots made new, +861/-509 lines, three Opus agents, 34 + 52 + 23 min.
  - T-6104: a sweep ordering fix, +60/-36 lines.
- This task is about +150/-90 lines: the proposal and window pass is new, `sweepKnots` loses code, plus one test shape and two
  doc paragraphs. **100-120 min, one landing.**
- If keying the windows fights the edit cache, here is the split by landing:
  - Landing 1: one window per step for slot and metres, rooms per line. This fixes the overshoot (her wiggle).
  - Landing 2: windows keyed per change. This makes lines agree, and fixes the anchor squeeze.
- **Builder: Opus.** A wrong call here is quiet: kept-versus-whole caching, and windows that look right on one zoom.

## Next landing, not this one: the ease follows the ribbon's drawn width (her 12-11 follow-up)
Her follow-up: the ease starts and stops at fixed places in the world, but the bundle's width changes with zoom. So zoomed in
the line leaves too early, and zoomed out it is too close or overlapping.
- **Why it doesn't fit here:** today the knots are worked out once, in metres along the stroke. The shader only interpolates
  them. A window that depends on zoom needs either the shader to compute the S-curve from each change's window, or knots per
  zoom band. That is a new band format and shader path.
- **The same zoom issue:** `fitGroups` judges the fit at zoom 15. If it were judged at the zoom in view, splays would need no
  ease at all, since its merge (pool the ones that overlap) moves continuously as the tracks part. That also removes the 40 m
  6-line nudge and puts the purple LIRR N on its track until its bundle.
- **Proposed:** a design round, then about 2-3 h. T-6163 makes the window one stored thing per change, so that landing
  changes one value and its shader reader.

VERDICT: simplest (one ease per change, kept in `SlotState`). The simpler "one window per line" fixes only the overshoot, and
the simplest overall (fit and ease at the zoom in view) is the larger next landing.
