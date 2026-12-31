# T-8301 plan: trains move smoothly on trips that run for days

Written 2026-12-31 against master 26f0193e1. Read only: nothing here was run. Paths are from `trainworld/`.

## Is it still there, and would a player see it
- **On master, yes.** `trainDist` (app/src/map/trainEval.ts) works out trip time as one float32 number (`u_time - a_trip.y - a_lag`) and distance along the line as another (`p.y + p.z * tt + ...`, then `M.w - s` for the return run).
- **The task's cause is half of it.** Distance is rounded as coarsely as time: at 3,000 km into a line float32 steps are 0.25 m, at 5,000 km 0.5 m. Mending time alone leaves about half the error or more.
- **Measured** (notes/T-6201.md, 12-15, a player's save with Helsinki and Tallinn, day 121): a trip 102 hours old at 40 km/h was up to 0.436 m off, and 633 of 2,030 samples were over 0.05 m. Nobody checked why that trip is so long; its phase table does run past 368,900 s.
- **"1.4 px at the closest zoom" is wrong.** That is zoom 17. The mouse goes to zoom 22, a finger to 20 (`mapView.ts`).

Worst case by arithmetic (half a step of trip time, plus half a step of distance, twice on a return run with as much still ahead: the first two rows), at 45 degrees latitude, CSS pixels:

| Hours into the trip | Speed, distance | Off by up to | Zoom 18 | Zoom 20 | Zoom 22 |
|---|---|---|---|---|---|
| 10 | 120 km/h, 1,200 km | 0.19 m | 0.9 px | 4 px | 14 px |
| 24 | 120 km/h, 2,900 km | 0.38 m | 2 px | 7 px | 29 px |
| 72 | 120 km/h, 8,600 km | 0.8 m | 4 px | 14 px | 58 px |
| 102, measured | 40 km/h, Tallinn's latitude | 0.44 m | 3 px | 11 px | 46 px |

- **Who sees it:** someone following a train (the camera takes the exact place, the train is drawn at the rounded one, so it shakes in the middle of the screen), or watching at real speed. Not followed at the ordinary speeds, a train moves about 33 m a frame at 120 km/h, and nobody can see it. Each car is rounded by itself, so the gaps between cars change too.
- **Value:** small and real. No player has reported it. P4 is right: build it when a logic builder is free, not ahead of anything a player reported.

## Simplest model and invariant
**A drawn train's place is a whole sample of its line plus metres past it, and its time is counted from the start of its phase.** Neither number grows with the trip, so nothing is rounded more on day 5 than in hour 1.

- **Time.** Add the phase's start to the departure first (both are stored, both large, of opposite sign, so the sum is small and exact), then take it from the hour's clock. The phase search compares in the same way.
- **Distance.** `d` becomes a pair everywhere in the train shader: `x` = whole samples (an exact integer), `y` = metres past that sample. The phase's stored start splits into the pair with no loss, because samples are 50 m apart (`SAMPLE_STEP`, clockState.ts). What the train has moved in its phase, car offsets and the heading's two ends are only added to `y`.
- **The CPU keeps float64** and needs no change. Both sides read the same stored float32 tables, so they then agree.

Why nothing simpler works:
- Time alone: about 15 minutes, leaves half the error.
- Rounding the followed train's camera place the same way: GPUs differ in the last bit, which is the whole error here.
- A correction term beside a rounded `d` (`b - ((a + b) - a)`): shader compilers may fold it to zero. The pair has no such expression.
- A second path for long trips only: two paths to keep alike.

**What it can't reach:** a phase that itself runs over about 1,000 km without a stop still rounds the metres moved in it (0.03 m at 1,000 km). That is inside the goal.

## Changes
1. **app/src/map/trainEval.ts, `TRAIN_EVAL_GLSL`**
   - `trainDist`: phase search and time into the phase as above; the range test (`tau`, `lasts`, `eps`) stays as it is. Its `d` is the pair. For the return run take the line's length and the phase's start apart into samples and metres each, then subtract part by part. The clamp to the run's ends and `roundEnd` apply near the ends only.
   - `lineAt` takes the pair: sample index from the whole samples plus whole steps in the metres, fraction from the rest. Clamped at the row's ends as now.
   - One small helper gives a pair's total metres, for comparisons with a row's ends.
2. **app/src/map/terminalBays.ts, `TRAIN_ROW_GLSL`**
   - `trainCentre` returns the pair, replaced only where a clamp binds.
   - `trainRowAt` takes and returns pairs (`d`, `rd`). Comparisons use total metres. Fixed places (`refD`) are pairs without a remainder of the train's.
3. **app/src/map/lineTails.ts, `waysGlsl`**: `wayAt` takes metres past the window's start instead of the two large numbers, so the last way into a far terminal is smooth too. The TypeScript twin stays.
4. **app/src/map/rendererShaders.ts**: `laneAt`, `TRAIN_VS` main (car offset, the chord's two ends, the hidden-level sample, the stretch it is in) and `PROBE_VS` pass pairs on.
5. **app/src/map/profiles.ts**: reword the comment on `PHASE_EPS_S`, which describes the float32 error by trip length.
6. **docs/world.md**, "What follows the anchor": one sentence with the invariant.

No sim change, no new uniform, attribute, buffer or texture.

## Readers, from a search
All of them are GLSL in the four files above; the owner of the pair is `trainDist`.
- `trainDist(`: rendererShaders.ts:840, :1104.
- `lineAt(` (GLSL): rendererShaders.ts:1111 (twice); terminalBays.ts:416, :417, :440, :489, :493.
- `laneAt(`: rendererShaders.ts:887, :909 (twice).
- `trainCentre(`: rendererShaders.ts:863.
- `trainRowAt(` (GLSL): rendererShaders.ts:870, :896, :897, :1109.
- `wayAt(` (GLSL): terminalBays.ts:439, :488.
- Other reads of `d` and `dc` in main: rendererShaders.ts:874, :973.
- Tests that turn the GLSL into JavaScript or look for its text: networkEval.test.ts:92-94, :136, :173, :410, :421, :434, :646; curvedTerminus.test.ts:107, :139-145.
- Unchanged: `u_time - a_trip.y - a_lag >= a_load.y` (rendererShaders.ts:983) only picks which load to show.

## Deletes
None: the single-number distance goes from the shader in this landing, and no second path is left.

## What the player will see
A train followed close up stands still in the middle of the screen however long its trip has run, and its cars keep their gaps. Nothing else changes.

## Not asked for
Nothing.

## Edit time, frame time and derived state
- Edit time: untouched. Derived state: none.
- Per frame: a few additions a vertex, one more per step of the phase search. Texture reads, draws and uploads stay the same for every trip. Count the `texelFetch` calls in `trainDist`, `lineAt`, `laneAt` and `trainRowAt` before and after: equal, or stop.

## Tests and done
- **networkEval.test.ts**: the existing `lineAt`, `trainDist` and `trainRowAt` comparisons go on with pairs. Extend the `trainDist` one with a trip 5 days old and over 5,000 km out, both runs, each named value in the shader text rounded to float32 as it is assigned: it must agree with the CPU within 0.01 m, and the test must fail on master's text.
- **curvedTerminus.test.ts**: the exact call texts it looks for change with the names; list them old and new. No expected position changes.
- **One game run**: `artifacts/trainworld/held-saves/saves/trainsworld-helsinki-day-121.save`, camera on Tallinn (24.804, 59.399) at zoom 18.4 so the draw anchor is near, trips in. Compare `renderer.probe` with `tripAt` for 20 times 13 s apart (scratch script, not in checks/). Master's recorded figure on this save is 0.4358 m at most and 633 of 2,030 over 0.05 m. Done when the most is under 0.05 m, the goal's own number. Also print the length of the line whose trip is oldest, to settle whether four days is right. If its length and timetable disagree, report that as a finding and go on.
- Commands: `npm run test:ts --prefix trainworld/app src/map/networkEval.test.ts`, the same for `src/map/curvedTerminus.test.ts`, `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change fix`.
- **One screenshot** of a followed train at zoom 18 on the same save, for straight cars and the right rail at a terminal.
- Budget row: App logic.
- Changelog: one item, area `track`, `--fix`: "fixed trains shaking when you follow them more than a day into a trip".

## Production files
- `trainworld/app/src/map/trainEval.ts#TRAIN_EVAL_GLSL`
- `trainworld/app/src/map/terminalBays.ts#TRAIN_ROW_GLSL`
- `trainworld/app/src/map/lineTails.ts#waysGlsl`
- `trainworld/app/src/map/rendererShaders.ts#TRAIN_VS#PROBE_VS`
- `trainworld/app/src/map/profiles.ts#PHASE_EPS_S`
- `trainworld/app/src/map/networkEval.test.ts`
- `trainworld/app/src/map/curvedTerminus.test.ts`
- `trainworld/docs/world.md`
- `trainworld/changelog/next.json`

None of these is changed in the open trees t8494b, t8473c, t8498, t8355, t8438, t8405, t8203b, t8531, t8542 or t8543b (looked at 12-31).

## Estimate and builder
About 80 minutes, `logic`. T-6201, which last changed the same shader text and its tests, was far larger (+273 -404 lines); this is about 70 lines. Track rules: none added, none changed. Goals: none further away.

VERDICT: simplest

## From the check (12-31, notes/T-8301-check.md, PASS WITH FIXES)
All its fixes are taken: the builder reads the check's section 6 beside this plan, and where they differ the check wins.
Not urgent: shown only when following a train closely on a trip of days, no player reported it. It is built when a builder is free and nothing players meet is waiting, whole and not the time half alone.
