# Plan: a train reversing partway stands on its platform

Track lead, 2027-01-01, third version, read from master. No task id yet: rename to `T-####-plan.md` when it is filed. Nothing was built or run.
The first two versions changed what a run's offsets mean (extra legs, then a gap at the turn). Their checks found nine and then seven places that add up those offsets, the app's own sums among them. This one leaves offsets alone; its check passed with fixes, which are in.

**Report:** Qiufen, Discord 01-01, picture 1 (`artifacts/trainworld/feedback/discord/bug-reports/1588716898638372864-1-bug1.png`): at a station where a line reverses partway
the train's front stops at the platform's middle. Half the train stands outside the station.

## Cause

`build_run` (`sim/src/track/service/build.rs`) stands a turning train's middle `train_len / 2` short of the station's node, since a car drawn at an offset past the node lies on the way out, folded back over
the train. A line's end has the same problem and solves it: the train stands with its middle at the stop, and the map draws the cars past the end on the platform track beyond (`push_walk` in `wasm/runrows.rs`,
`rowWays` in `lineTails.ts`, `trainRowAt` and its shader twin). Partway never got that.

## The rule

**A train reversing at a stop stands with its middle at the stop, as at a line's end, as far as built platform track goes on past it.**
Track rules: 0 added, 0 removed. R40 (a stand point lies on its platform's track) becomes true of the whole train here. Goals: none less true.

## The model

**A car on the other side of a turn from its train's middle is drawn on the track past the turn, as far along it as it is from the turn.** One sentence covers a train coming in (its front half) and going out
(its rear half). A middle exactly at the turn counts as coming in, so one half is out there, never both.
- Offsets, `segs`, `nodes`, lengths, fares, line length and sections don't change. Only where the train stands, and where those cars are drawn.

## Changes

1. Sim, `build_run`, at a stop with `turn` and more than one way on: `d = (train_len / 2 - past).max(0)`, then `min(room(at))` as today. `stop_s = at - d`, `jump = 2 d` stay: with enough `past` they are the stop itself
   and 0. A dead end (`ports == 1`) keeps its own line.
   **`past` is the length of the very walk the cars are drawn on**, from one function that both the stand and the walk row call: along the arriving train's own track from the stop (a station in the middle of a piece or at a node,
   as `end_walk` does), at most half the platform, and on a built line only up to the first planned track. So a train longer than the platform stands a little short, a track that ends under the station gives less,
   and a planned line previews its whole platform. **Not `built_past`**: it answers None for stations at a node, and looks at all the station's tracks together.
   `end_short` stays as it is; whether it has the same faults at a line's end is a question for the report.
2. WASM, `runrows.rs`: for each partway stop reversal, a walk row like an end's: run, offset of the turn, length (0 where `past` is 0), points from that same walk. Append to the walks with an end code of its own (2), not a new section.
3. App, `lineTails.ts` `rowWays`: a third slot for each run in a line's header (`WAY_HDR` 5 to 7), for its turns. Store these points from the row's first sample, not from the turn: a point in the middle of a row
   would need the row's bends too. Keep entries of length 0 (today a walk of under 2 points is dropped).
4. App, `trainRowAt` in `terminalBays.ts` and its shader twin: both get the offset of the train's middle beside the car's. If a turn of the run lies between the middle and the car, use its walk at `|car - turn|`.
   Their callers are `networkEval.ts` 259 (through `pointAt` and `tripAt`'s `point`), `rendererShaders.ts` 878 and 1116, `curvedTerminus.test.ts`. Keep the one call each to `lineAt` and `wayAt` (Windows' shader compiler).
5. **After T-8234** (`T-8234-plan.md`, change 2): the guard knows a turn's stand by its jump, and that can now be 0. A turn's stand is then one with a jump **or** standing at a turn row's offset. The jump stays needed for turns
   at a track end (no stop, no row) and for stands short of the stop.
6. `stands_by` (`wasm/polylines.rs` 1408-1423): with `stop_s` at the node itself it would take the entry the train leaves on. At a turn it takes the one it came in on, as today, so stop marks don't move or flip.
## Readers to go through

| Thing | Readers |
|---|---|
| `jump`, `stop_s` at a turn | `capacity/sections.rs` 238, `service/build.rs` 306-365, 432, `service.rs` 150, 549, `wasm/service.rs` 1129, `wasm/polylines.rs` 1423 (which entry the stop's mark is on when `stop_s` is the node itself) |
| walks | `runrows.rs`, the row decoder in `runRows.ts`, `networkLines.ts` 717, `rowWays`, `trainRowAt` and twin |
| half a train each side of its middle | `trainGuard.ts`: how it treats a train standing past a line's end. Do the same here; if it does nothing there, leave it and say so |
| a train's place for clicks, the hover, the camera, what box holds it | whatever calls `trainRowAt` or `trainBounds` |

## Figures

The train rolls half its length further into the station and back, about 10 s a round trip. Nothing at lines without such a stop.
**Count first**, a throwaway Rust test that loads the typical and the big save (`checks/player-saves.json`) as `mend_tests.rs` does, through `agent_cargo.py test`: lines with a stop reversal partway, and how many then
change trains or trips. Give it in the report.

## Edit time, derived state

One short walk for each such stop, when its rows are made. `past` depends on track beyond the run, so the run and its rows must be made again when that track changes. Line ends have the same need:
`lines_touched` (`world/history.rs`) asks `lines_ending_over(anchors_covering(moved))`. Lines reversing partway at such a station join that question, in that one function. It knows only stations in the middle of a piece: stations at the ends of moved pieces have to be in it too. Show that Construct of planned track past the
stop, and its removal, move the stand.
None kept in a store.

## Deletes

The rule in `build_run`'s comment that a turning train stands half a train short of a through station's node; nothing else: the walk function replaces `end_walk`'s body, not beside it.

## What the player will see

A train reversing at a station partway stands fully in the station, centred on its platform.

## Not asked for

Nothing. Qiufen also wrote that only one platform is used there. That is today's rule (a partway turn uses the platform it arrives on) and stays.

## Tests

- `a_line_reversing_at_a_mid_stop_runs` (`sim/src/track/tests.rs`): **the one expected result that changes**: the stand is at T, x 0 and jump 0, was x `train_len / 2` and jump `train_len`. Its dead end twin stays as it is.
- Same test: planned track past T gives today's stand, and its Construct the new one.
- `networkEval.test.ts`: a run that turns at T, the middle 50 m before T, at T and 50 m after: every car lies on the track, none at another's place, on a straight and on a curve, and the shader probe agrees with the CPU twin as its other cases do. Cites the heading in `docs/track-and-service.md` that says where trains stand.
- `agent_cargo.py test --full`; typecheck; `edit-work.mjs` typical, then big.
- One screenshot of a train standing at a partway reversal on a through station laid in the game, of Qiufen's shape (single track, a station, trains back out the way they came). On master the front is at the middle. If it
  doesn't show in 2 runs, stop and report the shape you need.

Changelog (`tools/changelog.py add --area track --fix`): "trains turning back partway along a line stop fully inside the station".

## Production files

- `trainworld/sim/src/track/service/build.rs#build_run#end_short`
- `trainworld/sim/src/track/wasm/runrows.rs`
- `trainworld/sim/src/track/wasm/polylines.rs#end_walk`
- `trainworld/sim/src/track/world/history.rs#lines_touched`
- `trainworld/sim/src/track/tests.rs#a_line_reversing_at_a_mid_stop_runs`
- `trainworld/app/src/map/lineTails.ts#rowWays`
- `trainworld/app/src/map/terminalBays.ts#trainRowAt#TRAIN_ROW_GLSL`
- `trainworld/app/src/map/runRows.ts`
- `trainworld/app/src/map/networkLines.ts`
- `trainworld/app/src/map/networkEval.ts`
- `trainworld/app/src/map/rendererShaders.ts`
- `trainworld/app/src/map/trainGuard.ts#update`
- `trainworld/app/src/map/networkEval.test.ts`
- `trainworld/app/src/map/curvedTerminus.test.ts`
- `trainworld/docs/track-and-service.md`
- `trainworld/changelog/next.json`

Estimate: 180 minutes to landed (sim, rows and shader together). Builder: Opus. After T-8234.

VERDICT: simplest
