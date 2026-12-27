# T-7242 plan: the move arrow's hover says why a train can't go further, before the click

Written 12-27 from master (5b739c4fd) by reading; nothing was run. Checked, fixes folded in (T-7242-check.md).
Her yes, 12-20: "fine. i think its probably good for clarity" (a-2026-12-20-5, idea 1).

**Rule:** an arrow above a picked train says how far the train can still go that way, and with no room left it says what stops it, both
from the one limit the click uses.
Exceptions, as today: a step refused sooner by another line's train that can't move aside (`Why::Gap`) is found only by trying the step, so its
reason still comes after the click. A line with exact departures and a circle line have no range: plain hover, a circle's reason after a click, as today.

## True today
- `sim/src/track/move_train.rs#move_room` works out how far the train and those timed with it can go, and the reason at each end: `Room` has
  `lo`, `lo_why`, `hi`, `hi_why`.
- `sim/src/track/wasm/schedule.rs#train_room` sends `[lo, hi, other lines...]` and drops the two reasons.
- `app/src/ui/inspector/TrainMove.tsx#TrainMove`, `tip`: with under half a second of room and no refused click yet, the hover is only
  "1 min later" or "1 min earlier" (`schedule.offsetLater`, `schedule.offsetEarlier`), though it can't go. The reason shows after a click has knocked (`moveLimit`).
- The words for every reason exist: `limitText` in the same file.

## The change (about 45 lines in, 25 out, tests included)
1. `move_train.rs#Room`: `lo_why` and `hi_why` become `pub`. `schedule.rs`: one function `why_parts(why, id) -> (&'static str, Option<u32>, Option<f64>)` out of the `match` in `move_refusal`, which then
   writes its string from it. A list `WHYS: [&str; 8]` in the order of `WHY_LIST` in `app/src/game/trainMove.ts`.
2. `train_room` returns `[lo, hi, lo_why, lo_node, lo_at, hi_why, hi_node, hi_at, other lines...]`: the reason as its place in `WHYS`, `f64::NAN` for
   a stop or time it doesn't name (`roomLimits` reads it as null). Empty as today without a range.
3. `trainMove.ts`: a function `roomLimits(d: Float64Array)` reads that answer into `{ lo, hi, loWhy, hiWhy, lines }`, the two reasons in the shape
   `limitText` takes (`why`, `node`, `at`). `limitText`'s parameter becomes `Pick<MoveLimit, "why" | "node" | "at">`.
4. `TrainMove.tsx`: `tip(dir)` gives, in this order, the reason of a refused click (as today), "Up to {by} later" with room left, else
   `limitText` of that end's reason, else the plain hover.
5. docs/ui-panels.md, the arrows' paragraph ("At a limit the arrow knocks and shakes, and its hover is the reason"): the hover gives the reason as
   soon as no room is left, before a click.
6. `moveLimit` and the refusal's string stay, for `Why::Gap` and typed times.

## Traps
- `tip` already takes steps still on their way (`pending`) off the room. The reason belongs to the end, so it doesn't change with them.
- The reason's line for `Close` is empty when it is the train's own line (`move_refusal` compares with `id`). Keep that in `why_parts`.
- The numbers in `WHYS` and `WHY_LIST` must agree. Put them in the test below by name, so a new reason added on one side fails it.
- `train_room` has one reader in the app (`TrainMove.tsx`) and four asserts in `move_tests.rs`. Rust lands the longer answer together with its
  reader; build the tree's WASM before the typecheck.
- `clockEdits.ts` and `clockQueries.ts` need no edit, and t7964 holds the first.

## Proof
- `move_tests.rs#a_moved_train_reads_its_move_and_a_step_past_its_end_says_why`: `room.len() == 2` becomes 8 (two places); after the last step the
  answer's `hi` is 0 and its reason, stop and time are those `move_refusal` gives for the same train.
- `move_tests.rs#close_refusal_names_partner_line_only_for_other_line`: `room[2..]` becomes `room[8..]`. Both are approved changes of expected
  results: the answer's shape, no limit moves.
- `agent_cargo.py test move`, typecheck, and one game run on player-typical: pick a train in the schedule window, step it later until the arrow has
  no room, close and open the window (so no refused click is remembered), hover the arrow, one picture.

## Player text (all reused, none new or changed)
"Its train has to leave {station} again at {time}", "Its train only gets to {station} at {time}, so it can't leave earlier", "Too close to the
{time}", "Too close to the {time} on {line}", "12 h at most", "Can't move past midnight". Changelog: none, it is a hover only.

## Production files
- `trainworld/sim/src/track/move_train.rs#Room`
- `trainworld/sim/src/track/wasm/schedule.rs#train_room#move_refusal`
- `trainworld/sim/src/track/wasm/move_tests.rs#a_moved_train_reads_its_move_and_a_step_past_its_end_says_why#close_refusal_names_partner_line_only_for_other_line`
- `trainworld/app/src/game/trainMove.ts#MoveLimit#moveLimitOf#WHY_LIST`
- `trainworld/app/src/ui/inspector/TrainMove.tsx#limitText#TrainMove#use`
- `trainworld/docs/ui-panels.md`

**Size:** about 70 lines, 45 minutes. Sonnet: the limit, the reasons and the words all exist, and the plan names every reader.
