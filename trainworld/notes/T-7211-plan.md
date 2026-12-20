# T-7211 plan: the move arrows' hover shows the room left

**Call made mid-build, 12-20 07:34 (orchestrator, to t7211):** Reviews of your T-7211 tree: code review PASS (artifacts/trainworld/review/t7211-code-review.md). Visual review FAIL (artifacts/trainworld/review/t7211-visual.md): the new hover line writes "Up to 15s later" right above the existing "Shift-click for 15 s, Ctrl-click for 10 min", so one tag spells the duration two ways. Write the new line's {by} the way trainworld/docs/text-style.md says durations are written, matching the Shift-click line ("Up to 15 s later", "Up to 45 s earlier"); change only the hover's formatting, not other strings that share offsetSize. The review's second point (hide the shortcut line when room is small) is out of scope: leave it. Then typecheck, one screenshot of the fixed tag (both directions if you can) to scratch/t7211/, the gates, and report with Fate.

Written against master 4dab25106 (T-7151 landed as a4676e7bf). Paths are under `trainworld/sim/src/track/` unless they
start with `trainworld/`. Nothing here was run. This does what she asked (a-2026-12-19-49 a: the move arrows' hover
shows the room left, "up to 3 h 10 min later"). No goal in GOALS.md is touched: no new refusal, nothing undone.

## Simplest model and invariant
- **Invariant: the room the hover names is the step limit `move_op` enforces, read from one function.** "How far a step
  can go each way" (the tightest range of the train and the trains timed with it) is worked out in one place,
  `TrackWorld::move_room`, which `move_op` clamps to and the hover reads.
- Today that limit exists only inside `move_op` (its loop over `group`), and `train_partners` calls `move_range` and
  `group` a second time just for the names. So the hover can't know the room without a second copy of the loop.
- One read for the picked train replaces `train_partners`: `train_room` returns the room both ways and the timed lines.
  The value's hover (timed lines) and the arrows' hover (room) come from the same answer, with no extra query.
- Why nothing simpler works:
  - Reading `move_range` alone would show the train's own room, too wide whenever a timed partner binds first
    (`a_local_moves_the_express_timed_behind_it` stops at the express's limit).
  - Working the room out in the app from refusals would need a step to find it.
- **What the room can't promise**: `Why::Gap` (another line's train under 90 s that can't move aside) is found only by
  trying a step (`gap_clash` runs the pass with the step made). Running it per hover would be a gap pass per render. So
  the room is an upper bound and the text says "Up to". At the limit the knock and its reason work as today.
- The room is sent relative to where the train is now (seconds more each way), because the app's `moved` (from
  `line_trips`) includes the game's own moves and `Range::now` doesn't. The app takes off the steps still in flight.
- Track rules: none touched. 0 rows added, 0 removed.

## Places that change
- **move_train.rs**
  - New `pub struct Room`: `group` (the train first, then those timed with it, each with its `Range`), and `lo`,
    `lo_why`, `hi`, `hi_why`: the furthest each way, in seconds more than it is moved now. Doc line: a step can still
    be refused sooner by `Why::Gap`.
  - New `Room::partner_lines()`: the group's lines after the first, sorted and deduped (the body of today's `partner_lines`).
  - New `TrackWorld::move_room(line, run, dep) -> Result<Room, Refused>`: `move_range`, then `group`, then the
    tightest-of-group loop that `move_op` has now.
  - `move_op`: the non-daily path calls `move_room` and reads `group`, `lo`, `hi` and the whys from it. Behaviour
    unchanged (the same loop, moved).
  - `partner_lines` (the `TrackWorld` method) goes; its one other reader uses `Room::partner_lines`.
- **wasm/schedule.rs**
  - `train_partners` becomes `train_room(id, run, dep) -> Vec<f64>`: empty when `move_room` refuses (an exact line, a
    circle, no such train); else `[lo, hi, partner line numbers...]`, partners filtered of `id`, sorted, deduped as now.
  - Its doc says lo is negative or 0, hi positive or 0, both seconds from where the train is now.
- **app/src/workers/protocolEdits.ts** (`ToClock` query union): `trainPartners` becomes `trainRoom`, same fields.
- **app/src/workers/clockQueries.ts** `QUERY_HANDLERS`: `trainRoom` calls `train_room`.
- **app/src/ui/inspector/TrainMove.tsx** `TrainMove`:
  - One `useClockQuery({ what: "trainRoom", ... })` with today's deps replaces the `trainPartners` one. Its answer's
    first two numbers are the room, the rest the timed lines (`names` as today).
  - Steps in flight: `pending = now - moved`. Room later = `hi - pending`, earlier = `pending - lo`.
  - `tipUp`: the limit's reason when at one (as now); else, with an answer and room later of at least 0.5 s,
    `trainMove.roomLater` with `by: offsetSize(room)`; else `schedule.offsetLater` as now. `tipDown` the same way.
  - Exact lines get no answer, so they keep "1 min later". The Stepper's Shift/Ctrl line stays under it.
- **app/src/i18n/messages/en.json, context.json**: two new keys (below). Other languages come in the translation batch.
- **trainworld/docs/ui-panels.md** "Moving a train":
  - "the arrows' hovers are the Offset column's, "1 min later"" becomes "the arrows' hovers say how far it can still
    go, "Up to 3h 10min later" (`move_room`: the tightest range of the train and those timed with it; another line's
    train can stop it sooner; "1 min later" on an exact line)".
  - In the same paragraph's limit list, "Its train gets to {station} at {time}" (stale since T-7151) becomes the
    string in the game, "Its train only gets to {station} at {time}, so it can't leave earlier".
- **trainworld/docs/track-and-service.md** "Moved trains", Timed partners sentence: "the range the tightest of the
  group's" gains "(`move_room`, which the arrows' hover reads)".

Stop rules: the existing move_train, gap_pass and wasm/move_tests tests pass unchanged. `move_op`'s results must be the
same to the bit; if any test's expected value moves, stop and report it.

## Readers, from a search
| Thing | Readers (file:line) | Owner after |
|---|---|---|
| tightest-of-group loop | move_train.rs:254-268 (`move_op`) | move_train.rs `move_room` |
| `group` | move_train.rs:202 (`partner_lines`), :254 (`move_op`) | `move_room` |
| `partner_lines` | move_train.rs:201 (def); wasm/schedule.rs:178; wasm/move_tests.rs:247 | `Room::partner_lines` |
| `train_partners` / `trainPartners` | wasm/schedule.rs:176; app/src/workers/clockQueries.ts:75; app/src/workers/protocolEdits.ts:598; app/src/ui/inspector/TrainMove.tsx:136 | `train_room` / `trainRoom` |
| `schedule.offsetEarlier` / `offsetLater` | TrainMove.tsx:148 (stays as the fallback); schedule.tsx:567-568 (row offsets, unchanged); en.json:2095-2096; context.json:2083-2084 | unchanged |
| `move_op` | wasm/schedule.rs:137, :195; move_train.rs:339; tests (move_train/tests.rs, gap_pass_tests.rs, timing/tests.rs:532, wasm/move_tests.rs, moves_tests.rs:165, boarding/tests.rs:1867) | signature unchanged |
| docs text | docs/ui-panels.md:1645, :1650 | docs |

## Deletes
- move_train.rs: the `TrackWorld::partner_lines` method, and `move_op`'s own copy of the group loop (moved into `move_room`).
- wasm/schedule.rs `train_partners`, and the `trainPartners` query (type and handler).
- docs/ui-panels.md: "the arrows' hovers are the Offset column's" and the stale "Its train gets to" string.
- No switches, probes or scripts.

## What the player will see
In a rail line's schedule window, the arrows over a picked train's column now say how far it can still move: "Up to 3h
10min later", "Up to 1min 40s earlier". The number goes down as they step. At the limit the arrow knocks and names the
reason, as now. Another line's train 90 s away can still stop it a little before the number. On a line in Exact mode
the arrows still say "1 min later".

## Player text (old -> new, exactly as shown)
- Arrow later, not at a limit: "1 min later" (`schedule.offsetLater`) -> "Up to {by} later" (new `trainMove.roomLater`),
  e.g. "Up to 3h 10min later". `{by}` is the game's offset format (`offsetSize`), as on the stepper's value.
- Arrow earlier, not at a limit: "1 min earlier" (`schedule.offsetEarlier`) -> "Up to {by} earlier" (new
  `trainMove.roomEarlier`).
- Exact-mode lines, and a train with no room that way: "1 min later" / "1 min earlier", reused unchanged.
- context.json: "Hover on the arrow moving a picked train later (earlier) in the timetable: the most it can still move
  that way, as a duration like 3h 10min. Another line's train can stop it sooner, hence 'up to'."
- No changelog item: the change is only a hover.

## Not asked for
- When there is no room left one way, show the reason straight away (the range already knows it: `hi_why`), so the
  hover says "Its train has to leave Union Sq again at 7:38" before the click instead of after the knock? Idea only.

## Edit time
No whole-world scan, cache skip or per-edit work. `train_room` does what `train_partners` did (`move_range` and
`group`) plus a loop over the group, once per world version while a train is picked.

## Derived state
None. The room is worked out from the stored moves and ranges on each read.

## Production files
- trainworld/sim/src/track/move_train.rs#Room#move_room#move_op#partner_lines
- trainworld/sim/src/track/wasm/schedule.rs#train_partners#train_room
- trainworld/sim/src/track/wasm/move_tests.rs#close_refusal_names_partner_line_only_for_other_line#a_moved_train_reads_its_move_and_a_step_past_its_end_says_why
- trainworld/app/src/workers/protocolEdits.ts#ToClock
- trainworld/app/src/workers/clockQueries.ts#QUERY_HANDLERS
- trainworld/app/src/ui/inspector/TrainMove.tsx#TrainMove
- trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json
- trainworld/docs/ui-panels.md, trainworld/docs/track-and-service.md

## Tests and done
Fixtures are the two wasm/move_tests.rs tests named above (`corridor(3)` count line; `shinkansen()` local and express).
- In `a_moved_train_reads_its_move_and_a_step_past_its_end_says_why`: before the first step, `train_room(c, 0, t[4])`
  is `[-120, 120]` within 1 s with no lines after. After the first +60 s step it is `[-180, 60]` within 1 s.
- In `close_refusal_names_partner_line_only_for_other_line`, after the setup move and before the walk: `train_room`'s
  hi equals the walk's refused `limit` minus the local's moved seconds before the walk, within 0.5 s, and its lines
  hold `express`. That shows the room is the group's (the express's neighbour binds), not the local's own. The
  `partner_lines` call at :247 reads `move_room(...).unwrap().partner_lines()`.
- If the walk ends on `Gap` rather than `Close` in either fixture, stop and report: the room is an upper bound there.
- Done:
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `npm run check --prefix trainworld/app`
  - `node trainworld/checks/i18n.mjs`
  - `node trainworld/checks/gates.mjs --change feature`
- Budget row "UI, text, CSS" plus Rust tests: one screenshot of the hover on a picked train (`play.mjs`), no
  benchmarks, no figure diff (no trip changes).

## Overlap with T-7213 and T-7214
- Shared files, different functions: move_train.rs (T-7213 `Why`, `move_range`; T-7214 `move_range`; this `move_op`,
  new `Room`/`move_room`), wasm/schedule.rs (T-7213 `move_refusal`; this `train_partners` next to it),
  TrainMove.tsx (T-7213 `limitText`; this `TrainMove`), en.json and context.json (different keys),
  docs/ui-panels.md (the same "Moving a train" paragraph: T-7213 edits the limit list a few lines below).
- **Land T-7213 first**, then launch this on top: the ui-panels paragraph and the schedule.rs neighbours rebase
  cleanly that way, and the room gets T-7213's midnight limit for free. T-7214 shares no function with this and can
  run beside it.

## Estimate and builder
- About 50-65 min of one agent: a moved loop and a new read in sim, one query, one component, two strings, two doc
  lines, assertions in two tests, one screenshot. T-7151 (same files, bigger) took 79 min launch to landing
  (launches.jsonl:1750, landings.jsonl:1248); recent Astra app tasks ran 22-50 min (agent-tokens.jsonl, T-6953, T-6899).
- Builder: **Astra** (app and sim together).

VERDICT: simplest
