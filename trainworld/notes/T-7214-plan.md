# T-7214 plan: a hand-moved train stops where its own waits fit

**Call made mid-build, 12-20 04:11 (orchestrator, to t7214):** Orchestrator: you have run a_moved_local_keeps_its_own_waits three times without a pass. Stop retrying. Report now: what the test expected and got each time (the numbers), what you changed between runs, and your read of whether the code or the test's premise is wrong (for example: does the walk ever reach a departure whose own variant has waits, on this fixture?). Don't change the test's expected result. A diagnosis on another model follows your report.

Written against master 4dab25106. **Lands after T-7213** (notes/T-7213-plan.md), on top of it: both edit
`move_range`. T-7213 adds its `Why::Midnight` cap after rule 2 and before `raw_lo`/`raw_hi`; this plan changes only
rule 1, above that cap, so the midnight limit stays the last word on a moved train's day and comes through unchanged.
The module doc and the docs' Range sentence are edited as T-7213 leaves them. Paths are under `trainworld/sim/src/track/`
unless they start with `trainworld/`. Nothing here was run.

This does what she picked (A, a-2026-12-19-69: "i think A probably better, line frequency probably matters more"), plus
its mirror image on the earlier side (below). No goal in GOALS.md is touched: no refusal of track or stations, and the
limit that stops the move (`Why::Leaves`) already exists. It does not close every way a moved train can still fall
back to average waits: three narrower cases are left, named in "What this leaves".

## Simplest model and invariant
- **Invariant: rule 1 counts each trip's own timetable as it runs now (`Trip::var`), never the slot's plain one.**
  Later: the moved train, on its own waits, still stands `TURN_MIN_S` at the far end before its next departure.
  Earlier: the train that runs it, on its own waits, still stood that long at the first stop.
- Why this is the stored-once model:
  - The variant a trip runs is already stored once, on the trip (`Trip::var`, set in `Service::line_trips` from the
    pattern `retime` left). `Trip::end` already uses it for a moved train (service.rs, the `moved != 0` branch).
  - `move_range` is the one reader that ignores it and reads variant 0. `timing::floor` then checks the trip's own
    variant against the stand the move left and, where it no longer fits, drops the train to the slot's average
    waits: the express is drawn through the local.
  - Reading `me.var` (and `prev.var`) makes the limit and floor's check agree for the waits the train has where it
    runs now. Nothing is derived and repaired.
- **The mirror (no question needed, the only sane reading):** today's earlier side reads the previous trip's variant 0
  too. Moving a train earlier cuts its previous trip's stand, and floor drops that trip in the same way (it counts
  "the move earlier of the departure its train takes next", `train_lost`). The same one-word fix, `prev.var`.
- **It comes for free in three places**, since they go through `move_range`: timed partners (`group` takes the
  tightest range, so an express moving with its local stops where its own waits behind it still fit, rather than
  having them cut); stored moves (`clamp_moves`, raw ends); Reset. (Plan check: `clamp_moves` runs before
  `timing::retime` in load.rs, so right after a pattern or move change, and on first load, `me.var` is still 0 there; the
  tighter limit reaches stored moves only on a later pass. Accepted for this landing; say so in the module doc.)
- **Why nothing simpler works:** checking only in `move_op` would miss partners and stored moves. Letting the end
  stand grow instead is her option B, which she turned down.
- **Track rules: 0 rows added, 0 removed.** A timetable rule; docs/track-rules.md has no timetable rows. The rule
  lives in docs/track-and-service.md "Moved trains".

## Changes
- **move_train.rs `move_range`**, rule 1 only:
  - later: the arrival uses `ls.prof_of(run, me.level, me.var)`, in place of variant 0;
  - earlier: the previous trip's arrival uses `ls.prof_of(prev.run, prev.level, prev.var)`.
  - Module doc: "worked out on the slot's own timetable" becomes "worked out on each trip's own timetable as it runs
    now (`Trip::var`)"; rule 1 adds "on its own waits".
- **trainworld/docs/track-and-service.md** "Moved trains", the Range sentence: "on the slot's own timetable, variant 0"
  becomes "on each trip's own timetable as it runs now (`Trip::var`), so a slow train's waits for faster trains still
  fit" (no claim about `floor`: gaps 1-3 below say where it can still drop; plan check).
- **trainworld/wiki/scheduling.md** "Moving one train": "as far as its train still makes its next departure" becomes
  "as far as its train still makes its next departure with its own waits for faster trains". Then
  `venv/Scripts/python.exe trainworld/tools/wiki_build.py`.
- **trainworld/DECISIONS.md**, the 2026-11-21 (T-3346) entry: "count lines and moved trains keep the averages" becomes
  "count lines keep the averages; a player's move stops where the train's own waits still fit (T-7214)". If T-7192 has
  rewritten that clause first, change only its "moved trains" part.

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `Trip::var` | set: service.rs:1087-1095 (`line_trips`); also service.rs:971 (`var_now`); end of a moved trip: service.rs:1105; floor's check: timing.rs:743-745; read by move_train.rs:119, :127 after this change | `Service::line_trips`, from `retime`'s pattern |
| `LineSvc::prof_of` with variant 0 (the rule this changes) | move_train.rs:119, :127; same rule in the game's own shifts: gap_pass.rs:720, :763 (see "Not asked for"); tests: move_train/tests.rs:79, :462-463, gap_pass_tests.rs:40, :356, :476 (corridor lines with no variants, unchanged) | service.rs `prof_of` |
| `Range` lo/hi/raw | move_train.rs:193 (`group`), :250-267 (`move_op`), :337 (`reset_moves_op`), :393-394 (`clamped`); wasm/schedule.rs:177 (`train_partners`); timing/tests.rs:528, :540; gap_pass_tests.rs:105, :110; wasm/move_tests.rs:247; daily.rs:661; move_train/tests.rs:42, :59-63, :82, :96-108, :266, :355, :408-410, :464-467 | move_train.rs `move_range` |

Tests whose figures can move, since their lines have variants: `a_local_moves_the_express_timed_behind_it`
(move_train/tests.rs, the express partner's own waits now bound the group, asserts `up > 30`) and
`a_local_moved_later_keeps_its_runs_other_timetables` (timing/tests.rs, the walk ends sooner, asserts it moved at all).
The corridor tests have no variants, so their limits are unchanged.

## Deletes
- move_train.rs: the two variant-0 reads in rule 1.
- docs/track-and-service.md: "on the slot's own timetable, variant 0".
- DECISIONS.md: "moved trains keep the averages".
- No code path, switch or probe goes.

## What the player will see
In the schedule window, moving a slow train that waits at passing stations for faster trains now stops a little
sooner, where its waits still fit before its next departure. The express keeps passing it, where before it was drawn
running through it. The same holds moving a train earlier, when the train that runs it waits for faster trains on its
trip before, and for an express that moves with a local it is timed behind. The arrow knocks there with the hover
already in the game ("Its train has to leave {station} again at {time}"). Nothing else changes.

## Player text
- No new or changed in-game string. The limit's hover is `trainMove.leaves` (or `trainMove.arrives` earlier), reused.
- Changelog, one raw item (area schedule, `--fix`): "Moving a slow train by hand now stops where its waits for faster
  trains still fit, so the express keeps passing it."

## What this leaves (gaps, for the orchestrator to judge; not built here)
1. **Waits are worked out where the train runs.** A step that brings the local to a different express (the catch moves
   to an earlier passing station) can lengthen its waits past the limit just counted. In 1 min steps this needs that
   jump inside the last step; a 10 min step or a typed time makes it likelier.
2. **floor counts no stand a move gives.** It credits neither a train's own move earlier nor its next departure moved
   later (`train_lost` counts losses only), while rule 1 counts the real times. A train moved into stand gained that way
   can still drop. The root fix is one fit test on the real stand, shared by floor and rule 1. That changes `retime`
   and trips on lines with moved trains, so it is its own task (I'd file it under T-7214's line if one of these shows).
3. **A train already on average waits reads variant 0**, so its limit is the plain one again. An old save with a local
   moved too far keeps running average waits until it is moved back a step.

## Not asked for
- The game's own shifts (the 90 s gap and Space trains evenly) size their room on the plain timetable too
  (gap_pass.rs, the `room` of each train's model). Should they count the train's own waits as well? That changes
  trips on lines with passing stations, so it would be its own task. It fits T-7212.

## Edit time
No whole-world scan, cache skip or whole-save work. Two profile lookups change variant; the cost is the same.

## Derived state
None. `Trip::var` is `retime`'s, read on each call.

## Production files
- trainworld/sim/src/track/move_train.rs#move_range
- trainworld/sim/src/track/move_train/tests.rs#a_moved_local_keeps_its_own_waits
- trainworld/docs/track-and-service.md, trainworld/wiki/scheduling.md (and wiki/read/ by wiki_build.py), trainworld/DECISIONS.md
- Shared with T-7213 (lands first): wiki/scheduling.md "Moving one train" (and wiki/read/scheduling.md) and
  move_train/tests.rs (both append tests); rebase on T-7213 before editing them.

## Tests and done
Fixture: the setup of `a_local_moved_later_keeps_its_runs_other_timetables` (timing/tests.rs): `shinkansen()`, headways
30/10 and 20/10, `set_passing(&n[1..6])`, reference day `DAY_REF`. Pick as it does: a run 0 local with `var > 0`.
- `a_moved_local_keeps_its_own_waits`
  - Walk it later in 60 s steps (the game's arrow) with `move_op` until refused. The refusal is `Why::Leaves`.
  - At the end: the moved trip still runs a variant above 0, and its `end` is no later than its `next`.
  - Walk a second local earlier in 60 s steps the same way: the trip whose `next` is its draw still runs a variant
    above 0 if it ran one before. Skip this half, saying so, if no picked train has a previous trip with a variant.
  - Before the change, the later walk must end on variant 0 for at least one of the two headway pairs. Check that
    first in the same run and print it. If it never does, the fixture doesn't show the bug: stop and report the
    pairs tried.
  - If the later walk ends on variant 0 after the change, that is gap 1 or 2: stop and report, per step, the total,
    the trip's variant and the room rule 1 counted. Don't change the step size or the fixture to make it pass.
- Existing tests pass unchanged. Their expected results are the stop rule: if one fails, stop and report it.
- Done:
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
  - `node trainworld/checks/gates.mjs --change fix`
- Budget row "Trip figures, sim": Rust tests only, no benchmarks, no app check (no app file changes). The NYC figure
  run can be skipped: a stored move that `floor` kept on its own variant already fits within a second of the new
  limit. held-saves.mjs is not needed (no route or load change).

## Overlap
- T-7213: same function, lands first (above).
- T-7211 (room on the hover) reads `Range` hi/lo and gets the tighter limit for free.
- T-7212 (Space trains evenly) is where the "Not asked for" item fits.
- T-7192 rewrites the same DECISIONS.md clause: a one-line textual conflict.

## Estimate
- About 45-60 min of one agent: two words of sim, one test of about 50 lines, three doc lines. The task's 20-30 min is
  low for a sim landing with a new test: the last two small sim fixes took 60 min (T-7210, +13/-7, launches.jsonl:1782
  to its landing) and 43 min (T-7195, +12/-7, launches.jsonl:1789).
- Builder: Gemini Neon.

VERDICT: simplest (for one landing; the fuller fix, one fit test shared by floor and rule 1, is bigger, gap 2)
