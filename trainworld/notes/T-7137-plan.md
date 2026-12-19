# T-7137 plan: fewer minutes between trains never means fewer trains

**Call made mid-build, 12-19 10:40 (orchestrator, to t7137):** Review findings: artifacts/trainworld/claude-reviews/t7137-code.md; fix them, run your full tests (agent_cargo.py test --full, since this moves capacity) and report. Mid-build calls on its two PLAN CHANGEs, from her 12-19 words 'we should never have train count go down when headway goes down': (1) a headway at the limit runs as typed with no red row: rowLimit's full applies only to hand-set rows (h === null) or a refused raise, in LevelCells and WeekendCells alike, and a test asserts the cap sits above the count at the limit. (2) trim_auto becomes monotone: trim to min(n, the whole trains that fit plus the part train), so the doc line 'A shorter headway never gives fewer trains' holds below the limit too; add a fine-stepped test (every second from the limit down 60 s) on four_minute_line and the balloon. Also fix finding 3's two test faults and finding 4's stale comment; leave finding 5 (rest_fleet fold) as a note in your report. Ask before changing any other test's expected result.

Planner d7137, 2026-12-19, against master a4dbddad8. Rewritten after Neon's check (notes/T-7137-check.md), which I
checked claim by claim and found right. Cause and figures: notes/T-7137-diagnosis.md. Nothing here was run.
Folded the plan check's four fixes, 12-19.

**Differs from an earlier call of hers.** DECISIONS.md (2026-11-06, T-2607): a headway at the track's limit is "clamped at the
track's limit (a typed 4:00 runs 4:07, no alert)". On Line 5 that clamp turned 8 min into 11.6 min. Her 12-19 words ("we
should never have train count go down when headway goes down") replace it: a headway at the limit runs as typed, with no alert.
Every goal holds. Nothing here adds a refusal, rollback or undo (GOALS.md Track 4 and 9 untouched).

## Simplest model and invariant
- **Invariant:** a headway line's trains are `each x ceil(trip / each / (h x slack))`, with `h` raised to the vehicle floor and
  nothing else. That never gives fewer trains for a shorter headway, by formula. It holds in every period, on weekdays and
  weekends, in the sim and the panel.
- **Model: delete the limit clamp** (`clamp_auto`, T-679).
  - **A clamp that rounds up would never act.** It binds only when `3600/h <= most x AUTO_SLACK`. Then `t/(h x AUTO_SLACK) <=
    most x t/3600`, so the count is already at or under the clamp's own value. That holds everywhere `slack` is `AUTO_SLACK`:
    `autoTrainsFor`, `weekend_counts_in`, and every untimed line in `auto_counts`.
  - **Timed lines (`slack` 1.0, T-5039)** may take one train more without the clamp, but only within 0.5% under the limit. Even
    then, the share held back is `running_trains` (`n.min(trip/h)`) minus `line_tph x trip/3600`, at most `0.005 x trip/limit`.
    That is well under one train, so no train is marked held (T-2935), and `trim_auto` drops only whole held trains.
  - My first plan said a whole extra train would wait. That was wrong.
- **Nothing simpler:** this deletes the rule, and with it the only reason for the shared track-limits cache (see Deletes).
- **Track rules:** this is timetables. docs/track-rules.md gets no rows added or removed.

## One copy of the rule
- **The panel keeps its TS copy, without a new module or a shared case table.**
- Asking the sim is not worth it:
  - the track WASM runs only in the clock worker;
  - the panel needs counts at once, for the pending preview, the +/- tips, the cash check before a headway edit is sent, and the
    weekend count it sends with a weekend headway.
- After the deletion both copies are one line on things already shared or already mirrored:
  - `MAX_VEHICLES` is shared through `maxVehicles.json`;
  - `headwayFloor` already mirrors the sim's floor;
  - loop halving and `AUTO_SLACK` stay mirrored, as they are today.
- A table to guard four lines costs more than it saves. Named here as an existing copy for the code health review.

## Changes
- **sim/src/track/world/settle.rs**
  - `fleet_for` loses `most_tph` and the `clamp_auto` call.
  - `clamp_auto` goes.
  - `auto_counts`: its `line_limits` call goes (it only fed `fleet_for`).
  - `weekend_counts_in` and `weekend_own_in`: they lose their `most` parameter and the `weekend_limits(true)` call.
  - With `most` gone, `weekend_counts_in` and `weekend_own_in` duplicate `weekend_places` and `weekend_own`: fold them in (the
    same fold as `cars_needed_with` and `line_weekend_in` below). `weekend_places` keeps its name and callers.
  - `weekend_limits` stays: `line_row_limits_rest` still reads it.
  - Doc comments on `fleet_for` and `auto_counts` say the count is the headway's, with no clamp.
- **sim/src/track/world.rs:** the re-export drops `clamp_auto`.
- **sim/src/track/service/lattice.rs** `lattice`: its `fleet_for` call drops the `f64::INFINITY` argument.
- **Track-limits sharing that only fed `weekend_counts_in` (T-4149, T-4299), all removed:**
  - wasm/schedule.rs: the `Limits` type; `line_weekend_in` and `line_row_weekend_in` fold back into `line_weekend` and
    `line_row_weekend`; `line_weekends` stops taking and putting limits.
  - wasm/lines.rs: the `Limits` re-export.
  - wasm/kept.rs: `Kept.limits`, `take_limits`, `put_limits`; `fleets_and_running` calls `cars_needed`.
  - wasm/money.rs: `cars_needed_with` folds into `cars_needed`.
  - wasm/touched.rs: the `most` parameter of `line_stamp`, `stamped` and `live_stamp`.
  - wasm/snapshot.rs: the take/put around `stamped`.
  - wasm.rs: the `cars_needed_with` import.
  - If this cleanup outgrows the run, land the fix with these parameters still in place, and file the cleanup as its own task.
- **sim/src/track/wasm/tests/fleet_tests.rs**
  - `clamp_auto_binds_only_at_the_limit` goes. Its at-limit rows (lines 30, 31 and 40: 8 -> 9, 8 -> 9, 1 -> 2) become asserts on
    `fleet_for` in the new test below.
  - `auto_trains_never_pass_the_vehicle_cap` line 22: compare `fleet_for` at the 2 s floor without a limit.
  - **New `fleet_never_drops_as_headway_shortens` (the invariant step).** Over round trips of 300-6000 s, each 1 and 2, and
    both slacks, `fleet_for` never rises as the headway rises from 1 s to 14400 s. Include her Line 5 rush:
    2795.17 s, 480 s, each 2 gives 6.
  - **`a_headway_at_the_track_limit_holds_no_train_out` (four_minute_line).**
    - "clamped at the limit" becomes `up`.
    - The real headway is the typed 240 s.
    - No whole train is held: the `line_held` wait is under 1.
    - The row is not red by the panel's rule: headway x `AUTO_SLACK` is not under the limit.
  - **New scene test on `balloon_fixture` (track/tests.rs, a two-way balloon like hers).**
    - Read its limit from `line_held` and step every row's headway down through it.
    - Settled trains per slot never fall: on weekdays (`svc.lines[l].trains`), and with a 100% weekend share (`weekend_places`).
- **sim/src/track/wasm/t1071_tests.rs** `t3521_a_headway_weekend_rounds_down_to_a_minute`: the expected weekend count becomes
  `auto_trains(trip, 240)` capped at the weekday count, and the test's `line_limits` line goes.
- **app/src/game/world.ts**
  - `autoTrainsFor` loses `limitS` and its clamp lines.
  - `restHeadwayStep`, `stepRowWeekendHeadway` and `typeRowWeekendHeadway` lose the `limitS` they only passed on.
  - `headwayOfTrains` (467) passes `0` and `rowHeadwayTrains` (569) passes `lim[i]` as `limitS`: drop those arguments.
  - `rowHeadwayTrains` keeps its limit read: its "under the limit, the worker decides" check stays.
- **app/src/ui/inspector/schedule.tsx** `LevelCells` and `WeekendCells`: the calls drop `lim`, and the `const lim = limit?.s ?? 0;`
  lines (146, 229) go, now unused. The red rule in `rowLimit` stays.
- **docs/track-and-service.md:** the "At the track's limit the count is clamped (T-679, `clamp_auto`)" paragraph becomes: a
  headway line takes the trains its headway needs, whatever the limit. Past the limit, trains wait at the ends and the panel warns.
  A shorter headway never gives fewer trains (T-7137).
- **docs/ui-inspectors.md:** drop the stale clause about a muted "runs at" headway ("8 trains run every 4m07s", line 384).
  schedule.tsx no longer has it; only the red row's `schedule.limitWait` hover is left. Lines 378-379 also lose "with the
  level's limit" and "and the muted running headway waits for the edit".
- **DECISIONS.md:** rewrite the 2026-11-06 T-2607 line in place: the typed headway runs at the limit, no alert (her 12-19).
- **Changelog:** one item, area timetables, `--fix`. Draft: "A headway set at the track's limit no longer runs fewer trains than a
  longer one."

## Readers, from a search (`git grep` at a4dbddad8)
- **`clamp_auto`:** settle.rs:214, world.rs:40; tests t1071_tests.rs:191, fleet_tests.rs:16-47.
- **`fleet_for`:** settle.rs:220 (`auto_trains`), :656 (`auto_counts`), :746 (`weekend_counts_in`); lattice.rs:559; fleet_tests.rs:19-22.
- **`weekend_counts_in` / `weekend_own_in`:** settle.rs:705, :777, :787; wasm/schedule.rs:16, :25; wasm/money.rs:609.
- **`Limits` and the take/put pair:**
  - wasm/schedule.rs:8, :484, :492;
  - wasm/lines.rs:10;
  - wasm/kept.rs:19, :154, :969-971, :982-991;
  - wasm/money.rs:605;
  - wasm/touched.rs:101, :116, :118, :166, :224;
  - wasm/snapshot.rs:107-109.
- **`weekend_limits` (stays):** settle.rs:745 (goes), wasm/service.rs:541, :543, tram_tests.rs:299, :302.
- **`autoTrainsFor`:** world.ts:292, :467, :569, :733; schedule.tsx:152, :201, :202.
- **`limitS` and `lim` passed on:** world.ts:284, :722, :724, :730; schedule.tsx:229-247.
- **`AUTO_SLACK` (value unchanged):** overtake.rs:17, :291; settle.rs:200, :655; world.ts:444, :568; schedule.tsx:30, :135.
- **Owner:** `fleet_for` in settle.rs. `autoTrainsFor` is its named mirror.

## Deletes
- `clamp_auto`, its test, and `fleet_for`'s `most_tph`.
- The clamp lines and `limitS` in `autoTrainsFor`.
- The track-limits sharing for weekend counts: `Limits`, `Kept.limits`, `take_limits`/`put_limits`, `cars_needed_with`,
  `line_weekend_in`, `line_row_weekend_in`, and the `most` parameters through touched.rs.
- One `line_limits` pass per `auto_counts` round, and one `weekend_limits` pass per model state's weekend reads.

## What the player will see
- **Line 5 in her North America save:** rush shows 6 trams at 8 min and runs every 8 min. Today it shows 4 and runs every 11.6.
- **Any headway line:** a shorter headway never shows or runs fewer trains, on weekdays or weekends. The +/- tips and the pending
  count agree with what lands.
- **At the limit:** the row is not red and runs what is typed. Under it by more than 0.5% the row is red with the same hover as
  today, and the trains past the limit wait at the ends.
- More trams at the limit cost what trams cost; the cash check counts them before sending.
- No new player text.

## Not asked for
- **A lasso counts as a two-way loop, so its trams come in twos.** `LineService::paired()` takes any loop run both ways. But on her
  Line 5 both directions turn back at Hanlikoy, so each tram does one direction and then the other, and no halving is needed. A
  player sees, and pays for:
  - 6 trams at 11 min where 5 would keep the headway;
  - 4 at 18 min where 3 would.

  Should a loop whose runs turn back at an end (a balloon or lasso) count trains one at a time? A separate task; not in this build.
- **Idea:** the minus button could stop at the track's limit, instead of letting a click go under it and turn the row red. That
  changes a control, so it is her call.

## Edit time and derived state
- **Edit time:** faster. One `line_limits` pass per auto round, and the weekend limits per state, are gone. No new scans.
- **Derived state:** none. A cache of the model state's limits (`Kept.limits`) goes.

## Production files
- trainworld/sim/src/track/world/settle.rs#fleet_for#clamp_auto#auto_counts#weekend_places#weekend_counts_in#weekend_own_in#weekend_own
- trainworld/sim/src/track/world.rs#settle
- trainworld/sim/src/track/service/lattice.rs#lattice
- trainworld/sim/src/track/wasm/schedule.rs#Limits#line_weekend_in#line_row_weekend_in#line_weekend#line_row_weekend#line_weekends
- trainworld/sim/src/track/wasm/lines.rs#Limits
- trainworld/sim/src/track/wasm/kept.rs#Kept#take_limits#put_limits#fleets_and_running
- trainworld/sim/src/track/wasm/money.rs#cars_needed#cars_needed_with
- trainworld/sim/src/track/wasm/touched.rs#line_stamp#stamped#live_stamp
- trainworld/sim/src/track/wasm/snapshot.rs#advance_stamps
- trainworld/sim/src/track/wasm.rs#cars_needed_with
- trainworld/sim/src/track/wasm/tests/fleet_tests.rs#clamp_auto_binds_only_at_the_limit#auto_trains_never_pass_the_vehicle_cap#a_headway_at_the_track_limit_holds_no_train_out#fleet_never_drops_as_headway_shortens#a_balloon_never_drops_trains_as_headway_shortens
- trainworld/sim/src/track/wasm/t1071_tests.rs#t3521_a_headway_weekend_rounds_down_to_a_minute
- trainworld/app/src/game/world.ts#autoTrainsFor#headwayOfTrains#rowHeadwayTrains#restHeadwayStep#stepRowWeekendHeadway#typeRowWeekendHeadway
- trainworld/app/src/ui/inspector/schedule.tsx#LevelCells#WeekendCells
- trainworld/docs/track-and-service.md
- trainworld/docs/ui-inspectors.md
- trainworld/DECISIONS.md
- **Read only:** sim/src/track/tests.rs (`balloon_fixture`), net/service.rs (`running_trains`), wasm/service.rs (`line_row_limits_rest`).

## Done command, fixtures, budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`: counts at the limit move service.
- `npm run check --prefix trainworld/app`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then
  `node artifacts/trainworld/scratch/d7137/probe.mjs <her save> <tree wasm dir> <out> 238`. Line 238's rush row must show 6 trams at
  7.5/h, against master's 4 at 5.15/h from the same probe on the main tree's WASM.
- `node trainworld/checks/gates.mjs --change fix`
- **Fixtures:** `four_minute_line` (fleet_tests.rs), `balloon_fixture` (track/tests.rs). If the balloon's limit doesn't bind in
  two tries, stop and report the shape needed.
- **Stop rule:**
  - at the exact limit, a `line_held` wait of a whole train or more: stop and report the figure;
  - a full-suite failure outside fleet_tests and t1071: stop and report it.
- **Budget:** "Trip figures, sim", with `--full`. The orchestrator runs the NYC figure diff at landing; expect little movement.
  Fewer `line_limits` passes may show in `edit_bench`, but none is asked for.

## Estimate
- **Similar work:** T-6138 changed this clamp in the sim and the app (+13/-9); its build took 21 min (agent-tokens.jsonl).
- **This one:** about -130/+60 lines, mostly the mechanical Limits removal through five wasm files: about 45-60 min, or about 25 if the cleanup is split off.
- **Builder:** Claude Sonnet. Known files, deletions, checkable by a test and a probe figure.

VERDICT: simplest
