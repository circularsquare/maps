# T-7137 plan: fewer minutes between trains never means fewer trains

Planner d7137, 2026-12-19, against master a4dbddad8. Cause and figures: notes/T-7137-diagnosis.md. Nothing here was run.

**Differs from an earlier call of hers.** DECISIONS.md (2026-11-06, T-2607) says a headway at the track's limit is "clamped at the
track's limit (a typed 4:00 runs 4:07, no alert)". On Line 5 that clamp turned 8 min into 11.6 min. Her 12-19 words ("we should never
have train count go down when headway goes down") replace it: at the limit the line now runs the headway typed, with no alert.
The "no alert" part stays. Every other goal holds: no refusal, rollback or undo is added (GOALS.md Track 4 and 9 untouched).

## Simplest model and invariant
- **Invariant:** for one round trip and one track limit, `fleet_for` never returns fewer trains for a shorter headway. This holds
  for any `each` (1, or 2 on a two-way loop) and either slack, and so for every period on weekdays and weekends, in the sim and
  in the panel.
- **Model:** the limit clamp rounds the trains the limit runs **up**, not down. A headway line already runs only the trains its
  headway needs and the fraction over waits at the ends (T-2607, `Network::running_trains`). So the rounded-up count runs exactly
  the limit, and no whole train is held. The floor was there for count lines before T-2607 and is the whole fault.
- **What changes in practice:** at exactly the limit the clamp does nothing (Line 5 rush: 6 trams, every 8 min). It only binds when
  the headway asks up to 0.5% over the limit (`AUTO_SLACK`), and then it gives the limit's count rounded up. That is at least what
  any longer headway gives, so the invariant holds.
- **Nothing simpler:** dropping the clamp altogether lets a headway 0.5% under the limit take a train more than the limit can run.
  That train then waits at an end as a whole train, and the dot marks it as held (T-2935). The rounded-up clamp is the smallest rule
  that keeps both.
- **Track rules:** this is timetables, not track. docs/track-rules.md gets no added or removed rows.

## One copy of the rule: why the panel keeps a mirror
- **Asking the sim costs much more.**
  - The track WASM runs only in the clock worker (`workers/clock.worker.ts`). The main thread has no instance.
  - The panel needs a count synchronously, during render and on a click:
    - the pending-count preview (`schedule.tsx` LevelCells);
    - the +/- hover tips;
    - the cash check before a headway edit is sent (`rowHeadwayTrains`);
    - the weekend headway count, which the panel works out and sends as the stored count (`restHeadwayStep`, `typeRowWeekendHeadway`).
  - Asking would mean either a worker round trip per hover and click (tips that lag, async render) or a second WASM instance on the
    main thread (memory, which hurts the median low-memory player she plays as).
- **So the TS function stays, made one rule in practice:**
  - it moves out of world.ts into a small pure module, `app/src/game/fleet.ts`, with `AUTO_SLACK` and `headwayFloor`;
  - one shared case table, `app/src/game/fleetCases.json`, is checked by both the Rust tests and a TS test;
  - the Rust test reads it with `include!`, the same way `maxVehicles.json` is shared today (settle.rs `MAX_VEHICLES`);
  - a change to one copy without the other fails a test, and the table's message names the other copy.
  - Rows: round trip s, headway s, limit trains/h (0 = none), each, slack, expected trains. All are floats with a decimal point, so the
    file is valid JSON and a valid Rust array.

## Changes
- **sim/src/track/world/settle.rs**
  - `clamp_auto`: in the bound-at-the-limit branch, take the whole trains that run `most_tph` over `trip_s`, rounded up (the same
    1e-6 tolerance the code uses elsewhere), at least 1. Rewrite its doc comment: it binds only past the limit, inside the slack.
  - `fleet_for`: its doc line about `clamp_auto` follows the new wording. Its arithmetic does not change.
- **app/src/game/fleet.ts (new)**
  - `autoTrainsFor`, `AUTO_SLACK` and `headwayFloor` move here from world.ts unchanged, except that `autoTrainsFor`'s clamp
    rounds up as the sim's does.
  - world.ts re-exports all three, so no importer changes.
- **app/src/game/fleetCases.json (new):** the shared table. It must hold:
  - her Line 5 rush (2795.17 s, 480 s, 7.5/h, each 2 -> 6);
  - the old `clamp_auto_binds_only_at_the_limit` cases with their new values;
  - a timed-line case (slack 1.0);
  - the vehicle-floor case;
  - no limit (0), and no service (headway 0).
- **sim/src/track/wasm/tests/fleet_tests.rs**
  - `clamp_auto_binds_only_at_the_limit` becomes a run over `fleetCases.json`. The expected values that change:
    - "at the limit, the count that fits": 8 -> 9;
    - "two would cross the limit" (300 s trip, 240 s): 1 -> 2;
    - the other rows stay as they are.
    - These follow from her 12-19 words. The orchestrator confirms them at launch, so the builder doesn't stop on them.
  - **New `fleet_never_drops_as_headway_shortens` (the invariant step).** For a grid of round trips (300-6000 s), limits (none,
    and limits equal to headways in the sweep), each 1 and 2, and both slacks: as the headway rises from 1 s to 14400 s,
    `fleet_for` never rises. This covers every period and both kinds of day, since `auto_counts` and `weekend_counts_in` both
    reach the count only through `fleet_for`.
  - **`a_headway_at_the_track_limit_holds_no_train_out` (four_minute_line).**
    - Its "clamped at the limit" assert (`up - 1`) becomes `up`.
    - The real headway is the typed 240 s within 1e-6.
    - "no train held out" becomes: no whole train held (`line_held` wait under 1), and the row is not red by the panel's rule
      (headway times `AUTO_SLACK` not under the limit).
    - Add a step to 239 s (inside the slack): the count is the limit's count rounded up, and no whole train is held.
  - **New scene test on `balloon_fixture` (track/tests.rs, a two-way balloon like hers).**
    - Find the line's limit from `line_held`. Set headways stepping down through it on every row with `set_line_row_headways`, then a
      weekend share of 100%.
    - Settled trains per slot never fall as the headway shortens, on weekdays (`svc.lines[l].trains`) or weekends (`weekend_places`).
- **sim/src/track/wasm/t1071_tests.rs:191** uses `clamp_auto` to build its expected value, so it follows with no edit. If it fails,
  that is a real change to report.
- **app/src/game/fleet.test.ts (new)**
  - Runs the same table through `autoTrainsFor`.
  - The same monotone sweep for loop and non-loop, with and without `limitS`.
  - Run with `npm run test:ts --prefix trainworld/app src/game/fleet.test.ts`.
- **docs/track-and-service.md**
  - The "At the track's limit the count is clamped (T-679, `clamp_auto`)" paragraph: at the limit the line takes the trains that
    run it, rounded up, the fraction over waiting at the ends. "4:07 for 4:00" goes.
  - Add the rule: a shorter headway never gives fewer trains (T-7137).
- **docs/ui-inspectors.md:** the muted "runs at" example ("8 trains run every 4m07s") becomes a case inside the 0.5% slack. The
  string itself is not changed.
- **DECISIONS.md:** rewrite the 2026-11-06 T-2607 line in place: at the limit the typed headway runs, no alert. Cite her 12-19 words.
- **Changelog:** one item, area timetables, `--fix`. Draft: "A headway set at the track's limit no longer runs fewer trains than a
  longer one."

## Readers, from a search (`git grep` at a4dbddad8)
Owner of the rule: `fleet_for` / `clamp_auto` in settle.rs. `autoTrainsFor` is its mirror, tied to it by `fleetCases.json`.
- **`clamp_auto`:**
  - settle.rs:214 (`fleet_for`), re-exported at world.rs:40;
  - tests: t1071_tests.rs:191, fleet_tests.rs:16-47.
- **`fleet_for`:**
  - settle.rs:656 (`auto_counts`, weekdays, with the limit);
  - settle.rs:746 (`weekend_counts_in`, weekends, with the weekend limits);
  - settle.rs:220 (`auto_trains`, no limit);
  - service/lattice.rs:559 (no limit: unaffected);
  - tests: fleet_tests.rs:19-22.
- **`auto_trains` (no limit, unaffected; listed for completeness):**
  - wasm/schedule.rs:277, :370;
  - tests: tests.rs:380, :2198; timing/tests.rs:645-672; ferry_tests.rs:58; fleet_tests.rs:5-9, :96, :111, :126; line_tests.rs:40.
- **`AUTO_SLACK` (value unchanged):**
  - sim: overtake.rs:17, :291; settle.rs:200, :655;
  - app: world.ts:444, :568; schedule.tsx:30, :135.
- **`autoTrainsFor`:**
  - world.ts:292 (`restHeadwayStep`);
  - world.ts:467 (`headwayOfTrains`, no limit);
  - world.ts:569 (`rowHeadwayTrains`, the cash check);
  - world.ts:733 (`typeRowWeekendHeadway`, the weekend count sent);
  - schedule.tsx:152 (pending preview), :201-202 (tips).

## Deletes
- The floor in `clamp_auto` and its "rounding up would cross the limit and hold a train out" comment.
- The same floor in `autoTrainsFor`.
- The hand-written case list in `clamp_auto_binds_only_at_the_limit`, which becomes the shared table.
- The `AUTO_SLACK` "in sim/src/track/world.rs" hand-sync comment in world.ts; the table replaces it.

## What the player will see
- **Line 5 in her North America save:** rush shows 6 trams at 8 min and really runs every 8 min (it runs every 11.6 min today).
- **On any line with a headway set at its track's limit:** the count is the same as or more than the next longer headway gives,
  on weekdays and weekends.
- **The schedule panel:**
  - the +/- tips and the pending count say the same thing;
  - at the limit the row is not red and shows no "runs at" figure, since it runs what is typed;
  - a headway under the limit by less than 0.5% runs at the limit, shown muted with the hover that names the limit, as today.
- More trams at the limit cost what trams cost; the cash check counts them before sending.
- No new player text.

## Not asked for
- **A lasso counts as a two-way loop, so its trams come in twos.** `LineService::paired()` takes any loop run both ways. But on her
  Line 5 both directions turn back at Hanlikoy, so each tram does one direction and then the other, and no halving is needed. A
  player sees, and pays for:
  - 6 trams at 11 min where 5 would keep the headway;
  - 4 at 18 min where 3 would.

  Should a loop whose runs turn back at an end (a balloon or lasso) count trains one at a time? A separate task; not in this build.
- **Idea:** the panel could show the limit's headway as the lowest the minus button goes, instead of letting a click go under it and
  turn the row red. That would change a control, so it is her call.

## Edit time and derived state
- **Edit time:** no change. The same arithmetic, once per row per settle round. No scans, caches or per-edit work added.
- **Derived state:** none. Counts are still worked out from round trip, headway and limit on each settle. The shared table is a test
  fixture, not state.

## Production files
- trainworld/sim/src/track/world/settle.rs#clamp_auto#fleet_for
- trainworld/sim/src/track/wasm/tests/fleet_tests.rs#clamp_auto_binds_only_at_the_limit#a_headway_at_the_track_limit_holds_no_train_out#fleet_never_drops_as_headway_shortens#a_balloon_never_drops_trains_as_headway_shortens
- trainworld/app/src/game/fleet.ts#*
- trainworld/app/src/game/fleetCases.json#*
- trainworld/app/src/game/fleet.test.ts#*
- trainworld/app/src/game/world.ts#autoTrainsFor#AUTO_SLACK#headwayFloor
- trainworld/docs/track-and-service.md
- trainworld/docs/ui-inspectors.md
- trainworld/DECISIONS.md
- **Read only:** sim/src/track/tests.rs (`balloon_fixture`), net/service.rs (`running_trains`), app/src/ui/inspector/schedule.tsx.

## Done command, fixtures, budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`: counts at the limit move service, so the full suite.
- `npm run check --prefix trainworld/app`
- `npm run test:ts --prefix trainworld/app src/game/fleet.test.ts`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node artifacts/trainworld/scratch/d7137/probe.mjs` on her
  save with the tree's WASM. Line 238's rush row must show 6 trams at 7.5/h, against master's 4 at 5.15/h from the same probe.
- `node trainworld/checks/gates.mjs --change fix`
- **Fixtures:** `four_minute_line` (fleet_tests.rs) and `balloon_fixture` (track/tests.rs). If the balloon's limit doesn't bind in
  two tries, stop and report the shape needed.
- **Stop rule:**
  - if at the exact limit `line_held` shows a wait of a whole train or more, stop and report the figure;
  - if the full suite fails anywhere outside fleet_tests and t1071, stop and report the figure.
- **Budget:** "Trip figures, sim", with `--full`. The orchestrator runs the NYC figure diff at landing. NYC has few headway lines at
  a limit, so expect little movement.

## Estimate
- **Similar work:** T-6138 changed the same clamp in sim and app (+13/-9), and its build took 21 min (agent-tokens.jsonl).
- **This one:** about 120 lines, with the module move, the shared table, two property tests and a scene test: about 50-60 min.
- **Builder:** Claude Sonnet. The files are known, the brief settles each call, and success is a test and a probe figure. It is not
  track geometry, so Neon isn't needed.

VERDICT: simplest
