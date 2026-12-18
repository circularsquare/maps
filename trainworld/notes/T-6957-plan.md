# T-6957 plan: the boarding account runs each run on its own stops (T-6879 split, part B)

**Call made mid-build, 12-18 01:41 (orchestrator, to t6957):** Mid-build addition from the T-6960 planner (notes/T-6960-plan.md, its sim step): as your plan stands, trip_loads writes nothing where a way-back stretch skips or splits a way-out stretch, so trains there would draw empty. Please add a LineSvc::stretch_cover (the run-0 stretches a run-1 stretch lies over, between stops both runs share) and have trip_loads fill every run-0 stretch a run-1 stretch covers. For mirrored lines it must give exactly today's n - 2 - j. One test on the same shape your other new test uses. About 10-15 min more; everything else in your plan stands.

**Call made mid-build, 12-18 01:53 (orchestrator, to t6957):** Review findings: artifacts/trainworld/claude-reviews/t6957.md (FIX, 3 findings). Call on its PLAN CHANGE (finding 2): accepted. One rule folds run 1's stretches onto run 0: stretch_hours and line_crowding_detail use the stretch cover like trip_loads, taking the larger value per stretch; mirrored lines must not change; delete run0_stretches. Fix all three findings, then run the full Rust suite (agent_cargo.py test --full) and npm run check, and report. A failing test: fix your own code and carry on; ask (question.py) before changing a test's expected result, loosening a check or changing a rule.

Planner p6957, 12-18, read-only, against master 0ffa39ae9 with T-6879's tree (tw/t6879) on top. Paths under
`trainworld/sim/src/track/` unless they start with `app/`. Nothing here was run.

Goals: none made less true (GOALS.md read; no Track, map or Performance goal is touched; the work per line stays O(stops)).

## Simplest model and invariant
- **Invariant: the account holds each run on its own stops. `LineRiders` and every `RunAccount` carry run r's own stop
  count `n_r = LineSvc::run_stop_count(r)`, demand's rows are read in the one layout `line_span` already uses
  (`q * (n0 + n1) + run offset + k`), and any output numbered on run 0 reaches run 1's stops and stretches through one
  `LineSvc` helper (`stop_index`, which exists, plus a new `stretch_index`). For every line whose runs mirror, n1 = n0
  and the helper gives `n - 1 - k` / `n - 2 - j`, so those lines come out bit for bit as today.**
- Why nothing simpler: the zero comes from the store. `LineRiders.n` is one count, so the app (T-6879's `packRow`) can
  only send run 1 where n1 = n0, and run 1's account runs n0 stops with all-zero boardings. Padding run 1 to n0 stops
  in the app would invent platforms; keeping one n and guarding would leave the riders out, which is the bug.
- The same fault (both runs assumed to have n stops) sits in six outputs that fold run 1 onto run 0's numbering. Each
  swaps its hand-written mirror (`n - 1 - k`, `s - 1 - t`, `n - 2 - k`) and its `ra.n != n` guard for the helper. One
  of them (hour.rs's platform offset) would index out of bounds once run 1 has more stops than run 0, so they can't wait.
- The layout formula `q * (n0 + n1) + off + k` becomes one free function in service.rs that `LineSvc::span_slot` and
  `LineRiders` both call (one copy of the rule).
- `stretch_index(r, j)`: Some(j) on run 0; on run 1, `stop_index(1, j + 1)` when it is `stop_index(1, j) - 1`, else
  None (a way-back stretch with no run-0 stretch of its own: it counts in totals and in run 1's own arrays, not in
  run-0-numbered ones). Loop lines and buses take the same positional branch as today.

## Changes
- **service.rs**: the free layout fn; `span_slot` calls it; new `LineSvc::stretch_index`. Callers that loop over a
  line's stops ask for the whole map once per line (a small `run0_map(r)`-style returning per stop and per stretch),
  never per trip or per hour inside another loop.
- **boarding.rs**
  - `LineRiders`: `n: [usize; 2]` and a `slot(p, r, k)` on the shared fn; `board`/`alight`/`come` sized `PERIODS * (n0 + n1)`.
  - `set_riders_day` / `set_arrivals_day`: per line header `id, n0, n1`, rows as sent; `come` kept only where both counts match. Doc comments say so.
  - `ensure_where`: an account only where `lr.n == [run_stop_count(0), run_stop_count(1)]`, both at least 2; the
    `whole` it keeps (`w[0].n == runs[0].n`) compares both runs.
  - `simulate_with`: `n = lr.n[r]`; arrivals through `lr.slot`; masks kept where their length is `n_r` (run 1's now
    apply); `seg_m` on run r's own stop count. `alight_shares` through `lr.slot`. `line_carry`: each run against its own count.
  - `stretch_hours`, `line_periods_of` (per-stop `at`/`came`, per-stretch `stretch_here`/`stretch_came`), `trip_loads`:
    run 1 through the helper, guards gone. `trip_loads` writes n0 - 1 loads for every trip of the line (run 0's
    numbering, which the renderer and `tripLoad` read), run 1's stretches without a run-0 stretch left 0.
- **boarding/day.rs**: `DayKept::read` takes yesterday's account only when both runs' counts match; `Part::read` reads
  every run with its own count (guard gone, so the line's riders include run 1); `DayKept::block` puts run 1's
  boardings at `stop_index` (a station only the way back stops at counts in the total, not in the per-stop list). The
  block's layout is unchanged (n0 stops), so no app reader of `today`/`past_day` changes.
- **boarding/hour.rs** `line_platforms`: the queue's offset along run 0 is run 0's `stop_s` at `stop_index(r, k)`, -1
  where there is none (`trainStands` picks the highest for run 1; complexLive matches the station first).
- **wasm/crowding.rs** `line_crowding_detail`: run 1's loads and left-behind scattered through `stretch_index`.
- **app/src/game/boarding.ts** `packRiders`, `packArrivals`: header `id, n0, n1` with `n1 = backCount ?? n0`
  (n0 = row length minus n1), rows sent as demand made them. Typecheck only; no new WASM function.
- **Docs**: track-and-service.md "Exact stops" (T-6879's sentence gains "and the boarding account runs each on its own
  stops"), and the boarding account's **Input** bullet ("each run on its own stops"). track-rules.md: no rows.
- Changelog: one `--fix` item, area lines: the line panel's riders and the return trains of an exact line whose way back
  stops at a different number of stations. No player strings.

## Readers, from a search (owner in brackets)
- **`LineRiders` layout** [`Boarding::set_riders_day` writes, `LineRiders::slot` reads]: boarding.rs:179-187, 578-589,
  609-616, 831, 885, 1366, 1480-1505, 1583, 1623, 1680-1682, 1701-1706.
- **Packed riders `id, n, rows`** [app `game/boarding.ts#packRiders#packArrivals` produce, `set_riders_day`/
  `set_arrivals_day` read]: app clockFeeds.ts:45,47 (callers); protocolEdits.ts:501-502, moneyTiming.ts:34 (doc only).
  Test and bench packers: boarding/tests.rs:116-126 (`riders`), :294, :350, :577, :877, :963, :1011, :1242, :1620;
  wasm/bus_tests.rs:631, :668; wasm/crowding.rs:145-157, :219-227; wasm/ferry_tests.rs:243; wasm/trip_memo.rs:208,
  :234; bin/boarding_bench.rs:101, :107 (its `riders`).
- **Run 1 onto run 0's numbering** [`LineSvc::stop_index` service.rs:329, new `stretch_index`]: boarding.rs:857,
  964-980, 1091-1097, 1207-1255; boarding/day.rs:117, 120, 184, 209, 284; boarding/hour.rs:237; wasm/crowding.rs:22,
  32-44. Oracle, symmetric fixtures only, left as is: boarding/tests.rs:1336-1376, 1436-1440.
- **Already per run, unchanged**: boarding.rs:1038, 1117, 1280-1335, 1415, 1460; boarding/day.rs:131, 144, 323, 377;
  boarding/hour.rs:100-101, 198, 221. `stop_index`'s own readers service.rs:346, 360 unchanged.
- **Layout fn** [service.rs free fn]: `span_slot` service.rs:317 and its callers span.rs:284, span/gaps.rs:104, 170, 221, 323 (unchanged).

## Deletes
- app/src/game/boarding.ts: `accountStops`, `packRow` and the `paired` import (T-6879's adapters).
- boarding.rs: the `(p * 2 + r) * n` index sums in `alight_shares` and `simulate_with`; the `ra.n != n` guards in
  `stretch_hours`, `line_periods_of`; the mirror formulas in `stretch_hours`, `line_periods_of`, `trip_loads`.
- day.rs: the `ra.n != n` guard in `Part::read`, the `n - 1 - k` in `block`. hour.rs: `ra.n - 1 - k`.
  crowding.rs: the `ra.n == n` guards and `s - 1 - t`.
- The body of `span_slot` (now the shared fn).

## What the player will see
On an exact-stops line whose way back stops at a different number of stations, the line panel's riders now include the
way back, its return trains carry riders and fill up, its return platforms show their crowds, and the crowding panel
and station counts include the way back wherever it stops at the same stations. Every other line is exactly as before.
One limit: on the map, a return train's load shows on the right stretch only where the map numbers that stretch the
same way (the train drawing still counts the return's stretches backwards from run 0's last, networkLines.ts
`planOf`), so some return stretches still draw empty. That is the map's numbering, in neither this plan nor T-6956's.

## Not asked for
None.

## Edit time and derived state
- **Edit time ok.** No whole-world scan in a loop. `stop_index` on a way back is a search of the line's stops, so the
  map is built once per line per call (block, hour share, periods), O(n0 x n1) only for such lines, O(1) per stop for
  the rest. Accounts stay hashed and memoised as today (`account_key`, `periods_memo`, `share_key`, `DayKept` keys:
  all already hash the run's own stop nodes or the account id).
- **Derived state: none.** n0 and n1 come with the riders and are checked against the service before an account is made.

## Production files
- `trainworld/sim/src/track/service.rs#span_slot#span_len#stretch_index` (plus the new free layout fn)
- `trainworld/sim/src/track/boarding.rs#LineRiders#set_riders_day#set_arrivals_day#ensure_where#stretch_hours#line_periods_of#trip_loads#alight_shares#line_carry#simulate_with`
- `trainworld/sim/src/track/boarding/day.rs#read#advance#block`
- `trainworld/sim/src/track/boarding/hour.rs#line_platforms`
- `trainworld/sim/src/track/wasm/crowding.rs#line_crowding_detail#asymmetric_riders#crowding_detail_one_way_loop_returns_one_run`
- `trainworld/sim/src/track/wasm/boarding.rs#set_riders#set_arrivals` (doc comments)
- `trainworld/sim/src/track/boarding/tests.rs#riders#a_circle_carries_its_riders_round_through_the_first_stop#t6855_an_open_line_carries_riders_through_a_carry_on_end_only#period_totals_match_demand_with_the_busiest_hour_shapes#a_london_line_runs_on_londons_hours#t309_real_save_runs_as_before#riders_changing_lines_arrive_with_their_train#a_long_lines_opening_day_runs_as_full_as_the_next#past_day_moved_along_through_local_midnight_and_an_opening`
- `trainworld/sim/src/track/wasm/bus_tests.rs#a_crowded_bus_stop_holds_a_bus_stops_crowd#riders_left_at_a_bus_stop_count_once_each`
- `trainworld/sim/src/track/wasm/ferry_tests.rs#riders_wait_at_ports`
- `trainworld/sim/src/track/wasm/trip_memo.rs#kept_boarding_hours_are_the_whole_walks_through_edits`
- `trainworld/sim/src/bin/boarding_bench.rs#riders`
- `trainworld/sim/src/track/wasm/exact_tests.rs#t6957_the_way_back_boards_on_its_own_stops` (new)
- `trainworld/app/src/game/boarding.ts#packRiders#packArrivals#accountStops#packRow`
- `trainworld/docs/track-and-service.md` ("Exact stops", boarding account "Input")

## Tests, done command, fixture
- **New test** in wasm/exact_tests.rs, copying `a_part_built_asymmetric_exact_line_waits_for_construct`: `double_line()`,
  a line with trains on West, Mid, East, `set_line_exact`, then two shapes through the file's `set_exact_runs`: way back
  East, West (n1 = 2 < n0 = 3), and forward West, East with way back East, Mid, West (n1 = 3 > n0 = 2, the case that
  would index past run 0). Riders packed `id, n0, n1`: run 0 boards at its first stop for its last, run 1 likewise.
  It must show: the line has an account; each run boards riders (run 1's above 0); `today`'s riders equal the two runs'
  boardings summed; run 1's boardings at East land on East's place in the per-stop list; `boarding_hour` gives run 1's
  queues with run 0's offset of the same station. If a shape doesn't build in 2 tries, stop and report the shape needed.
- **Every line that mirrors is unchanged (the stop rule)**: every existing boarding, crowding, bus, ferry, exact and
  trip-memo test passes with only its packer's header changed. If any expected value would have to change, or a test's
  line loses its account (run_stop_count's documented equality broken), stop and ask with question.py.
- Done command (Neon; all allowed): `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`;
  `npm run check --prefix trainworld/app`; `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then
  `node trainworld/checks/boot-smoke.mjs --city nyc` once (the riders wire changes on both sides);
  `node trainworld/checks/gates.mjs --change fix`.
- Budget: "Trip figures, sim". At landing the orchestrator's NYC figure diff: total riders against master's in the same
  run; any shift there means a mirrored line moved, which the invariant says can't happen.

## Overlap
- T-6956 (Astra, part A): its files are the app's map readers (demandLayers, trackHover, ComplexMap, riderSample,
  OneRider, achievements, demandSteps, stretchMoney). This plan's only app file is game/boarding.ts: apart, can run beside it.
- Open trees: t5900 (6 days old) edits wasm/bus_tests.rs and track-and-service.md; small text conflicts at most.
  Launch after T-6879 lands (this plan edits its `packRiders`).

## Estimate
T-6855 (open line carry-on end, boarding.rs plus tests, +157/-61) ran 81 min launch to landing; T-5903 (+45/-28)
49 min (launches.jsonl, landings.jsonl). This is about +190/-80, much of it mechanical: **85-90 min, Gemini Neon.** If
it runs long, split by landing: (1) riders per run, `ensure_where`, `simulate_with`, day.rs, hour.rs, app, new test
(the goal and the bounds fix); (2) `stretch_hours`, `line_periods_of`, `trip_loads`, `line_crowding_detail` through the
helper. Their guards are safe until then.

VERDICT: simplest
