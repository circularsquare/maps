# T-7140 plan: a lasso line runs the trams its headway needs

Planner p7140, 2026-12-19, against master ef3ba32d7 (T-7137 landed as a471ce2b4). Nothing here was run in the game; the
pooled-count claim was checked with a scratch model (artifacts/trainworld/scratch/plan-t7140/pool.py, output pool.txt).
Folded in Neon's check (notes/T-7140-check.md, PASS WITH FIXES): its gap, two app readers of `Trip::next` (terminalBays.ts
`nextOf`, and the trainFollow.ts match order), is now in Changes, Readers and Production files.

**Differs from an earlier wording of hers.** DECISIONS.md 2026-12-07 (Anita): "running one balloon line both ways with
two sets of trains is a later task". T-6544 built it that way. This plan keeps both directions and their even spacing,
but the two directions share one set of trams at the tail's end. A circle keeps two sets. **Ack** (a rule a player
reasons about: a balloon's train count steps by 1, not 2): file `asks.py add --title "ack: ..."` at landing. No goal gets
less true; no refusal, rollback or undo is added (GOALS Track 4, 9 untouched). Track 3 holds: trams turn back only at the
tail's end, as now.

## How the count is worked out today (`LineSvc::fleet`, `fleet_for`, `LineSvc::paired`)
- **Open line:** round trip = both runs and both end stands. Trains = ceil(round trip / headway). `hand_over` passes a
  train from one end's arrivals to the other run's departures there (`after(r) = 1 - r`), one pool.
- **One-way loop (circle or balloon):** round trip = one lap and its stand; ceil(lap / headway), all on run 0.
- **Two-way loop (circle or balloon):** `paired()` (`is_loop && !one_way`). Round trip = twice the longer lap;
  trains = 2 x ceil(lap / headway), each = 2 in `fleet_for`, settle's `paired_count` rounds counts up to even,
  `fleet_caps` halves the cap, and `hand_over` keeps each run's trains at their own end (`terminal(run) = run`).
- **A lasso is a two-way balloon,** so it takes the two-way loop's count: Line 5 at 11 min, 2 x ceil(1397.6 / 660) = 6.

## Simplest model and invariant
- **Invariant:** a train ending a run stands at the stop that run ends at and takes the next departure leaving there,
  whichever run it is. A line's trains are one pool, except where its two runs never leave from the same stand
  (a two-way circle), which splits them in two.
- **What that gives a lasso:** both runs start and end at the tail's end and leave it the same way, so it is one stand.
  `loop_offset` already spaces run 1 half a headway after run 0 there, so departures leave every h/2, alternating.
  A tram busy for its lap L <= Lmax takes the next of them, so ceil(2 Lmax / h) trams cover every departure: the
  open-line count on the same round trip (`fleet_for(rt, 1, h)`). Line 5: 480 s 6, 660 s 5, 1080 s 3, 1620 s 2.
  pool.txt: never short in 84 cases (equal laps, laps 150 s apart, the h/2 offset skewed by -20 to +60 s).
- **Store once:** the stand each run's departures leave from is one `LineSvc` method (`stand`): open `1 - r`, circle
  `r`, balloon `0`. `paired()` becomes "a two-way loop whose runs leave from different stands" (a circle). Every count
  reader already goes through `paired()`, so they all follow with no edit.
- **Why nothing simpler works:**
  - Changing `paired()` alone: `hand_over` would still pool per run with caps no longer halved, so Line 5 would draw
    3 + 3 trams while the player owns 5. The renderer and the money would disagree.
  - Making a balloon an open line (`after(r) = 1 - r`): forces strict alternation, which fits only for some offsets,
    and `after` has eight other readers (boarding, capacity, end-turn platforms, run rows). The pool needs neither.
- **Track rules:** this is timetables. docs/track-rules.md: 0 rows added, 0 removed. D3 ("two independent laps")
  is about routes and stays; only its test's premise assert changes.

## Changes
- **sim/src/track/service.rs**
  - New `LineSvc::stand(r)`: the stand index run r's departures leave from (above). Doc: why a balloon is one.
  - `paired`: a two-way circle only (`kind == Circle && !one_way`); doc says its trains never change direction.
  - `hand_over`: takes the line's stands in place of `is_loop` (from `line_window_as`). A run's arrivals queue at
    `stand(after(r))`, its departures leave from `stand(r)`, the active count is per pool (run on a paired line, else 0).
    A stand takes one standing train per run ending there in steady state (1 everywhere today, 2 on a two-way balloon,
    as its two per-run queues allowed), and the sum of those ends' `end_places` across an edit.
  - `fleet`, `fleet_caps`, `round_trip_of`, `after`: no edit (read `paired()` / `is_loop()` as they should).
- **sim/src/track/service/build.rs** `loop_meet`: its `paired()` test becomes `is_loop() && !one_way`. It means "two laps",
  not "two pools"; without this the balloon loses its h/2 spacing and the count above stops holding.
- **sim/src/track/service/tripkey.rs** `trips_key`: write the stands (or `paired()`) beside `is_loop`, since
  `hand_over` now reads them (a balloon and a circle with the same lattice must not share trips).
- **sim/src/track/service/handover_tests.rs:** calls pass the open line's stands. New case: one shared stand, runs
  alternating every 300 s, laps of 700 s, cap 3: every departure gets a train and some train's next is on the other run.
- **sim/src/track/wasm/tests/fleet_tests.rs**
  - `a_balloon_never_drops_trains_as_headway_shortens`: its premise becomes `!paired()` (one pool). The monotone checks
    stay as they are.
  - New `a_balloon_shares_its_trams_at_its_end` on `balloon_fixture` run both ways: for three headways where
    ceil(rt/h) is odd, the count is ceil(rt/h) (not even), and over two steady hours every trip has a `next` (no tram
    leaves service) and some trip's next is on the other run.
- **sim/src/track/wasm/balloon_tests.rs:** `t6544_end_loop_runs_both_ways` asserts `!ls.paired()` (it is a balloon).
  `t6545_barbell...`: its premise "must be a two-way loop" becomes `is_loop() && !one_way` (a premise, not an expected
  result). `t6545_double_ring...` keeps `paired()` (a circle).
- **app/src/game/types.ts:** new `pairsTrains(st)` = circle run both ways, the mirror of `LineSvc::paired`.
  `loopHalves` stays for the lap display (its doc: the round trip is two laps).
- **app/src/game/world.ts** `trainStep`, `headwayOfTrains`, `rowHeadwayTrains`: `pairsTrains` in place of `loopHalves`.
- **app/src/ui/inspector/schedule.tsx** `LevelCells`, `WeekendCells`: `loop` from `pairsTrains`; the count hover's
  middle branch becomes `st.loop && st.oneWay` (lapOneWayTip), so a two-way balloon gets `schedule.roundTip` over its
  round trip (reused string). The weekend helpers get `pairsTrains` through their existing `loop` argument.
- **app/src/map/trainFollow.ts** `followTrain`: look for the line's trip whose draw is `next` on the other run first,
  then on the same run (not the trip itself), as trainGuard.ts `nextOf` already does. Other run first keeps open lines
  right where both runs leave at the same time (trips sort by draw, line, run); the fallback finds a balloon tram's
  next trip round the same way, and a circle's next lap.
- **app/src/map/terminalBays.ts** `assignBays`, its `nextOf` closure: where `endOf(t)?.loop` (a balloon end), look for
  the next trip on the same run, then on the other; elsewhere as now (`adjacentRun`). Without it a balloon tram handed
  to the other run gets no departure bay or walk-out and leaves its bay at `end + CLEAR_S`. `terminalEnds`'s
  `walkOut` (`adjacentRun(run, loop)`) needs no edit: both balloon runs leave the end the same way.
- **docs/track-and-service.md:** "Each lap has its own trains and starts and ends at A" (loops paragraph) and "A two-way
  loop's ... count is even, half each way" (round trip paragraph) say this for a circle; a balloon's trams share its
  end and take the next trip either way round, so any count runs. **docs/ui-inspectors.md** (loop row): steppers move
  by 2 on a circle run both ways only. **wiki/scheduling.md** "A loop set to Both ways runs an even number": the same
  split; rebuild wiki/read as wiki/RULES.md says. **DECISIONS.md:** rewrite the 12-07 balloon line in place (one set of
  trams, shared at the tail's end; a circle keeps two), noting her 12-07 words.
- **Changelog:** one item, area timetables. Draft: "A line with an end loop run both ways runs the trams its headway
  needs, one at a time, instead of always an even number."

## Readers, from a search (`rg` at ef3ba32d7)
- **`LineSvc::paired` (owner: service.rs):** service.rs:613 (`fleet`), :1199 (`fleet_caps`); service/build.rs:479
  (`loop_meet`, changes to "two laps"); service/lattice.rs:557 (`rest_fleet`); world/settle.rs:573 (`count_caps`),
  :636 (`auto_counts`), :666 (`trim_auto`), :708 (weekend counts), :801 (weekend swing), :952 (`paired_count`);
  tests: fleet_tests.rs:147, balloon_tests.rs:466, :593, :638, tests.rs:2306.
- **`hand_over` / its loop terminal:** service.rs:1103-1195 (only caller :1261); handover_tests.rs:17, :21, :31, :44, :48;
  trips cache key tripkey.rs:103-104 (`is_loop`, `end_places`).
- **`after` (unchanged):** boarding.rs:1587, boarding/hour.rs:217, capacity.rs:570, :693, service/build.rs:555,
  wasm/lines.rs:912, wasm/runrows.rs:250, mend_tests.rs:911.
- **`Trip::next` across runs:** move_train.rs:114, :122 (any run already); gap_pass.rs:757 (by draw, any run);
  app trainFollow.ts:32 (other run only, changes); terminalBays.ts:396 `nextOf` (same run only on a balloon end, changes);
  trainGuard.ts:1116 `nextOf` (tries `1 - run` then `run`, fine); boarding.ts:317 `trainStands` (a loop limitation
  that predates this, left as is).
- **App mirror `loopHalves` (owner: types.ts:417):** world.ts:307 (`trainStep`), :462, :564; schedule.tsx:147, :224;
  LineInspector.tsx:209 (lap display, stays).
- **Daily lines:** daily.rs:148 `fleet_needed` already pools a loop's two runs at one terminal, so exact-time balloons
  now match what `hand_over` draws.

## Deletes
- `hand_over`'s `is_loop` parameter and its `terminal` closure (replaced by the stands).
- The even rounding for balloons (no code goes: `paired_count` and each = 2 stop reaching them).

## What the player will see
- **Line 5 in her North America save:** midday 11 min runs 5 trams (was 6), evening 18 min 3 (was 4); rush 8 min stays
  6, night 27 min stays 2. Trips run every 11 and 18 minutes each way as before, spaced half a headway apart on the tail.
- **Any line with an end loop run both ways:** the trams count by 1, by count or by headway, weekdays and weekends;
  the +/- steppers move by 1; the count's hover reads "5 trams on the line keep the headway over its round trip of
  46m35s". A tram turning back at the tail's end may next go round the other way. Fewer trams cost less to run; trams
  already bought stay in the depot.
- A selected tram on such a line is followed onto its next trip. The same fix follows a selected train on a circle onto
  its next lap (today the selection stays on the finished trip).
- Circles run both ways, one-way loops and open lines: unchanged. No new player text.

## Not asked for
- **Idea:** a balloon run both ways still shows its "Lap" in the line panel while the count's hover now names the round
  trip. Should it show "Round trip" (both laps) instead? A display change, so her call.

## Edit time and derived state
- **Edit time:** unchanged. `stand` is a match on the line's kind; `hand_over` does the same work per line. No scans.
- **Derived state:** none new. The trips cache key (`trips_key`) must write what `hand_over` reads: the one place to keep in sync.

## Production files
- trainworld/sim/src/track/service.rs#paired#stand#hand_over#line_window_as
- trainworld/sim/src/track/service/build.rs#loop_meet
- trainworld/sim/src/track/service/tripkey.rs#trips_key
- trainworld/sim/src/track/service/handover_tests.rs#*
- trainworld/sim/src/track/wasm/tests/fleet_tests.rs#a_balloon_never_drops_trains_as_headway_shortens#a_balloon_shares_its_trams_at_its_end
- trainworld/sim/src/track/wasm/balloon_tests.rs#t6544_end_loop_runs_both_ways#t6545_barbell_both_ways_even_at_first_middle_stop
- trainworld/app/src/game/types.ts#loopHalves#pairsTrains
- trainworld/app/src/game/world.ts#trainStep#headwayOfTrains#rowHeadwayTrains
- trainworld/app/src/ui/inspector/schedule.tsx#LevelCells#WeekendCells
- trainworld/app/src/map/trainFollow.ts#followTrain
- trainworld/app/src/map/terminalBays.ts#assignBays
- trainworld/docs/track-and-service.md, trainworld/docs/ui-inspectors.md, trainworld/wiki/scheduling.md (and wiki/read), trainworld/DECISIONS.md
- **Read only:** sim/src/track/tests.rs (`balloon_fixture`), daily.rs (`fleet_needed`), world/settle.rs.

## Done command, fixtures, budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (moves capacity counts).
- `npm run check --prefix trainworld/app`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node artifacts/trainworld/scratch/d7137/probe.mjs
  artifacts/trainworld/scratch/orchestrator/na-1219/north-america-day-861.save <tree wasm dir> <out> 238`: rowTrains
  must read 6, 5, 3, 2 against master's 6, 6, 4, 2 from the same probe on the main tree's WASM.
- `node trainworld/checks/gates.mjs --change fix`
- **Fixtures:** `balloon_fixture` (track/tests.rs) set both ways as fleet_tests.rs already does; `end_loop()` (balloon_tests.rs).
- **Stop rules:** a steady-state balloon trip without `next` in the new test, or more trains drawn than owned: stop and
  report the headway and figures (no new queue rule). A full-suite failure outside fleet, balloon and handover tests:
  stop and report it. Ask before changing any other test's expected result.
- **Budget:** "Trip figures, sim" with `--full`, plus the probe (no game run). The orchestrator's NYC figure diff at
  landing should show almost nothing (balloons are rare there).

## Estimate and builder
- **Similar:** T-7137 (same files' neighbours, +105/-184) took about 62 min from launch to landing with one review round
  (launches.jsonl, landings.jsonl); T-6544 (balloons both ways, Astra) 78 min.
- **This one:** about +90/-25 lines, most in service.rs and tests, about 15 app lines: **60-75 min**.
- **Builder: Gemini Neon** (the work is in sim/; the app part is four small mirror edits that must land with it).

VERDICT: simplest
