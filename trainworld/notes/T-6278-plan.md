# T-6278 plan: exact daily lines size their fleet on each departure's own slot trip

Written 12-12 against master 6b5affd51 (T-6088 plans 4 and 5 landed: b3dbdd6e1, 5fed29fa7), read only; nothing was
run. Sim paths are under `trainworld/sim/src/track/`. Source: notes/T-6088-cousins.md, cousin A. First of the four
cousin landings (order and overlaps at the end).

## The cousins as one rule, and why they stay four landings
- **One invariant covers all four cousins: every trip a line draws is ready by its departure plus its slot's
  unvaried trip on its own kind of day (`LineSvc::trip_len_var(.., var 0)`), and every fleet and rate is sized on
  those same lengths.** timing.rs:15-16 already says "fleets keep the means".
- Each cousin breaks it in a different owner, so no shared code makes a combined landing simpler:
  - T-6278 (this): the exact daily fleet is sized on the Medium slot's trip for every departure (money.rs, schedule.rs,
    load.rs).
  - T-6279: a timed train on a line with no end wait (count and exact daily lines) runs past that length
    (timing.rs `floor`).
  - T-6280: weekend-pattern trips of a headway line carry the weekday end wait (service.rs `trip_len_var`).
  - T-6281: a saved weekend rate breaks it until an edit (load.rs `resettle`).
- Folding any two gives one run over 90 minutes, or ties a P2 fix to T-6280's "check first" gate. T-6280's check is
  folded into T-6279's step 1 instead (one save load, one extra print).

## Simplest model and invariant
- **Invariant: an exact daily line's fleet (cars bought, the timetable's "fleet needed", `ls.trains`) is at least
  the most trips it draws at once on either kind of day, with each departure's trip as long as its own slot's.**
- **Model: one owner, `Service::daily_fleet(net, l, row) -> u32`.** It calls `DailySchedule::fleet_needed` with a
  per-departure length: run r's departure at local second `sec` takes `trip_len_var(net, l, r, slot, 0)`. Here `slot`
  is `DailySchedule::slot_of(sec, lead, period_slot)`, the slot `lattice_deps_local` lays that departure out on
  (lattice.rs:412-413). The three callers read it and nothing else.
- `fleet_needed` takes `len: impl Fn(usize, u32) -> f64` (run, local second) in place of `trip_len: [f64; 2]`. Its
  terminal-stock and deadhead model stays as it is. A deadhead back (from `unmatched_arrivals`) takes the other run's
  length at the deadhead's own local second, the same lookup as a listed departure.
- **Why var 0, not the drawn variant:** variants are worked out at `retime`, after the settle that calls
  `sync_daily_rates`. A fleet read from variants would be stale in `ls.trains` after every retime. The slot's trip
  only changes when profiles do, and `sync_daily_rates` runs after each `update_scoped` (settle.rs:237-241, :252).
  T-6279 makes every timed trip of these lines ready within that length, so after both land the fleet is exact.
- **Why nothing simpler works:**
  - The longest slot's trip for every departure buys trains a quiet hour never needs.
  - Counting the peak of `hand_over`'s trips misses what `fleet_needed` charges on purpose: trains parked at an end
    overnight, and deadheads on unbalanced lists. It would also need a whole day of trips per read.
- **Two other copies this fold removes** ("one copy per rule"):
  - The daily lead, `0.25 x (run 0 + run 1 Medium durations)` clamped to 2 h, is in four places: lattice.rs:505,
    :558, load.rs:672, settle.rs:778. It becomes `LineSvc::daily_lead()`.
  - "slot of a daily departure" is in two places: lattice.rs:412-413 and daily.rs:120. It becomes
    `DailySchedule::slot_of`.

## Changes
- **daily.rs**
  - `fleet_needed` takes the length closure. Each departure, listed or deadhead, reads its own length,
    `.max(60.0)` as now. The arrivals fed to `unmatched_arrivals` use the listed departures' own lengths.
  - New `slot_of(sec, lead, period_slot)`. `slot_tph` uses it.
- **service/lattice.rs**
  - New `Service::daily_fleet(net, l, row)`: None-safe (0) for a line that is not ok or not daily.
  - New `Service::daily_fleet_most(net, l)`: the larger of the two rows, which is weekdays when `!has_weekend()`.
  - `lattice_deps_local`'s daily branch uses `slot_of`.
  - `demand_tph` and `lattice` read `daily_lead()`.
- **service.rs:** `LineSvc::daily_lead()`, beside `trip_len`.
- **wasm/money.rs `cars_needed_with`:** the daily branch is `w.svc.daily_fleet_most(&w.net, i)`.
- **wasm/schedule.rs `line_daily_deps`:** `fleet` is `daily_fleet_most`.
- **world/load.rs `sync_daily_rates`:**
  - `ls.trains` gets `daily_fleet(.., WEEKDAYS)` on every slot with a rate. It stays the weekday copy, as for every
    other line (settle.rs:506-507).
  - The lead comes from `daily_lead()`.
- **world/settle.rs `settle_weekend`:** the daily lead comes from `daily_lead()` (no other change).
- **docs/track-and-service.md** "Exact daily trains": the fleet sentence says each departure's trip is its own slot's
  (the busy hours' longer trips count).

## Deletes
- The three `trip_len(.., MEDIUM)` pairs: money.rs:617, schedule.rs:553, load.rs:679.
- The `wk`/`we` max copies: money.rs:618-620, schedule.rs:554-556.
- Four inline daily leads and one inline slot lookup.
- schedule.rs:608 (`trip0` for `spaced`, the return offset of a new even schedule) stays. It is not a fleet.

## Readers, from a search (owner in brackets)
- `fleet_needed` [daily.rs:139]: money.rs:618-619, schedule.rs:554-555, load.rs:680; tests daily.rs:521, :524, :527,
  :530, :532, :533 (they pass `|r, _| len[r]`; expected values unchanged).
- `ls.trains` of a daily line [load.rs:683 `sync_daily_rates`]: wasm.rs:693 (`line_rows`, the panel), edits.rs:1261
  (`line_car_value`), money.rs:437 (`line_train_cost`), schedule.rs:276, :366, :457, snapshot.rs:531; test
  daily.rs:512 (`expected_fleet` from `line_daily_deps[2]`: still equal where weekends are the weekdays').
- `line_daily_deps[2]` [schedule.rs:552]: app clockQueries.ts:57 (`lineDaily`, the timetable's fleet figure).
- The daily lead: lattice.rs:505 (`demand_tph`), :558 (`lattice`), load.rs:672, settle.rs:778. lattice.rs:601 is the
  non-daily lead (mix clamp) and stays.
- `period_slot[period_of(..)]`: lattice.rs:412-413, daily.rs:120.

## What the player will see
On an exact daily line whose busy-hour trips run longer than its midday ones (shared track, capacity delay in
the rush), the timetable's "fleet needed" and the cars bought count the extra train those trips need. Today the map
draws that train without anyone paying for it. Where the night's or evening's trips are shorter than midday's, the
figure can drop by one. Lines on uncongested track don't change. No new control or text, and no rule a player reasons
about changes, so no ack. Changelog `--area schedule --fix`: "Exact daily lines buy the trains their busiest hours
need; the timetable's fleet figure counted every trip at its midday length." Note: fixes a released bug.

## Edit time
- No new scan. `fleet_needed` is unchanged in size (at most 2 x 1440 departures, one sort per call). Each departure
  adds a `period_of` and a `trip_len_var`. It runs on the same calls as now: `cars_needed`, the panel read, and the
  settle's `sync_daily_rates` (daily lines only).

## Derived state
- `ls.trains` of a daily line, as now. It is written by `sync_daily_rates` after each profile update in the settle.
  It reads only profiles and stored departure lists, none of which `retime` moves.

## Production files
- `trainworld/sim/src/track/daily.rs#fleet_needed#slot_of#slot_tph#exact_daily_fleet_tracks_terminals_and_unbalanced_deadheads#exact_daily_fleet_counts_each_slot_trip`
- `trainworld/sim/src/track/service/lattice.rs#daily_fleet#daily_fleet_most#lattice_deps_local#demand_tph#lattice`
- `trainworld/sim/src/track/service.rs#daily_lead`
- `trainworld/sim/src/track/wasm/money.rs#cars_needed_with`
- `trainworld/sim/src/track/wasm/schedule.rs#line_daily_deps`
- `trainworld/sim/src/track/world/load.rs#sync_daily_rates`
- `trainworld/sim/src/track/world/settle.rs#settle_weekend`
- `trainworld/docs/track-and-service.md` "Exact daily trains"

## Tests
- **`exact_daily_fleet_counts_each_slot_trip`** (daily.rs, pure):
  - A two-way list where a train makes its next departure if the morning trips are 10 min, and misses it if they are
    20 min (morning trips 20 min, midday 10 min).
  - Expect one train more with the per-departure lengths than with 10 min for every departure, which is what master's
    Medium-only call gives.
  - Plus a deadhead case: an unbalanced list whose deadhead length now comes from its own time's slot.
- **`exact_daily_draws_no_more_than_it_bought`** (daily.rs, integration):
  - Fixture: copy `exact_daily_ignores_timed_partner_and_stored_moves` (daily.rs:552): two lines on one single-track
    edge, line S on counts with many trains in High and 1 in Medium, line E exact daily
    (`set_line_daily_mode(E, true)`).
  - Assert E's High round trip is longer than its Medium one, and that the most `line_trips(E)` drawn at once over a
    local day (draw <= t < end) is at most `line_daily_deps(E, false)[2]`.
  - Must fail on master. If master passes after 2 tries with different S counts, stop trying. Keep the pure test as
    the claim's test and report the fixture as not reproduced.
- Existing daily.rs tests stay green with their expected values.
- **Any other test that fails:** stop at the first one and report it (expected, got, your read).

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (budget row "Trip figures, sim": fleets move).
- `node trainworld/checks/gates.mjs --change fix`
- **Stop rule:** the orchestrator's NYC figure diff at landing compares with master in the same run. Expect 0 to the
  bit unless the NYC save has an exact daily line. Trips and rates don't move, only fleets and cars bought. Any
  rider or rate change on any line: stop and report it.

## Estimate and builder
- Similar: T-6088 plan 4 (sim fix, one owner routed through about 12 reads, two tests, docs). T-6197 27.4 min.
- This: about 60 lines over seven files, two tests, the full suite: **about 35-40 min**.
- **Builder: Claude Opus** (non-track sim code).

## Order and overlaps of the four landings
1. **T-6278 (this)** and **T-6279** can run at once: no shared file.
2. **T-6281** after T-6278, or beside it. Both touch world/load.rs (`sync_daily_rates` vs `resettle`) and
   world/settle.rs (`settle_weekend` lead line vs a new `stale_weekend_lines`): different functions, a trivial
   rebase. T-6281 and T-6279 both add an ignored test to wasm/mend_tests.rs (separate functions).
3. **T-6280** last, and only if T-6279's step 1 finds a line it applies to. It changes `trip_len_var`'s signature,
   which this landing's new call sites use.

VERDICT: simplest
edit time ok
derived state: ls.trains of daily lines, as now, rewritten with the profiles it reads
visible: exact daily lines' fleet figure and cars bought count busy-hour trips at their own length; no NYC change expected
