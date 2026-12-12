# T-6280 plan: a headway line's own weekend trips stand no weekday end wait

Written 12-12 against master 6b5affd51 (T-6088 plans 4 and 5 landed), read only; nothing was run. Sim paths are under
`trainworld/sim/src/track/`. Source: notes/T-6088-cousins.md, cousin C. The shared invariant of the four cousin
landings and their order are in notes/T-6278-plan.md.

**Gate: launch only if T-6279's step 1 lists a line.** T-6279's ignored count test prints, for NYC, Tallinn day 77 and
her Helsinki day 118, every headway line with its own weekends (`runs_own_weekend`) and an `end_wait` above 0 in some
slot (notes/T-6279.md). If none is listed, nothing in her saves meets this. File it as an ack ("a headway line with
passing waits and its own weekend headway could draw an extra weekend train"), or close it; that is the
orchestrator's call.

## The fault, from the code
- `end_wait` (service.rs:195) is the whole headways more a headway line's trains stand at an end, so its slowest
  timed train still makes its next departure.
  - It is sized over the weekday pattern in weekday headways (`end_waits`, timing.rs:454-495).
  - It is snapped to the weekday rate in `trip_len_var` (service.rs:396-404).
- Every trip is drawn with it (service.rs:923). That includes a line's own weekend trips: weekend-stretch departures,
  place `NO_PLACE` (lattice.rs:206-207), `Trip::row` WEEKEND (service.rs:934).
- Those trips run variant 0 (timing.rs:14-15) and so need no end wait.
- The weekend pattern's reverse offset leaves it out (`off_at`, lattice.rs:591). So a weekend train reaches the end
  off the weekend grid and misses the departure there. `hand_over` (uncapped for headway lines, plan 5) starts
  another train for it: more weekend trains than the weekend fleet (`rest_fleet`, lattice.rs:540-549).

## Simplest model and invariant
- **Invariant (T-6278's, on weekends): every trip is ready by its departure plus its slot's unvaried trip on its own
  kind of day.** For a headway line's own weekend trips, that trip has no end wait.
- **Model: `end_wait` belongs to the weekday pattern.** `trip_len_var` takes the trip's row and adds the end wait only
  on `WEEKDAYS`. A line whose weekends run the weekday pattern has row WEEKDAYS on weekend days too (its places are
  weekday places), so it keeps both its versions and its end wait there. Nothing else changes.
- **The weekend fleet stays sized on the round trip with the end wait** (`rest_fleet` lattice.rs:546,
  `weekend_counts_in` settle.rs:657). That fleet may hold one train more than the weekend trips draw, the same
  slack a headway fleet already has (`AUTO_SLACK`). Never fewer.
- **Why not size the weekend fleet on the shorter trip too:** `weekend_counts_in` also decides whether a line has its
  own weekends at all (`same_places` with the weekday counts, settle.rs:659). A shorter trip there would give a
  headway line at 100% fewer weekend trains than its weekday ones, so it would get its own weekend pattern without the
  player asking. Keeping the decision on one trip is simpler. The lie goes in DECISIONS.md.
- **Why nothing simpler works:** putting the end wait into the weekend reverse offset as well would make weekend
  trains stand a whole weekday headway at an end for nothing, on a weekend grid it doesn't divide.

## Changes
- **service.rs**
  - `trip_len_var(.., row)`: the end wait only when `row == WEEKDAYS`.
  - `run_deps_with` passes the trip's row; `row_of_place(place)` is already worked out for `Trip::row`.
- **Callers that pass WEEKDAYS** (their weekday value is the longest, or the key of both):
  - service.rs:836 (`reach`, an upper bound for the window);
  - service/eras.rs:231 (`trip_lens`);
  - service/tripkey.rs:84 (the weekend value is a function of the same words);
  - wasm/kept.rs:463 and wasm/service.rs:133 (the renderer's per-profile trip seconds).
  - Plus T-6278's new `daily_fleet` call (exact daily lines have no end wait; pass the departure's row).
- **App check, read only:** confirm that the profile table's trip seconds are not used to end or place a drawn trip.
  A trip's own `end` (wasm/service.rs:156) is what ends it. Readers: app/src/workers/clockMain.ts:634,
  stateRowsPhases.ts:128, clockDemand.ts:253. If one does, stop and report.
- **docs/track-and-service.md** (T-3346 stage 2, "Round trips on the trains' own waits"): the end wait is the
  weekday pattern's; a line's own weekend trips stand none.
- **DECISIONS.md** (track and service): the weekend fleet of a headway line with an end wait is sized with it, so it
  may hold a train its weekend trips don't draw.

## Deletes
- None.

## Readers, from a search (owner: `LineSvc::end_wait`, written by `timing::own_ends` timing.rs:435, kept by build.rs:656)
- `trip_len_var`: service.rs:836, :923; eras.rs:231; tripkey.rs:84; kept.rs:463; wasm/service.rs:133.
- `end_wait` directly:
  - service.rs:397, :414 (`round_trip_at`, weekday round trip, unchanged);
  - timing.rs:230 (cluster key), :425-435, :555, :588, :697 (weekday timing, unchanged);
  - gap_pass.rs:547 (key);
  - build.rs:631, :656.
- Weekend fleet on the round trip, unchanged: lattice.rs:546 (`rest_fleet`), settle.rs:657 (`weekend_counts_in`),
  settle.rs:229-231 (`drawn_trip`).

## What the player will see
On a headway line with passing waits that runs its own weekend headway, weekend trains turn at the ends on the
weekend timetable. Today an extra train can appear for a trip when one reaches the end just after its departure. The
weekend train count can't go above what the line has, and may stay one under it. Weekdays, and lines whose weekends
match their weekdays, don't change. No new control or text, no ack. Changelog `--area schedule --fix`: "Lines on a
headway with their own weekend headway no longer draw extra trains on weekends." Note: fixes a released bug.

## Edit time
- None: one comparison per trip.

## Derived state
- None new.

## Production files
- `trainworld/sim/src/track/service.rs#trip_len_var#run_deps_with#reach`
- `trainworld/sim/src/track/service/eras.rs#trip_lens`
- `trainworld/sim/src/track/service/tripkey.rs#pairing_words`
- `trainworld/sim/src/track/wasm/kept.rs#meta_rows_of`
- `trainworld/sim/src/track/wasm/service.rs#profile_meta_whole`
- `trainworld/sim/src/track/service/lattice.rs#daily_fleet` (after T-6278)
- `trainworld/sim/src/track/timing/tests.rs#own_weekend_trips_stand_no_end_wait`
- `trainworld/docs/track-and-service.md`, `trainworld/DECISIONS.md`

## Tests and done command
- **`own_weekend_trips_stand_no_end_wait`** (timing/tests.rs, not ignored):
  - Fixture: `headway_locals_make_their_next_departure`'s 10/30 case (timing/tests.rs:393), which has an end wait,
    with the local's weekends at 50% (`Op::Weekend`, as `own_weekends_run_the_slot_timetable` does at :337).
  - Over a local Saturday, the most local trips drawn at once outside one round trip after a stretch start is at most
    the weekend fleet (`rest_fleet`'s trains at that slot). Every weekend trip's `end - draw` equals its
    `trip_len_var(.., 0, WEEKEND)` or its next departure.
  - Weekday trips are unchanged to the bit against master.
  - Must fail on master; if master passes, stop and report.
- **Any other test that fails:** stop at the first one and report it (expected, got, your read).
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
- `node trainworld/checks/gates.mjs --change fix`
- **Stop rule:** the orchestrator's NYC figure diff at landing compares with master in the same run. Expect 0 to the
  bit, because NYC has no own weekends.

## Estimate and builder
- Similar: T-6088 plan 4 and plan 5 landings (sim, one rule routed through its readers).
- This: one parameter through six callers, one test, an app read, docs: **about 35 min**. If the gate stops it, the
  orchestrator's call only.
- **Builder: Claude Opus** (non-track sim code).

VERDICT: simplest
edit time ok
derived state: none
visible: own-weekend headway lines with passing waits draw no extra weekend trains; nothing on her current saves unless T-6279's step 1 lists one
