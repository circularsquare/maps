# Playtest 2026-12-12 evening (8800 on 2e4a73a90)

Files: newest save `Downloads\trainsworld-niigata-day-1.save` (18:24, this evening). No diagnostics from this evening: the
newest, `trainsworld-diagnostics (27).json`, is 17:01. Nothing in `git log 2e4a73a90..master` touches spread.rs,
across.rs, loops.rs, polylines.rs or networkLines.ts, so neither issue is fixed on master.

## 1. New two-side-platform station on single track shows "Redraw legacy station layout"

- Not in repeats.md or TASKS.md. Same kind of fault as T-5295 (12-03, free stations flagged legacy), which fixed only that path.
- Cause (from the code; not yet checked on her save): "legacy" is not stored. It is worked out from face bits:
  `Network::is_legacy_station` (sim/src/track/net/spread.rs) counts any anchored platform with no face sides as legacy,
  and the button shows when that is true (StationInspector.tsx `legacyTargets`, from `station_legacy`).
  `pick_plan` (sim/src/track/wasm/across.rs) still lays face 0 on purpose for a Side station on two-way single track (`[p, p]`).
  `is_looped_single` keeps that from counting as legacy only while the piece has one track. `with_loops` then lays the passing loop:
  the platforms end up on the loop's two tracks with face 0, and the station counts as legacy.
- Same fault, other paths: `pick_plan` with `!pick.room` (faces 0 on every lane) and the no-pointer path (`anchor_at`).
- Not something a track-simplify task removes: T-5537, T-5862, T-6107 and T-6111 are all closed, and no open track-simplify task touches faces.
- Proposed task: station-placement | Stations placed now are never legacy
  - Context: Her 12-12 (8800, Niigata save): a new Side station on two-way single track offers "Redraw legacy station
    layout". Legacy is guessed from face bits, and the passing-loop and no-room placements still lay face 0 (across.rs
    `pick_plan`). T-5295 fixed only free stations. notes/playtest-2026-12-12-evening.md.
  - Goal: Only stations from old saves offer the legacy redraw
  - Design note for the plan: decide whether to store legacy at load (old save level) or have every placement lay faces
    (side platforms on a loop face outward). Storing it means no face-bit rule can misfire again.

## 2. Line colour breaks where a two-platform station's tracks merge into single track

- Repeat of repeats.md "Drawn line routes have gaps / are not continuous" (T-5349 closed 12-08 on "seems good so far";
  T-5833 closed 12-08; T-4750 drew lines along single-lead links). T-5349's own note left "(b) mid-station gaps" open
  when it closed. Nothing open in TASKS.md covers it.
- Where it goes wrong: the sim's line rows are continuous at passing loops: I5 (`i5_breaks`,
  polylines_tests.rs `single_track_with_loops_joins_and_stands_on_its_rails`) checks this. So the gap comes from the app's
  drawing: networkLines.ts `linePoints`/`bandPoints` (the shift back off a rail "until double track's tracks part") or
  `windowPoints`, where the loop piece's per-track stroke meets the single's stroke at the node. clockInvariants.ts has no
  continuity check on the strokes the app actually draws. That missing check is why the class keeps coming back.
- Proposed task: track-rework | Line colour unbroken where loop tracks merge into single
  - Context: Her 12-12 (8800, Niigata save): at a passing-loop station's ends the line's two per-track strokes stop short of
    the single track with a gap and cap; "ive seen this in a bunch of cases". Sim rows join (I5); the app's networkLines.ts
    strokes don't. Repeat of T-5349/T-5833.
  - Goal: A line's colour is one unbroken stroke through every turnout, with an app-side check that fails on a gap
