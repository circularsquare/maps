# T-5620 diagnosis: the 11 tests T-5490 switched off for a rail move (read-only, 2026-12-07)

Evidence: run-1 messages (artifacts/trainworld/scratch/rule-checks-on/run1.log), the code, one backtrace run of spread
t4941. No code changed. Neither suspect is a rail bug.

## The suspects
- **t5418_split_join (136.7 cm)**: the break is in the fixture, before any split. The same "piece 1 track 0 moved
  136.7 cm at (350.0, 1.7)" stops t5427_eased and t5474: all build `t5418_scene(1)`, whose `t5418_side_joined`
  re-lays the single's end by raw `Op::Edge` (`off = None`, side join), and `end_ops` (reroute.rs, T-5474) stores the
  end again with another taper. t5418_branch_split (123.8 cm) is the same fixture on scene 2. The splits and joins
  are checked by each test's own `assert_rails_kept` (1 cm), which passed in Stage A's full run.
- **spread t4941 and rebuild t5009 (300 cm each)**: E1 (a station's spread moves its own tracks), and the I3 check
  misses it. Both points sit at a spread station (t4941 track 2 at the island, (2000, 12.0); t5009 track 0 at
  (1000, 9.0) = slot +6 m plus a 3 m push). A track-count change on a piece carrying a spread works the spread out
  again in the same edit (`apply_spread_updates`, reroute.rs:130, T-5170), and the tests assert that new spread. I3
  exempts only an edit whose own op holds `Station`/`Spread`/`JoinSpread`/`MovePlan` (`moves_rails`,
  invariants.rs:310). Backtrace: t4941 breaks in a `TrackApi::run` from the test body, parts 2-3 (track 2 existed
  before); t5009 in the trial inside `set_parts_tracks`'s plan. The same false break shows on 8800 and dev builds
  (I3 runs there) for Add/Remove track or Double/Single at a spread station.
- **Fix**, one production file `sim/src/track/invariants.rs` (~20 lines): `EditProbe::before` keeps the stored
  spread of stations with pushes on `pieces`; `rails_kept` skips a point whose (piece, key, s) is in `[s0 - l0,
  s1 + l1]` of an old or new push of a station whose spread changed. Remove both ignores. Optional: then drop
  `moves_rails`' Station/Spread clause; widen R8 in docs/track-rules.md to name a track-count change.

## Per test
| test | kind | change |
|---|---|---|
| offset t5418_split_join, t5418_branch_split, t5427_eased | fixture re-lays by accident; subject keeps rails | in `t5418_side_joined` only: `a.w.invariants = false` around its apply (test_noted_clean drains the break first) |
| offset t5474_set_records | fixture + subject sets a half ease on purpose | `allow_invariant_breaks` |
| offset t5427_overfull_joint (1.3 cm) | subject: raw 1-13 mm ease bumps | `allow_invariant_breaks` |
| derived t4032 | raw `Tracks::new(2)` re-centres, on purpose | `allow_invariant_breaks` (or `tracks.widened(0, 1, rh)`, which keeps the rail) |
| anchor t4517 x2 | raw `Tracks::from_recs` (`off: None`) re-centres, on purpose | `allow_invariant_breaks` |
| capacity incremental_equals_global | fuzz `random_op` 6 (`Tracks::new`), on purpose | `allow_invariant_breaks` |
| spread t4941, rebuild t5009 | E1 the check misses | the invariants.rs fix |

## Overlap
T-5600 tree (station-compass: net.rs, net/edit.rs, world/ops.rs, save/tests.rs, scenes.rs): none. Track-split plan:
only 72-4b edits invariants.rs (I1 stored return, another function); no stage touches I3, spread or these tests. One
short run. Unproven until that run: t5427_eased and t5418_split_join passing with the fixture fixed.
