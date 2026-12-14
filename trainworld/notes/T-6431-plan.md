Size: about 70 min, one landing

**Call mid-build (orchestrator 18, 12-13, on the Code written review artifacts/trainworld/claude-reviews/t6431-code.md finding 1, PLAN CHANGE):** the pair limit in the sim is `TRACK_PITCH_M + SAME_S` (the lane cap's own bound), not a mirror of the app's `+ 0.05`. The sim has no Float32 rounding to allow for, this keeps the 1 mm invariant `check_strokes` asserts, and it removes the second copy of the app's constant.

# T-6431 plan: a line's drawn halves follow its routed rails at pair-to-single joins

Read-only plan, 12-13, against master d6e4c472b; nothing was run in the game or in cargo. I read her save with the
T-6416 reader (`artifacts/trainworld/scratch/t6416/twt7.py`) for the pieces at the five joins. Paths are under
`trainworld/sim/src/track/` unless they start with `trainworld/` or `app/`. Background: notes/T-6405.md "Day 511".

## What the save shows
- **LIRR Newark Heights, 4128 -> 2589 and 4127 -> 2578.** e2578 (double) - node 4924 - e4127 (quad) - node 2619 -
  e2589 (quad) - node 4925 - e4128 (double). Both quads have ways [2,2,1,1], both doubles [2,1], no stored node pairs.
  So "a pair meets a single" is a line drawn as a *pair stroke* on the double (`LINE_PAIR`, lane 255) meeting a
  *single-row stroke* on the quad (lane 0).
- **Line 4, 4108 -> 4109 at node 4914.** e4108 (double) meets e4106 (double) and two singles e4109 and e4113 that share
  e4106's centre line with base offsets of 0.75 m, so the two singles are 1.5 m apart, the reported gap. Both strokes
  lane 0.

## Cause
`line_polylines_in` (wasm/polylines.rs) draws each routed row by a stroke built from other rows' rails
(`stroke_groups`, `stroke_lead`, `sample_mid`), and the stroke can't follow every member:
1. **The pair stroke tops out at a pitch.** On e4128/e2578 the line runs on the quad's outer tracks (6 m out). The lead
   at that joint lies along the double (`leads_at`'s fan-in rule), so `lead_ends` moves *both* double rows' ends to
   +-6 m over `TAPER_M`. `sample_mid` clamps the lane at 1 (`TRACK_PITCH_M`), so the halves stay at +-2 m while the
   rows end at +-6 m: 4.0 m short on each side, both ways. The "centres 7.914 local units apart" in the T-6405 notes are
   6 m times NYC's scale, 1.32. The app already refuses such a pair for bare track (`pairLane` in
   app/src/map/networkEdges.ts, rails over 4.05 m apart); the line path has no such rule.
2. **Rows on one track with different moved ends share one stroke.** `stroke_groups` keys rows by piece, window and
   track (or "either track" on a shared double), not by where `lead_ends` moved their ends. Line 4 most likely has two
   rows on one e4108 track (say a run and a turn or terminal row), one moved toward e4109 and one toward e4113; the
   stroke takes `stroke_lead`'s rail (and its first other-key row as `other`), so the other row is drawn 1.5 m off.
   Step 0 confirms which rows.

## Simplest model and invariant
- **Invariant:** every routed row a stroke draws lies on that stroke: on one of its halves for a pair, on its line for
  a single-row stroke, at every point within 1 mm. Rows share a stroke only where their rails, moved ends included,
  draw the same line over the window; two rails pair only where they stay within a pitch (the app's 4.05 m) of each
  other.
- Each row's rail as moved is already the one source (`lead_ends`, `Rail::moved_to`); the stroke reads it rather than
  being repaired at joins. No app change: rows keep naming their stroke in `drawn_by`, and a row with no stroke draws
  itself as today.
- **Why nothing simpler:** a wider lane in the band record (up to 6 m) changes the app's Int16 record, the shader and
  `pairLane`, and still leaves cause 2. Never grouping a row with a moved end draws many rows twice at every turnout.
  Splitting a stroke at the lead's start needs a row drawn by two strokes, which `drawn_by` can't say.

## Step 0, about 10 minutes (one-off ignored cargo test in the worker's tree, deleted before the report)
`mend_tests::load_real` on `artifacts/trainworld/scratch/t6238/fetched/trainsworld-new-york-boblovespi-day-511.save`
(or her Downloads copy). For line 4 at 4108 -> 4109 and Newark Heights at both joins, both runs: each routed row's
key, window, `moved` bits and `off_at` at the joined end; its stroke group; the stroke's lead and `other` rows and
their `off_at` there; the stroke's lane at that end. Classify:
- (a) members of one stroke whose rails at the join differ by more than 1 mm, or a pair over a pitch apart: this plan;
- (b) the routed rows themselves don't meet (a routed I5 gap): stop and report; that is a routing or lead fault;
- (c) anything else: stop and report.

## Changes
- **wasm/polylines.rs `stroke_groups`:** a row's shape is its key plus its drawn offsets at both window ends (1 mm).
  Rows with the same piece, window and shape share a group. On a shared double (`shares_line_stroke`), the first two
  shapes on different keys over one window form one pair group when their rails stay within the pair limit at every
  `mid_chainages` sample; every other shape gets its own group.
- **wasm/polylines.rs `line_polylines_in`:** the stroke loop takes the pair's two rails from its group (no
  `find(... key != ...)` pick). `sample_mid` stays as it is: inside the limit its lane is exact.
- **The pair limit:** one named constant, `TRACK_PITCH_M` plus the app's 0.05 m, with a comment naming `pairLane` as
  the app's copy (two copies across the Rust/TS boundary; the report names them for the code health review).
- **docs/track-rules.md:** E19's row (T-6004) gains "only where their rails stay within a pitch and their rows' ends
  agree"; its check column adds the new test.

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `stroke_groups` | wasm/polylines.rs:573; def :341 | polylines.rs |
| `stroke_lead` | wasm/polylines.rs:587; def :362 | polylines.rs |
| `sample_mid`, `mid_chainages` | polylines.rs:592, :83; wasm/draw.rs:725 (preview, own rule, untouched); polylines_tests.rs:1043 | polylines.rs |
| `lead_ends` (moved rails) | polylines.rs:215 (`line_entries`), :419 | polylines.rs |
| `Rail::moved_to`, `Rail::ends` | drawn.rs:109; read by `off_at` drawn.rs:158 | drawn.rs |
| `shares_line_stroke` | polylines.rs:346; polylines_tests.rs:223, :1123, :1151; def compile.rs:335 | compile.rs |
| `LINE_PAIR`, `drawn_by` (app) | app/src/map/drawnJoins.ts:32; app/src/workers/railPolylines.ts:13, :159 | sim export |
| `pairLane`'s 4.05 m | app/src/map/networkEdges.ts:190 | app copy |

## Deletes
- The `other` pick in the stroke loop (`find` on a different key); a group carries its pair.

## What the player will see
Close in, where a line's two directions on a double fan out onto a wider piece's outer tracks, or two of its trains on
one track head for different tracks across a joint, the line is drawn on each track separately on that piece and meets
the next piece's line. Elsewhere, nothing changes. No control, rule or figure changes; trains are untouched.

## Not asked for
- Idea: the 4.05 m pair limit could reach the app from the sim through `draw_params` (wasm/snapshot.rs), so bare track
  and lines read one number. A refactor: a WASM build and typecheck more.

## Edit time
None per edit: `line_polylines` runs when lines are drawn. The pair test reuses the samples the stroke already takes.

## Derived state
None.

## Production files (for --files)
- trainworld/sim/src/track/wasm/polylines.rs#stroke_groups#line_polylines_in#stroke_lead
- trainworld/sim/src/track/params.rs (the pair limit, or a const in polylines.rs)
- trainworld/sim/src/track/wasm/polylines_tests.rs#check_strokes (and the new test)
- trainworld/sim/src/track/wasm/mend_tests.rs (the new ignored save test)
- trainworld/docs/track-rules.md (E19)

## Tests, done command, fixtures
Write first, run `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6431` on master's code; each must fail.
- **`check_strokes` (polylines_tests.rs) gains the invariant:** each routed row named by a stroke lies on it, every
  point within 1 mm (the half nearest it for a pair, as `paired_strokes_reach_both_rails_through_a_turn` checks, but on
  the row's own moved rail). Its "no stretch has two strokes of one line" assertion becomes "no two strokes of one line
  draw the same shape over one window" (rewrite, don't loosen). Every `check_i5` fixture then checks it.
- **New `t6431_a_line_fanning_onto_a_quads_outer_tracks_meets_it`:** `scenes::straight(2, ...)` with a quad drawn on
  from its end (ways [2,2,1,1]), side platforms on the quad (`TEMPLATE_SIDE`) so the line stops on the outer tracks,
  and a station on the double; one line both ways. Must show: `check_i5` passes; on master the double's pair stroke has
  lane 255 at the joint while its rows end 12 m apart.
- **New ignored `t6431_boblovespi_joins_meet`** (mend_tests.rs, `T6431_SAVE` or the t6238 copy, as T-6416's save test):
  the five joins (line 4 and Newark Heights, both runs) meet within 0.5 m on the drawn strokes.
- **Stop rules:** any other failing test (polylines_tests, t6004, t6364, t5852, t5833, t6405's y_junction checks): stop
  at the first, report test, expected, got, and which you think is right.
- **Done:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, the ignored save test once with
  `--ignored`, `node trainworld/checks/gates.mjs --change fix`.
- **Budget:** Rust tests; no game run (the save test covers the goal); the orchestrator may take one `play.mjs` read of
  `see.invariants()` on her save after landing.

## Estimate and builder
Gemini Neon. Similar: T-6004 62 min for the stroke groups, T-6405 two runs (10-13 min each). About 30 production
lines, one test helper extended, two new tests, Step 0: **60-75 min**. No overlap with T-6433 (route and spread) or
T-6432 (ribbon slots, app side).

VERDICT: simplest
