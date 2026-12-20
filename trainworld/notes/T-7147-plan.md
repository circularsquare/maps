# T-7147 plan: lines drawn on a double's own rails, not its piece's centre line

**Call made mid-build, her 12-19:** "E19: okay / r38: okay": both rule wordings in landing 2 (T-7156) are approved as written below.

**Call made mid-build, 12-19 12:07 (orchestrator, answering t7147's question 1):** Take A: the shader shifts along across, so t7087's expected value becomes what projecting onto across gives (a 1.3 mm change on a tilted S-curve). Say in your report which assert changed, old and new value, and why. No other expected results change without asking. Question: "In t7087_crossover_row_sends_host_middle (polylines_tests.rs:1029), projecting (host_mid - p) onto across = [-ty, tx] (per T-7147-check.md item 5) gives -0.87170 m at s=35.0 on the 100 m S-curve crossover vs -rail.off_at(s) = -0.87300 m (diff 0.0013 m > 1e-3 tol) because the S-curve rail tangent is tilted ~3.1 deg from the centre line (cos 3.1 deg = 0.9985); endpoints match to 1e-6. Options: (A) update t7087 expected value to rail.double_mid_from(p, across, host_mid) per the plan (keeps projecting onto the exact shader across vector), or (B) project onto centre_at left normal [-sin, cos] in do"

**Call made mid-build, 12-19 12:31 (orchestrator, to t7147):** Diagnosis (notes/T-7147-diagnosis.md in your tree): the shared-middle code is right; your three failures were test setup and the approved t7087 value, and polylines_tests now passes as the tree stands (the [3,3,3] two-way setup passed). No more expected-value changes. Next: fix the stale t7087 comment that still says it sends -off_at; then run the full agent_cargo.py test, the two ignored real-save checks and the rest of the L1 done list in the plan, gates.mjs, and report. The general rule holds: ask before changing any expected result, loosening or skipping a check, or changing a rule; fix everything else and carry on.

**Call made mid-build, 12-19 13:00 (orchestrator, answering t7147's question 1):** Cores are held by another tree's long-running game checks; I've asked it to free them. Keep retrying play.mjs for the zoom sweep (Tashkent and Mestre, every 0.2 zoom from 14 to 18); it is required for a line-drawing change. If it still can't start in 15 minutes, report Fate: left with the sweep named as what's left. Question: "All Rust tests (17 passed + t6592_real_saves_two_track_strokes passed), typecheck, 3 TS tests, WASM build, and gates.mjs --change fix are green. Only the game zoom sweep on Tashkent and Mestre saves remains, but play.mjs reload/sim on :6134 has timed out waiting for 3 free cores 5 times in a row (~14 min). Should I keep retrying play.mjs reload, or are cores stuck / should I report with Fate: left for the zoom sweep?"

**Call made mid-build, 12-19 13:16 (orchestrator, answering t7147's question 2):** (A): finish the zoom sweeps (every 0.2 zoom from 14 to 18) on both saves and report L1 done. Name both remaining gaps in the report with their pieces and shared_mid values (Tashkent e=11 -> e=12 at node 15, 4.00 px; Mestre 8113 -> 8111 at node 10185, 5.00 px) as T-7156's wide-double work (PAIR_COVER_M), so it can test against them. Question: "Hit the plan stop rule on both real saves (verified via WASM + play.mjs on Tashkent): (1) Tashkent Line 2 Mirabad SW 4.00 px banner stays: pieces e=11 (4-track, PAIR k=2+3 lane=2.50=10 m, shared_mid=0) -> e=12 (4-track, PAIR k=2+1 lane=1.00=4 m, shared_mid=0) at node 15. Both have shared_mid=0; the 4.00 m gap is 7 m midpoint jump minus 3 m allowance because e=11 pairs two tracks 10 m apart (L2 PAIR_COVER_M=7 m will unpair e=11). (2) Mestre Line 5 pieces 8113 -> 8111 at node 10185: 8113 is a 2-track piece (rails 10 m apart) meeting 4-track 8111; L1 drops 8113 shared_mid from -16.00 m to -4.999 "

**Call made mid-build, 12-19 13:36 (orchestrator, to t7147):** review findings: artifacts/trainworld/claude-reviews/t7147-code.md (PASS). Before landing: (1) rewrite t7025_rows_send_shared_middle's two stale expectations (polylines_tests.rs ~896-897 and ~930) to the double's two-rail mean at the joint, as the plan says, hard-coded like t7147_station_single's +2 m; this expected-value change is approved by the orchestrator. (2) Orchestrator call on the low PLAN CHANGE: end_double falls back to every double at the node only when the track has no linked ends at all (not when it continues onto a single or 3+ track piece). The wide-double gaps (Tashkent node 15, Mestre node 10185) stay T-7156's. Then agent_cargo.py test, gates.mjs, and report.

**Call made mid-build, 12-19 14:41 (orchestrator, to t7156):** Orchestrator: t7147_pushed_apart_double_pairs_only_where_one_stroke_covers has failed 3 runs in a row; please don't run it a 4th time until you know which side is wrong. The failing row spans x 800 to 905, which starts at S0's platform (station at 800), so its piece is probably a station piece, not a plain 4 m double. Before the next run, read that row's piece (edge_tracks, whether a station or platform sits on it, the rails' actual spacing there) and write the answer in your Before rerun section. If the piece is a station's or its rails are wider than PAIR_COVER_M, narrow the test's 'plain double' filter to match what the plan means (that is test setup, fine). If it truly is a plain double under 7 m that doesn't pair, the code is wrong: fix the code. If neither fits, stop and report the row and your reading instead of another run.

**Call made mid-build, 12-19 14:54 (orchestrator, to t7156):** Review findings: trainworld/notes/T-7156-review.md (on master). Mid-build call on its PLAN CHANGE (finding 2): keep her approved E19 wording; cut rows where the gap crosses PAIR_COVER_M (extra breaks in cut_rows), so a plain 4 m double beside an island's spread still pairs and only the part wider than 7 m draws one row per track. Change the renamed test to assert exactly that (plain part of the 2500-5500 piece paired, spread part unpaired). Fix finding 1 (end_meets_multi fades only when the linked list is non-empty and every linked end is 3+) and finding 3 (build end_deltas from has_end_fade). Then run everything your report listed as pending after review (agent_cargo.py test, t6592_real_saves_two_track_strokes --ignored, wasm, strokeWidth.test.ts, the zoom sweeps on Tashkent, Mestre and her three Warsaw spots, gates.mjs --change fix) and report. General rule for the full run: fix your own code and carry on; ask before changing any other test's expected result, loosening a check or changing a rule.

**Call made mid-build, 12-19 15:00 (orchestrator, answering t7156's question 1):** Orchestrator answer: (A). Her approved E19 and this task's rule settle it: tracks close enough for one stroke to cover both (gap <= PAIR_COVER_M) draw as one shared stroke, wider ones draw one row per track. Update t6592_four_track_line_on_two_tracks_is_one_stroke to assert shared where the window's gap is <= PAIR_COVER_M and not shared where it is wider, and say in your report which windows changed and why. Keep its other assertions as they are. Question: "In t6592_four_track_line_on_two_tracks_is_one_stroke (polylines_tests.rs:528), four_track_with_station_tracks(2) has an island station on scene.main pushing inner tracks 1 and 2 to 10 m apart over [1348.584, 1481.966]. With PAIR_COVER_M = 7 m and cut_rows cutting at 7 m (per the mid-build call), that >7 m spread stretch is unpaired while the plain 4 m stretches on scene.main pair; line 528 still asserts shared for every neighbouring window regardless of gap. Options: (A) update line 528 to assert shared when the window gap <= PAIR_COVER_M and !shared when > PAIR_COVER_M (matching E19 and t7147"

**Call made mid-build, 12-19 15:22 (orchestrator, answering t7156's question 2):** Orchestrator answer: (A). It is the same rule as the rest of this task (E19): a crossover only folds into a pair stroke where the two rails it joins are within PAIR_COVER_M, so a crossover between rails wider than that draws as its own single stroke. Decide it with the same gap measure cut_rows uses (the host rails' gap at the crossover's ends), not a second formula, so the two can't disagree. Keep mend_tests in sync, add one test showing a crossover between a 10 m spread double draws unbroken with no I5 banner, and rerun the Tashkent sweep to confirm the pinch NE of Mirabad is gone. Question: "On Tashkent, Mirabad junction (piece 0) now has no Y and node 15 (4 px banner) is gone, but unpairing 10 m island double piece 21 exposed a crossover bug on piece 27 (80.64 m crossover spanning piece 21 and its neighbour): pass 1 splits piece 27 at the host joint s=43.79, and without a host-host pair on piece 21, stroke_groups pairs [0,43.79] with host k=0 (lane 0.63..0) and [43.79,80.64] with host k=1 (lane 1.75..1.05). That causes 2 red I5 banners (parted rails 2.53 m at 27->27; drawn gap 4.98 px at 27->21 where paired crossover sends shared_mid=0 vs unpaired piece 21 -4.98 m) and a visible "

**Call made mid-build, 12-20 04:52 (orchestrator, answering t7156's question 1):** Orchestrator: yes. If invariants() is [] on master and the z14-18 sweep (every 0.2) on her Tashkent save shows no drawn-gap banner and no width jump or gap at piece 15, the task is done by earlier landings: write the evidence in notes/T-7156.md (which landings fixed it), leave sim and the changelog alone, put the sheet in artifacts/trainworld/scratch/t7156/, run gates.mjs --change docs, and report Fate: done naming those landings. If anything still shows, report it with the frame and stop. Question: "T-7147 L1/L2 and check fixes are already landed, plus T-7188 and T-7174. Tashkent tw.invariants() now returns [] on unedited HEAD. I propose verification only if the z14-18 piece 15 sweep looks clean, recording evidence in notes, running requested checks, leaving sim and changelog alone. Is that right? Review folder is outside writable scope so I propose scratch/t7156 for the sheet for you to copy to review."

Planner p7147, 12-19, against master ed585c2ae. Nothing here was run. Paths are under `trainworld/` unless they say otherwise.

## For Anita first
- **Two landings, not one** (about 130 min together, over the 90 min cap). L1 is T-7147 as filed (Mestre, Amir Timur, the
  Mirabad banner). L2 is a new task, {after:T-7147}: "Wide doubles draw a line on each track". The Y at the Mirabad
  junction needs L2 (piece 0 is a 12 m double), so T-7147's goal drops "no Y at the Mirabad junction" and L2 takes it.
- **Track rules: 0 added, 0 removed, 2 rewritten, both in L2** (L1 changes none: drawing on the middle of the two rails is the
  only reading of R38's "inside the pair's stroke").
  - E19 (29 words): "Where a line runs on two neighbouring tracks of a built piece, close enough for one stroke to cover both, it is drawn as one stroke down their middle."
  - R38 (30 words): "Each track draws at its true offset, one width per view, zoom and kind; a line on or off a double shifts toward its middle, still covering its own track."
- **What "close enough" works out to: 7 m between the rails**, not "pitch plus a line width". A pair stroke is narrowest
  (one line width) at the zoom where doubles start to spread, where 4 m is 4/7 of a line width, so one line width is 7 m
  there. Ordinary 4 m doubles keep their one stroke at every zoom; island stations (10-13 m) and her 12 m Tashkent double
  draw a line per track.
- **A look she may not have pictured (L2):** at an island station, at middle zooms, the line now widens to reach both
  platform tracks (rail to rail) instead of one line width down the platform. Zoomed in it is a line on each track. Her
  12-19 call asks for this ("one stroke per track if they would not cover the track visually").
- Goals: none made less true. Goal L3 ("Lines get as close to covering their own track as they can") is the rule this
  follows. Goal L1 ("A line's width depends only on how many lines run beside it"): the widening at island stations is the
  parting a double already has (strokeWidth.ts WIDTH_CHANGES "parting"), now also on wide doubles, so it is no less true.

## Simplest model and invariant
- **Invariant: a line's drawn middle on a double is the mean of that double's two rails, from their own offsets.** The sim
  sends `shared_mid` as the metres from the row's own rail to that middle, so a pair stroke (already on the middle) sends 0
  and a row on one rail sends half the gap to its partner. Nothing measures from a piece's centre line, which is only
  where tracks were first laid (R3 leaves rails put when tracks are deleted).
- **L2 adds: one stroke covers a double only while it can.** The map's spread never draws a double narrower than its own
  rails (`lineSpreadPx` floor: the gap minus one line width). That one floor caps how far a row is pulled toward the middle
  (`lineShiftPx` already derives the pull from `lineSpreadPx`), and the sim pairs rows only where the floor never binds
  at any zoom, which is 7 m (`PAIR_COVER_M`, 1.75 pitch).
- **Why nothing simpler:** a cap on the pull alone at Mestre (T-7138's fix 1) leaves the two-track branch and `sample_mid`
  measuring from the centre line, so Amir Timur stays on one track. Sending 0 past 7 m from the sim instead of the floor makes
  a jog where a station spread ramps through 7 m. Keeping 26 m pairs and only flooring the spread draws one solid band
  between a 12 m double's rails at z16-18, which her 12-19 call turned down.

## L1 (T-7147): one middle
- **sim/src/track/drawn.rs**
  - New `Rail::double_mid_from(point, m)`: metres along the rail's left normal from its drawn point to world point `m`
    (divided by `k_at`). The one way every branch measures.
  - `shared_mid_at`, three branches, each "middle of the two rails minus my own point":
    - 2-track piece: the middle of this piece's two rails at `s`, so `(off_other - off_self) / 2`.
    - Crossover single whose hosts are doubles: the host double's two rails at the host chainage (`net.crossover(e)` spans),
      not the crossover's own centre line.
    - 1-track piece meeting a double: at the joint, the middle of the double its track continues onto (`linked_ends`; with
      none, or several doubles, the double with the rail end nearest the single's end), faded over `SHARED_MID_FADE_M` as now.
    - 3+ tracks: 0, as now.
  - `end_meets_double` becomes `end_double(end)`: which double and slot it meets, so `line_chainages`' fade knots and
    `shared_mid_at` use one answer.
- **sim/src/track/wasm/polylines.rs**
  - `Rail::sample_into`: work out the partner rail (2-track), host rails (crossover) or joint middles (single) once per
    call, not per point.
  - `sample_mid`: `shared_mid` is 0 at every point (the stroke is the middle); `two_track` and `rail_off` go.
  - `line_polylines` doc: "`shared_mid` is metres left toward the middle of the double's two rails".
- **Tests (sim/src/track/wasm/polylines_tests.rs)**
  - New `t7147_off_centre_double_draws_on_its_middle`: lay a quad by `add_route`, delete two neighbouring tracks with
    `delete_tracks` (her Tashkent path, tracks left at -6/-2), run a two-way line on it. The pair stroke's points lie on the
    two rails' mean and send 0; a one-way line's row on one track sends half the gap toward the other track.
  - New `t7147_station_single_pulls_to_the_double_it_meets`: a single spread far off its centre line by a station
    (Mestre: `run(2, ...)` shape with a single end at the station), meeting a double. At the joint its `shared_mid` equals the
    double rail's half gap toward that double's middle, never its own offset.
  - `t7025_rows_send_shared_middle` and `t7087_crossover_row_sends_host_middle`: their expected values become "middle of
    the two rails minus own point". On their symmetric fixtures the numbers stay; if one moves, stop and report it.
- **docs/track-rules.md**: R38's check column adds the two new tests (rule wording unchanged in L1).

## L2 (new task): wide doubles draw a line on each track
- **sim/src/track/params.rs**: `PAIR_COVER_M = 1.75 * TRACK_PITCH_M`, the widest gap a pair stroke covers at every zoom.
- **sim/src/track/wasm/polylines.rs**: `PAIR_LIMIT_M` goes; `pair_fits` uses `PAIR_COVER_M`.
- **sim/src/track/wasm/snapshot.rs `draw_params`**: appends `PAIR_COVER_M` (readers below take it by index).
- **app/src/map/strokeWidth.ts `lineSpreadPx` and `LINE_SPREAD_GLSL`**: spread is at least the gap minus one line width
  (`W`, already passed), before the ribbon factor. CPU and GLSL twins change together.
- **Tests**
  - strokeWidth.test.ts, the T-5878 pair-cover proof: runs at lane 1 and at `PAIR_COVER_M` / pitch, read from
    `TrackApi.draw_params()` with WASM loaded as ghostLocal.test.ts does; both cover in all four views, and the floor never
    binds at either. If 1.75 misses in a view, stop and report the view and the miss.
  - strokeWidth.test.ts, the T-7025 block: adds lanes 2.5 and 3 (an island, her 12 m). Each row's stroke covers its own rail
    at every zoom 9-20, and two rows' outline still equals the pair's outline.
  - polylines_tests.rs `t6004_pushed_apart_double_is_one_stroke_on_the_middle` becomes
    `t7147_pushed_apart_double_pairs_only_where_one_stroke_covers`: same fixture (lanes 1 to 2.5); the spread piece's rows are
    one per track, not paired, each sending half its gap; the plain double pieces still pair.
  - mend_tests.rs `t6592_real_saves_two_track_strokes` takes `PAIR_COVER_M`; 0 unpaired stretches still holds.
- **docs/track-rules.md**: E19 and R38 rewritten as above; E19's check column renames the t6004 test.

## Readers, from a search
| Thing | Owner | Readers |
|---|---|---|
| `shared_mid_at` | drawn.rs:204 | polylines.rs:54 (`sample_into`, the only caller) |
| `end_meets_double` | drawn.rs:191 | drawn.rs:100, :104 (`line_chainages`), :219, :220 |
| `SHARED_MID_FADE_M` | drawn.rs:56 | drawn.rs:100-105, :219-220; polylines_tests.rs:850, :904, :993, :999, :1015, :1027 |
| `sample_mid` | polylines.rs:81 | polylines.rs:1077 |
| `shared_mid` point column | polylines.rs:54, :105 | railPolylines.ts:202-217 (`mid`) to `a_rail_off`: rendererShaders.ts:354, :499-500; drawnJoins.ts:77-78; pick.ts:218-219; oneWayMarks.ts:475; tests polylines_tests.rs:899-900, :931, :1022-1029 |
| `PAIR_LIMIT_M` | polylines.rs:554 | polylines.rs:627 (`pair_fits`); mend_tests.rs:731, :782, :833; polylines_tests.rs:289 |
| `pair_fits` | polylines.rs:619 | polylines.rs:857 (`stroke_groups`) |
| `lineSpreadPx` | strokeWidth.ts:153, :158 | bandConstants.ts:481, :485 (`lineShiftPx`); drawnJoins.ts:74; rendererShaders.ts:304; strokeWidth.test.ts:92, :205, :227-228, :587, :763-764, :779, :1044; bandConstants.test.ts:180, :234 |
| `lineShiftPx` | bandConstants.ts:467, :483 | rendererShaders.ts:354, :1561; drawnJoins.ts:78; pick.ts:218-219; oneWayMarks.ts:475; networkEval.ts:351 |
| `draw_params` | snapshot.rs:267 | trackStrokes.ts:424 `setDrawParams`; clock.worker.ts:285 |

## Deletes
- L1: `sample_mid`'s `two_track` and `rail_off`; `end_meets_double` (folded into `end_double`); the "-off_at" doc wording.
- L2: `PAIR_LIMIT_M` and its `TRACK_PITCH_MAX_M + PLATFORM_STRIP_M` sum (the `TRACK_PITCH_MAX_M` and `PLATFORM_STRIP_M`
  imports in polylines.rs go if nothing else there reads them).

## What the player will see
- L1: at middle zooms a line on a double left off its centre line (after deleting two tracks of a quad, or through a station
  spread) covers both its tracks instead of only one; no sideways jog where a single meets a double at a station edge, as
  at Venezia Mestre; Line 2 at Amir Timur draws on both tracks. Ordinary doubles look exactly as now.
- L2: on a double wider than 7 m (island stations, her 12 m Tashkent double) each track's line stays on its own track; at
  middle zooms the line reaches from rail to rail instead of one line width between them, and zoomed in it is a line on each
  track. 4 m doubles are unchanged.
- One changelog fix item per landing (map), no new player text.

## Not asked for
- Should a line cover the whole width of its rail, not only the rail's middle line, at middle zooms? Today's proof (and
  this plan) count a rail covered when its middle line is inside the stroke; covering the full rail would make every double
  a little wider at z15-16.
- Idea, no question needed: with the L2 floor, two single rows draw exactly a pair stroke's outline at every lane (the T-7025
  test shows it), so pair strokes could go entirely. That would delete `stroke_groups`' pairing, `sample_mid` and the pair
  allowance in the drawn check. Too big for this task (ribbons, crossover absorption and the pale band read pair rows); worth
  its own refactor task.

## Edit time
- No whole-world scans. L1 adds one partner `off_at` per sampled point on doubles and a node lookup per row end on singles,
  in `line_polylines_by`, which already runs per changed line. L2 adds one `max` in the shader and nothing per edit.

## Derived state
- None. Everything is worked out from the stored tracks on each read.

## Production files
- L1: `sim/src/track/drawn.rs#shared_mid_at#end_meets_double#line_chainages#double_mid_from`,
  `sim/src/track/wasm/polylines.rs#sample_into#sample_mid#line_polylines`,
  `sim/src/track/wasm/polylines_tests.rs#t7025_rows_send_shared_middle#t7087_crossover_row_sends_host_middle#t7147_off_centre_double_draws_on_its_middle#t7147_station_single_pulls_to_the_double_it_meets`,
  `docs/track-rules.md`.
- L2: `sim/src/track/params.rs#PAIR_COVER_M`, `sim/src/track/wasm/polylines.rs#PAIR_LIMIT_M#pair_fits`,
  `sim/src/track/wasm/snapshot.rs#draw_params`, `app/src/map/strokeWidth.ts#lineSpreadPx#LINE_SPREAD_GLSL`,
  `app/src/map/strokeWidth.test.ts#*`, `sim/src/track/wasm/polylines_tests.rs#t6004_pushed_apart_double_is_one_stroke_on_the_middle`,
  `sim/src/track/wasm/mend_tests.rs#t6592_real_saves_two_track_strokes`, `docs/track-rules.md`.
- Read only: `net/conns.rs` `linked_ends`, `compile.rs` `crossover`, `app/src/map/bandConstants.ts` `lineShiftPx`.

## Done, fixtures, budget
- Both: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`; the same with
  `t5531_real_saves_hold_invariants -- --ignored --nocapture` and `t6592_real_saves_two_track_strokes -- --ignored --nocapture`
  (new I5 breaks there are real: report them); `npm run check --prefix trainworld/app`;
  `npm --prefix trainworld/app run test:ts -- src/map/strokeWidth.test.ts` (and `bandConstants.test.ts`,
  `drawnJoins.test.ts`); `agent_cargo.py wasm`; `node trainworld/checks/gates.mjs --change fix`.
- Game run, her saves (docs/test-scenes.md "Her saves"; add both rows if missing):
  `artifacts/trainworld/scratch/d-tash/trainsworld-tashkent-day-1.save` (Amir Timur, Mirabad junction node 1, Mirabad SW
  end) and `artifacts/trainworld/scratch/orchestrator/na-1219/north-america-day-861.save` (Venezia Mestre, pieces 8113/8111).
  Zoom sweep every 0.2 from z14 to z18 at each spot, one sheet per spot, master's frames beside them.
- Stop rules, against master's banners on the same saves in the same run (Line 5 at Mestre 16.00 px, Line 2 at Mirabad SW
  4.00 px): L1 is done when both are gone and no new drawn gap or parted rails appears; if one stays, stop and report its
  pieces and the two ends' `shared_mid`. L2 is done when the Mirabad junction sweep shows Line 2 on each of piece 0's tracks
  with no Y, and the strokeWidth proofs pass.
- Budget: "Trip figures, sim" without `--full` (no routes or capacity move) plus one game run for the sweep; no benchmarks.

## Estimate and builder
- Similar: T-7025 (same functions, +263 -98 lines, 115 min with three reviews), T-7087 (+118 -28, 93 min).
- L1: about 140 lines, **70-80 min**, Gemini Neon.
- L2: about 90 lines plus the shader twin and test, **55-65 min**, Gemini Neon (check worker_allowlist.py allows its
  `test:ts` form; if not, Claude Sonnet).

VERDICT: simplest (for these two landings; dropping pair strokes entirely would be simpler still, as its own refactor)
