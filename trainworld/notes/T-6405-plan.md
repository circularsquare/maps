# T-6405 plan: where a line's pieces join, its drawn rails meet

Task: TASKS.md T-6405 [P3] {L:track-drawing}. Found by T-6402's live checks 12-13 (notes/T-6402.md): on the real NYC
save the dev pill reported six "parted" drawn-join breaks: N (pieces 714/715) 0.92 m, PATH (867/868) 1.18 m, Ronkonkoma
Branch (683/998) 0.55 m, each in both directions. They are the same on master (claude-reviews/t6402-review.md).
Rule rows: track-rules E19 (a line over a double is one stroke on its middle), R37, R38. Written against master
6b0f778fb. Paths are under `trainworld/` unless they start with `sim/src/track/` (written `sim/`) or `app/src/` (`app/`).
Nothing here was run.

## What the check measures (read)
- The figure is not the routed-row I5 (`i5Breaks`, railPolylines.ts). It is `drawnJoinBreaks` (app/map/drawnJoins.ts),
  which T-6364 added. For two consecutive rows of one chain, `drawnEnd` takes the end of the stroke span that draws each
  row. The "parted" end is that stroke end plus the normal times the half the shader parts it by:
  `lane / 255 * HALF_GAP_M`. `HALF_GAP_M` is `TRACK_PITCH_M / 2`, 2 m, from `draw_params`.
- A row drawn by itself (lane 0) ends exactly on its own rail, so a parted gap needs a stroke that is not on its rails.
- **Lead from the code (H1): the pair lane is clamped at one track pitch.**
  - Pair stroke row: `sample_mid` (sim/wasm/polylines.rs) sends `lane = (gap / TRACK_PITCH_M).clamp(0, 1)`.
  - So where a pair's two rails lie farther apart than 4 m, its halves stand 2 m either side of the middle while the
    rails stand gap/2 out.
  - Two pairs meeting both clamp alike, so they still join. That is why T-6364 found wide doubles' "ends fine".
  - A clamped pair meeting a row that draws itself on its real rail leaves a step of (gap - 4)/2 m. The self-drawn row
    can be on a station's spread piece, a planned track, 3+ tracks, or a lone row.
  - The figures fit rails 5.1, 5.8 and 6.4 m apart at those joins. Both runs report alike, one per half of the pair.
- **Why the pair is there at all: two owners of one rule.**
  - The track is drawn by `pairLane` (app/map/networkEdges.ts). It already refuses to draw two rails as one stroke when
    they lie more than `2 * HALF_GAP_M + 0.05` m apart anywhere, and draws them track by track.
  - The line is grouped by `shares_line_stroke` (sim/compile.rs), which asks only "plain double, not planned, not
    spread", so it pairs those rails anyway.
  - On wide doubles, then, the track is drawn on its rails and the line band sits inside them, short of them.
- **Not settled by reading:** T-6364 measured NYC at 0 breaks on 12-13 01:48 UTC. Since then several sim geometry
  commits landed (b2cd5d5e7 wide stations, 85263066f parting, 039036f9e and 1a970d75c offsets), and `drawnJoins` itself
  changed only in T-6402. So step 1 confirms which rows break before anything changes.

## Step 1, about 10 min, master only (the gate)
1. In the tree as launched (master), build its WASM if needed (`agent_cargo.py wasm`). Then run
   `node trainworld/checks/drawn-joins.mjs trainworld/T-007-real-nyc.save artifacts/trainworld/scratch/t6364/fetched/trainsworld-niigata-day-1.save`.
   Note every count. This is master's figure, compared again after the change in the same run.
2. A scratch probe in the worker's own scratchpad, with drawn-joins.mjs's loader. For each NYC break, it prints both
   sides:
   - whether the row is drawn by a stroke row and that stroke's flags (`LINE_PAIR`);
   - the lane byte at the joining end;
   - the piece's two rails' gap there in ground metres, from `rail_polylines`;
   - the piece's track count, and whether it is apart (`isApart`: spread, planned or one-way ways).
3. **Go on only if every break shows** one side a `LINE_PAIR` stroke with lane 255 at the join, rails gap g there with
   |(g - 4)/2 - parted| under 0.05 m, and the other side a row drawn by itself. **Otherwise stop and report the table**,
   with the next look:
   - drawn-joins shows 0 on NYC: the breaks are live-only. Compare the live build with the fresh one: anchor version,
     kept strokes after `shiftNetCache`, bands on. T-6364's Niigata case was this kind.
   - both sides draw themselves: networkLines.ts `rowStrokes`' T-3212 branch draws a single piece on its own points cut
     to the row's window, not on the row's points. Compare its end with the row's.

## Simplest model and invariant (if step 1 confirms H1)
- **Invariant (T-6364's, now with no exception): every point of a drawn line's colour lies on the rails its rows run on.
  Two rails are one stroke only where one stroke can reach both, within a track pitch plus `PAIR_SLACK_M` all along the
  piece. The sim's `shares_line_stroke` owns that rule, and the track's `pairLane` reads the same constant.**
- Why nothing simpler works:
  - **Widen the lane's range** (lane 255 = more than one pitch). The lane byte is one encoding shared with track strokes,
    the shader's `lane_off` and the zoomed-out pair width (`lfm`). Every reader would change, and the line band would
    still disagree with the track, which is drawn track by track there.
  - **Patch the end** (unclamp only near joins). That moves the step into the middle of the piece. Mid-piece the colour
    would still sit 2 m inside 12 m rails.
  - **App-only.** The app can't see the gap past the clamp, and the rule belongs with the sim's grouping.

## Changes
1. **sim/wasm/polylines.rs**
   - `rail_gap(a, b, s)`: the two rails' gap at chainage s in ground metres, the formula `sample_mid` uses today.
     `sample_mid` calls it.
   - `shares_line_stroke(net, e)` moves here from compile.rs: the same three conditions, plus both tracks' rails within
     `TRACK_PITCH_M + PAIR_SLACK_M` at every chainage of `mid_chainages` over the whole piece.
   - `stroke_groups` asks once per piece and keeps the answer in a map local to the call.
   - Its doc names the rule.
2. **sim/compile.rs:** `shares_line_stroke` deleted.
3. **sim/params.rs:** `PAIR_SLACK_M = 0.05`, today's app tolerance, with a doc: how much wider than a pitch two rails may
   lie and still draw as one stroke.
4. **sim/wasm/snapshot.rs `draw_params`:** appends `PAIR_SLACK_M`. **sim/wasm/offset_tests.rs
   `t5171_draw_params_and_golden_vectors`:** the vector gains it.
5. **app/map/trackStrokes.ts:** `PAIR_SLACK_M` is exported and set by `setDrawParams` from its sixth number.
   **app/map/networkEdges.ts `pairLane`:** reads it instead of the literal 0.05.
6. **sim/wasm/polylines_tests.rs**
   - `check_strokes`, `t6004_double_with_a_planned_track_keeps_a_stroke_per_track` and
     `t6004_out_and_back_over_a_double_is_one_stroke` call the moved function. The last one's "plain double" premise
     still holds at 4 m.
   - New `t6405_wide_double_rows_draw_on_their_rails`, on scene `eased_joint()`, must show:
     - rows over `wide_piece` (12 m) and over `narrow_piece` (its taper is wider than a pitch) have no stroke row
       (drawn_by -1);
     - rows over the plain 4 m piece past Narrow (`piece_near(2800, 0)`) are drawn by one `LINE_PAIR` stroke row;
     - at both ends of every `LINE_PAIR` stroke row, its halves (middle ± lane × pitch / 2 along the normal) lie within
       `JOIN_M` of its member rows' end points, as `t6364_loop_pair_closes_onto_single` checks;
     - `check_i5` passes.
   - On master the halves assert fails on `wide_piece`, 4 m off.
7. **docs/track-rules.md E19:**
   - Rule: "...unless platforms separate them, one track is planned, or they lie more than a track pitch apart (the track
     is then drawn track by track too)."
   - Code: `wasm/polylines.rs` `shares_line_stroke` replaces compile.rs's.
   - Tests: add the new one.

## Deletes
- compile.rs `shares_line_stroke` (moved, with its rule widened).
- The literal `0.05` in networkEdges.ts `pairLane`.
- `sample_mid`'s inline gap formula (now `rail_gap`).

## Readers, from a search (owner in bold)
- **Which rows share a stroke (owner after: polylines.rs `shares_line_stroke`):**
  - compile.rs:333 (def, goes); polylines.rs:370 (doc), :376 (`stroke_groups`).
  - polylines_tests.rs:222 (`check_strokes`), :1089, :1117. No app or WASM-interface reader.
- **Pair lane (owner: polylines.rs `sample_mid`, :104-117; gap :112, clamp :114):**
  - app/map/drawnJoins.ts:23 (`half`).
  - app/map/networkLines.ts:1137 (`rowStrokes` passes `q.lane`).
  - rendererShaders.ts `lane_off`/`lfm`, as listed in T-6364-plan.md.
  - Unchanged: no pair is ever wider than the lane can say.
- **Pair tolerance (owner after: params.rs `PAIR_SLACK_M`):** networkEdges.ts:187-188 (`pairLane`); its docs at :172,
  :177-178, :576.
- **draw_params:** snapshot.rs:258-259; trackStrokes.ts:366-369 (`setDrawParams`); clock.worker.ts:263-264;
  clockClient.ts:1074; checks/drawn-joins.mjs:29; offset_tests.rs:686.

## What the player will see
On a double whose two tracks lie more than 4 m apart (laid with a wider track spacing, or easing from one spacing to
another), a line's colour sits on each track, where the track itself is already drawn. Before, it was one band whose
edges stood 2 m either side of the middle, inside the tracks. Where such a double meets a station or a busier piece, the
colour no longer steps sideways by up to a metre. Visible zoomed in only (about z16 and up). Plain 4 m doubles and passing
loops look the same as before. No new text. On 8800 the six "parted" pills go. Changelog: one `--fix` item, area track
drawing: "Lines on widely spaced double track are drawn on each track, as the track is."

## Edit time
`stroke_groups` samples each double piece's two rails once per `line_polylines_in` call. That is linear in the points
those rows already sample, at most doubling the rail sampling on double pieces. It adds no whole-world scan inside a loop
over stops, pairs or lines, skips no cache, and adds nothing per preview.

## Derived state
None. The answer is worked out from the stored tracks on each read and dropped with the call.

## Production files
- `trainworld/sim/src/track/wasm/polylines.rs#rail_gap#sample_mid#shares_line_stroke#stroke_groups`
- `trainworld/sim/src/track/compile.rs#shares_line_stroke` (deleted)
- `trainworld/sim/src/track/params.rs#PAIR_SLACK_M`
- `trainworld/sim/src/track/wasm/snapshot.rs#draw_params`
- `trainworld/sim/src/track/wasm/offset_tests.rs#t5171_draw_params_and_golden_vectors`
- `trainworld/sim/src/track/wasm/polylines_tests.rs#check_strokes#t6004_double_with_a_planned_track_keeps_a_stroke_per_track#t6004_out_and_back_over_a_double_is_one_stroke#t6405_wide_double_rows_draw_on_their_rails`
- `trainworld/app/src/map/trackStrokes.ts#PAIR_SLACK_M#setDrawParams`
- `trainworld/app/src/map/networkEdges.ts#pairLane`
- `trainworld/docs/track-rules.md` (E19)
- Read only: app/map/drawnJoins.ts, networkLines.ts, checks/drawn-joins.mjs, sim/wasm/tests/scenes.rs.

## Done command, tests, fixture
- Step 1 above (master figure, probe, gate).
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (the new test first).
- `npm run check --prefix trainworld/app`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then the step 1 drawn-joins command again. It must show
  0 parted on NYC, against step 1's 6, and no count on either save above step 1's.
- `node trainworld/checks/boot-smoke.mjs --city nyc`
- `node trainworld/checks/gates.mjs --change fix`
- Fixture: `eased_joint()` (sim/wasm/tests/scenes.rs, `crate::track::wasm::test_util::scenes`), the 12 m double meeting
  a 4 m one. The halves check follows `t6364_loop_pair_closes_onto_single`.
- Budget: "App logic" plus Rust tests. Routes and service are untouched: no `--full`, no figure diff, no benchmark. One
  game check at most (boot-smoke).

## Estimate
- Similar Astra sim work: T-6340 (+157/-101, 6.7 min of agent time), T-6315 (22.3 min).
- T-6364 (the check's own landing) was planned at 80-90 min for twice this size.
- This: step 1 about 10 min, then about +70/-20 lines, Rust tests, one WASM build and two check runs.
- **About 35-45 min**, builder Astra (codex_agent.py). If step 1 stops it: about 10-15 min, and a new plan from its table.

## Overlap
notes/handoff.md "Running": t6269/t6403 edit lineBands.ts and ribbonSlots (not these files); t6400 is sim (check the
launch's overlap list for polylines.rs and compile.rs). T-6402 has landed (drawnJoins.ts).

VERDICT: simplest
edit time ok
derived state: none
visible: on doubles wider than 4 m the line sits on each track, as the track does; no sideways step at their joins
gaps: diagnosis by reading only. Step 1 gates the fix, and names the next look if H1 is wrong. The look change on wide
doubles is a narrow case of the T-5833 question (one band or per rail). It only follows the track drawing that already
splits them, so it is decide-then-tell under E19, not an ask
