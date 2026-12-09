I couldn't save the plan to a file: writing is turned off in this session, so the plan is below in full. It is meant for `trainworld/notes/T-5878-plan.md`. I only read code and ran nothing.

# T-5878 plan: pair rows keep the double-track look (T-5833 L1b, second half)

Written against master 28c7ce95f, after T-5852 landed (0407208da). Paths are under `trainworld/sim/src/track/` unless they start with `app/`, `docs/` or `notes/`. This replaces the "Changes, T-5878" section of notes/T-5852-plan.md, which was written before T-5852 landed.

## Context
- Nothing draws `line_polylines` yet; T-5854 (L3) will be the first.
- Today a line on a plain two-way double is drawn as one wide stroke down the middle of the double. As you zoom in, it widens and then splits into two lanes on the rails (rendererShaders.ts:361-369).
- She asked to keep that look at middle zoom (12-08 ~15:29, handoff.md:100). DECISIONS.md:28 also says "the double-track parting look stays, one shared rule".
- The rows the sim sends today are one per direction, each exactly on its rail. If T-5854 drew them as sent, a two-way double would show two strokes 4 m apart. That is up to about 4 px wider around zoom 15-16, and faded lines would look darker where the two overlap.

## Simplest model and invariant
- **Invariant:** the sim sends a forward spine row and the return spine row on its stored partner entry (`partner_entry`) as **one pair row on the middle of their two rails**, when all of these hold:
  - the piece draws as one stroke (`!drawn_by_track`) and has 2 tracks;
  - both rails are plain (`RailAt::plain`: no eases, no station pushes, no moved lead ends);
  - their stored offsets are exactly one track pitch apart;
  - both rows have the same window and the same faded and blueprint bits.
- The return row is then sent hidden: no points, and `drawn_by` names the pair row. Every other row stays on its rail.
- **I5 change:** any distance I5 measures to a pair row may be up to `TRACK_PITCH_M / 2` more. A hidden row counts as its pair row's points, reversed. This is only safe because step 1 proves that the drawn pair stroke covers both of its rails at every zoom.
- **The pairing reads only stored facts, with no geometry tolerance:**
  - the track's stored partner (compile.rs:51-54, `partner_entry` :427-433);
  - the one-stroke rule (`drawn_by_track` :385-391);
  - the stored offsets.
- **The same pairing already exists elsewhere.** `line_run_rows` uses it (runrows.rs:32-35, :80). Most two-way lines' stored return is the forward path run through `partner_entry` (perdir.rs:812).
- **How the middle is drawn:** as a plain rail at the mean stored offset, sampled at the same chainages as both rails, so no new sampling code is needed.
  - The shader's lanes sit half a pitch either side of the middle, so they land exactly on the rails.
  - A double laid within 1e-3 m of the standard pitch stores exactly ±2 m (draw.rs:610).
  - A wide double fails the pitch check, which is how `edge_render` treats it too (draw.rs:797-800).
- **Why nothing simpler works:**
  - **Each direction on its own rail, no pairs:** there is no middle at all, but the middle-zoom look changes, and she asked to keep it.
  - **The app pairs the two rows when drawing** (as it does today for bare track: `pairLane` networkEdges.ts:214-226, `midOf` trackStrokes.ts:598-611): this puts a second copy of a line's position back in TypeScript, which is what T-5833 removes. I5 would then check the rails while the map draws something else.
  - **The shader shifts the run-0 rail stroke half a pitch toward its partner:** this is the same middle, just worked out on the page in pixels. Every reader of stroke points would need the same shift: picking (pick.ts:155), `railHit` (trackStrokes.ts:646-660), trains and the one-way chevrons.
  - **No hidden rows:** run 1's chain of rows would have holes. Every reader that walks a chain would then have to fetch pair rows from a second index.
- **On the edge:** the pair row, the hidden row, `drawn_by` and the I5 allowance exist only for the double-track look. That was her call, made 12-08.

## Centre lines and her two directions
- **The conflict is real but narrow.** On a plain double the pair row's points are exactly the piece's centre line, because the mean of +2 m and -2 m is 0.
- **No model keeps today's single wide stroke without a middle.** That look is a stroke centred between the two rails.
- **How the plan keeps it small:**
  - The middle is made once, in the sim, from the two rails' stored offsets.
  - It exists only where one line runs both ways on a plain double. The app works out no centre line for it.
  - Every other line row stays on its rail: one-way doubles, station spreads, eased ends and stretches where the two directions' faded or blueprint flags differ.

Ask Anita: where a line runs both ways on double track, the sim sends one line down the middle of the two rails, so the line keeps today's single wide stroke at middle zoom. The map itself works out no centre line. Keep that? The alternative puts each direction on its own rail: no middle anywhere, but double-track lines look up to about 4 px wider around zoom 15-16, and faded lines darker where the two overlap. I'd keep it (her 12-08 words), and the plan doesn't wait for the answer.

## Steps
1. **The proof first (app/src/map/strokeWidth.test.ts).**
   - Widen the shader slice (:15-21) to run from `bool bpLine` through `w = max(w, floorPx);` (rendererShaders.ts:269-398), and return `w` and `lane_off`.
   - **For each zoom from 10 to 20 in 0.1 steps, at dpr 1:**
     - `lanes = laneState(z)` (rendererParts.ts:99-105);
     - `wLine = interp(z, LINE_PX)` (rendererDraw.ts:58);
     - `G = lanes.gap`;
     - `u_lanes = (G, t, grow, share·G)` and `u_width = (wLine, 0, share·G)` (rendererDraw.ts:221, :243);
     - modes are `t > 0 ? [1,2,3] : [0]` (rendererDraw.ts:222);
     - `a_lane = (1,1)`, no band.
   - **Each drawn mode covers ±w/2 around its centre:**
     - modes 0 and 1 are centred on the middle;
     - mode 2 at `-lane_off`, mode 3 at `+lane_off` (rendererShaders.ts:424).
   - **Views:**
     - Line view line;
     - Traffic view line at its thinnest (`TRAFFIC_WIDTH * W_MIN`, demandLayers.ts:49, :53);
     - blueprint line (`u_bp` as in rendererDraw.ts:201-203);
     - tram line, only if tram double track is laid at the standard pitch (otherwise trams never pair).
   - **The bar, set now before the first run:** in every view and at every zoom, each rail (±G/2) lies inside the strokes drawn on its side. Up to 0.5 CSS px is allowed for the antialiased edge. Print the worst margin and its zoom for each view.
   - **If any view misses,** stop and report the table (view, zoom, miss in px) as `Ask Anita:`: keep the wide stroke and accept a small jog where a pair meets a single rail, or draw each direction on its own rail.
   - **My hand guess:** the Traffic view's thinnest line misses by about 0.6 px near G = 4 px (about z15.6 in NYC). That would stop the landing at this bar.
2. **wasm/polylines.rs.**
   - Change `LINE_STRIDE` from 16 to 17 (:15).
   - Add `LINE_PAIR: u32 = 128` beside :21-25, and update the flag docs at :19-20.
   - **No separate hidden bit:** a row is hidden exactly when `drawn_by >= 0`, so there is no second fact to keep in sync.
   - **Add `RailAt::mid(a, b)`:** a plain rail on `a.e`, with key `a.key`, `own = (a.own + b.own)/2`, no ends and no pushes.
   - **`line_polylines_in` (:351) becomes three passes:**
     - **Pass 1:** the spine loop (:383-444) keeps its rows in a `Vec` per spine (rail, moved, entry, window, start/end, nodes, flags, app_entry, stretch). `end_window`, `end_faded` and `end_stretch` stay as now (:418-422).
     - **Pass 2:** a helper `pair_rows(net, fwd, back) -> Vec<Option<usize>>`.
       - Map each return `PathEntry` to its index j, taking the first one not already claimed.
       - For each forward k, `q = partner_entry(p_k)`.
       - Pair k with j when all of these hold:
         - `edge_tracks[e] == 2` and `!drawn_by_track(e)`;
         - `track_of(q) != track_of(p_k)`;
         - both rails plain;
         - `| |own_k - own_j| - TRACK_PITCH_M | < 1e-3`;
         - windows within `SAME_S`;
         - the same FADED and BLUEPRINT bits.
       - Then mark j claimed.
     - **Pass 3:** emit.
       - A paired forward row: `RailAt::mid(rail_k, rail_j).sample(start, end)`, flags plus `LINE_PAIR`, `drawn_by` -1.
       - A paired return row: its own columns, `first` set to the current point count, count 0, and `drawn_by` = k.
       - k is the per-line run-0 entry, so `line_polylines_of(&[l])` still equals the whole buffer (polylines_tests.rs:282-299).
       - All other rows: unchanged, with `drawn_by` -1.
   - Turn, terminal and alt rows (:446-641) get `drawn_by` -1 in column 14. `first` and `count` move to columns 15 and 16. `row_pts` (polylines_tests.rs:128-131) still reads the last two columns, so it needs no change.
   - Update the docs at :349-350 and :846-850.
3. **app/src/workers/railPolylines.ts.**
   - `LINE_STRIDE = 17` (:6).
   - Add `LineEntryRow.drawnBy`. `lineEntryRows` reads it at r+14, and `first`/`count` at r+15 and r+16 (:71). Update the doc at :46-49.
   - **`i5Breaks` (:127-162):**
     - Keep each line's run-0 spine rows by entry (run 0 is emitted first). A hidden row's start and end are its pair row's end and start.
     - `slack(q)` is `HALF_GAP_M` for a pair row or a hidden row, else 0. `HALF_GAP_M` comes from `../map/trackStrokes` (:386); it is set from `draw_params` at clock.worker.ts:263-264, so no new constant is needed.
     - The join check (:146-149) becomes `gap > I5_JOIN_M + max(slack(p), slack(q))`, and no longer silently skips hidden rows.
     - The stand check (:157-160) takes the minimum over rows of the distance minus `slack(r)`. Hidden rows have no points and drop out.
4. **wasm/polylines_tests.rs.**
   - Add `PAIR_COVER_M = TRACK_PITCH_M / 2.0`.
   - Add `drawn_pts(row, rows, pts)`: a hidden row's points are its line's run-0 row `drawn_by`, reversed.
   - Add `slack(row)`.
   - **Readers to change:**
     - `join_gaps` :140 (its "at least 2 points" assert uses drawn points), :148 (ends from drawn points), :150 (`JOIN_M + slack`);
     - `check_i5` :213-217 (stand distance minus slack);
     - `check_i5` :222-226: `dist_to(p, drawn_pts(via)) <= JOIN_M + slack(via)`. Today a hidden via row would give infinity and panic.
     - `run_on_end_stand_faces_the_way_the_run_leaves` :341-343 uses `drawn_pts(first)`.
   - **New test `t5878_two_way_double_pairs_its_plain_rows` on `double_line()`:**
     - pair rows exist;
     - each has exactly one hidden row: run 1, count 0, same piece, other key, opposite direction, same window;
     - every pair point lies `PAIR_COVER_M` ±0.01 m from both of its piece's rails in `rail_polylines`;
     - `check_i5` holds.
   - **In `t5833_one_way_double_auto_blueprint_crossover…` (:714):** assert there are no `LINE_PAIR` rows. A one-way double counts as `drawn_by_track` through `own_ways`.
5. **wasm/mend_tests.rs, `t5531_real_saves_hold_invariants` (:354).**
   - For NYC and Tallinn, print "pairs N of M run-0 spine rows on one-stroke doubles". N counts rows with the pair bit; M counts run-0 spine rows on 2-track pieces that are not `drawn_by_track`.
   - Print only, no assert. T-5854 uses the unpaired share (eased ends, mixed flags) for its look sheet.
   - `load_breaks` (:342-346) gets the allowance through `join_gaps`.
6. **Docs.**
   - **docs/track-rules.md,** a new row after R37 (:143):

     | E17 | A line run both ways over a plain double drawn as one stroke is sent as one row on the middle of its two rails. | exception to R37 | `wasm/polylines.rs` `line_polylines_in` | `wasm/polylines_tests.rs` `t5878_two_way_double_pairs_its_plain_rows`; `app/map/strokeWidth.test.ts` |

   - **notes/T-5473-s5a.md:** stride 17 (:11), the layout with `drawn_by` (:31), bit 128 and hidden rows (:35-39), and the I5 allowance (:43-44, :56-57).

## Readers, from a search, and their one owner
- **`LINE_STRIDE` and the column layout.** Owner: polylines.rs:15.
  - polylines.rs:643, :832-834.
  - The TS mirror at railPolylines.ts:6, :69, :71. `checkStrides` (:11-14, called at clock.worker.ts:265) throws on a mismatch, and boot-smoke catches it.
  - polylines_tests.rs:137, :182, :274, :298, :340, :732, :782, :806, :825, :842, :876, all through `unpack`. `row_pts` (:128-131) reads the last two columns.
  - stubturn_tests.rs:98-100 reads column 8 through the constant; no edit needed.
- **Flags column (new bit 128).** Owner: polylines.rs:19-25.
  - Readers: railPolylines.ts:47-48, :81; polylines_tests.rs:748, :758, :761, :763, :768, :786, :810, :843-844; stubturn_tests.rs:100.
  - None of them breaks on the new bit.
- **A row's points (empty on hidden rows).** Owner: `line_polylines_in`.
  - Changed in step 4: polylines_tests.rs:140, :148, :213, :225, :342-343.
  - Terminal rows, never hidden: :849, :852, :882, :886.
  - Changed in step 3: railPolylines.ts:87, :147-148, :158.
- **`line_polylines` / `_of`.** Owner: polylines.rs:851-857.
  - clockInvariants.ts:37 (dev I5 only).
  - invariants_tests.rs:426, :432, :434, :453, :460, :522: call or non-empty checks only, so unaffected.
  - mend_tests.rs:63, :344; stubturn_tests.rs:96-101.
- **`drawn_by_track` (read only).** Owner: compile.rs:389.
  - Readers: runrows.rs:33, :80; snapshot.rs:593; tests at addtrack_tests.rs:292, rebuild_tests.rs:916, spread_tests.rs:1278, trackflip_tests.rs:188, :195.
  - New reader: step 2.
- **`partner_entry` (read only).** Owner: compile.rs:429.
  - Readers: compile.rs:438; net/paths.rs:1224; net/stations.rs:755, :762; perdir.rs:183-184, :812; turns.rs:378.
  - New reader: step 2.
- **Half the pitch.** Owner: params.rs `TRACK_PITCH_M`, sent to the app by `draw_params` (snapshot.rs:258-259). In TS it is `HALF_GAP_M` (trackStrokes.ts:386, :390-392). New reader: railPolylines.ts.
- **Other copies of "is this double one stroke", named here but not merged:**
  - `edge_render`'s apart rule (draw.rs:797-800);
  - the app's `isApart`/`pairLane` (networkEdges.ts:208-226) and `midOf` (trackStrokes.ts:598-611).
  - The pair rule uses `drawn_by_track`, the sim's owner for how lines are drawn. Merging the other two is for T-5854 and the T-5837 follow-ups.

## Deletes
- Nothing in this landing; it only adds pair rows and their checks. The TypeScript they make unnecessary is on T-5854's list (notes/T-5833-plan.md section 1, "Deleted").

## What the player will see
Nothing. Until T-5854 draws line strokes from these rows, only the dev I5 check reads them (clockInvariants.ts:37). The map, trains, picking and saves don't change. On 8800 with invariants on, no new I5 pill should appear; a pill at a pair would mean a real gap of more than half the track pitch. No player text and no changelog item.

## Edit time
- **The extra work is small and local, per line:**
  - one hash map over the return spine's entries;
  - one `partner_entry` lookup per forward entry;
  - `drawn_by_track` calls, each constant time: `spread_all` is cached (spread.rs:1583) and its pieces are a `HashSet` (spread.rs:142).
- Hidden rows sample nothing, so a paired stretch sends half the points it sends today.
- No whole-world scan inside a loop over stops, pairs or lines; no cache skipped; no whole-save work per edit or preview.

## Derived state
None stored. The pair bit and `drawn_by` are written together by one pass in `line_polylines_in`. They are worked out on each read from stored facts (partner, offsets, eases, windows, flags), the same way the spines are.

## Production files
- sim/src/track/wasm/polylines.rs
- sim/src/track/wasm/polylines_tests.rs
- sim/src/track/wasm/mend_tests.rs
- app/src/workers/railPolylines.ts
- app/src/map/strokeWidth.test.ts
- docs/track-rules.md
- notes/T-5473-s5a.md
- **Read only:** compile.rs, params.rs, draw.rs, runrows.rs; app/src/map/rendererShaders.ts, rendererParts.ts, rendererDraw.ts, demandLayers.ts, trackStrokes.ts.
- **Overlap with open trees:**
  - **t5857** is active, with uncommitted edits to polylines_tests.rs and docs/track-rules.md, and its plan also edits polylines.rs (notes/T-5837-plan.md:115). So launch T-5878 after t5857 lands.
  - **t5348** edits compile.rs, which this task only reads, so the risk is only that it stops compiling.

## Done command, tests, fixture
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`: report the pairs line. New I5 breaks there are real.
- `npm run check --prefix trainworld/app`
- `npx vite-node src/map/strokeWidth.test.ts` from trainworld/app: run it at step 1, and again at the end.
- `agent_cargo.py wasm`, then `node trainworld/checks/boot-smoke.mjs --city nyc` (the stride change).
- `node trainworld/checks/gates.mjs --change feature`
- **Fixtures:**
  - `double_line()` (wasm/tests/scenes.rs:115, reached as `crate::track::wasm::test_util::scenes::double_line`, as polylines_tests.rs:837 does). Its plain stretches between stations should pair.
  - Negative case: the one-way double at polylines_tests.rs:714.
  - `double_track_with_islands_and_turnback_crossovers` (:244): station spreads stay unpaired and I5 still holds.
  - If no pair forms in 2 runs, stop and report the shape needed.
- **Budget:** Rust tests without `--full` (no route or capacity moves), one boot-smoke, no benchmarks, no trip figure diff.

## Estimate and builder
- **Similar finished work:**
  - T-5852 took 67 min from launch to landing (launches.jsonl:518, landings.jsonl:340, +292/-50 lines).
  - L1a took 58 min for its landing run, 141 min over three runs (launches.jsonl:492-499, landings.jsonl:322, +229/-55).
- **T-5878:** about 150 lines plus the proof, **70-80 min**, or **about 20-25 min** if step 1 stops it (which my hand guess says is likely). One landing, no split.
- **Builder: Claude Opus.**
  - Gemini Neon can't run step 1. `npx vite-node` is only in `claude_allow` (worker_allowlist.py:252); `agy_allow` (:180-188) and `agy_more_allow` (:210-220) have no form for it, and a wrapper script would be working around a refusal.
  - This departs from her 12-07 "Neon builds track stages" (notes/archive/handoff-words-2026-12-07.md:46), so the orchestrator should tell her.
  - To keep Neon, the orchestrator would first add one fixed allowlist entry that runs only this test file.

VERDICT: simplest
edit time ok
derived state: none
visible: nothing until T-5854 draws the rows; dev I5 pills on 8800 only where a pair really breaks
gaps: the centre-line question, which doesn't block (keep by default, per her 12-08 look call); the proof will probably miss by about 0.6 px on the Traffic view's thinnest lines near zoom 15.6, which stops the landing with a question for her; eased doubles stay unpaired, so two rail rows show where bare track draws one stroke, and T-5854 judges that from the pairs count; the builder is Claude, an exception she should hear about

## After the Neon check (orchestrator, 12-09)
- Step 4's negative fixture is wrong: t5833_one_way_double_auto_blueprint_crossover_spines_join_before_and_after_construct never calls set_tracks_way, so own_ways() is false there and it will emit LINE_PAIR rows. Use a fixture where own_ways() is true (set_tracks_way on both tracks) or a spread or 3+-track double as the no-pair case.
- pair_rows maps PathEntry -> Vec<usize>, since a return spine can visit an entry twice.
- strokeWidth.test.ts widening pulls GLSL from rendererShaders.ts (float(id & 1), clamp, bandWidth): extend the test's translator for those or keep the test on the JS side.
- Builder: Opus, because the done command needs npx vite-node, which Gemini workers are not allowed.
