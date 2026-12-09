The Neon check is right on all seven points. I've checked each against the code, and nothing in it is wrong. The revised plan follows.

# T-5852 plan: branch rows join the line spines (T-5833 L1b; pairs are T-5878)

Revised 12-08 after Neon's check (notes/T-5852-check.md). Written against master b81cff229, with L1a landed (13b36e79e). Paths are under `trainworld/sim/src/track/` unless they start with `app/`. Nothing here was run.

## Simplest model and invariant
- **One rule finds every branch: a live run entry whose `d_entry` is on no spine row.**
  - L1a already does this lookup for `via_entry` (polylines.rs:470-474).
  - It covers turnback legs at a temporary end without a separate case for each kind.
  - Each unbroken stretch of such entries in `ls.runs[r].segs` is one branch.
- **Platform branches** are the two things trains use that are not run entries:
  - **Terminal platform rows:** the stand track's platform beyond the spine's end, from the same walk `platform_way_in` does (polylines.rs:487-580; `platform_walk_from` at stations.rs:1137). They replace the app's guess by heading (networkLines.ts:1107-1128).
  - **Alt ends:** the rows `terminal_alt_ends` already makes (crossovers.rs:1995-2163). Each row is its own branch, because Step C's crossover legs (:2154-2159) don't chain with the Step A walk.
- **Pair row (T-5878):** a forward spine row, plus the return spine row that runs the other way over the same window on its partner track, sent as one row on the two rails' midpoints. The return row stays in the buffer as a **hidden** row: no points, and `drawn_by` set to the pair row's spine entry.
- **Invariant (I5):**
  - Rows of one chain (same line, run and branch) join within 0.5 m, as the spines already do.
  - Every branch has at least one end node that is a node of a spine row of its line.
  - A join or stand that touches a pair row may be up to half the track pitch further away (`TRACK_PITCH_M / 2`, snapshot.rs:258-259). This holds only because strokeWidth.test.ts proves the pair stroke covers both its rails at every zoom.
  - A hidden row is checked as its pair row's points, reversed.
- **On the edge:** pair and hidden rows exist only to keep the wide double-track stroke (R38). Drawing each direction on its own rail needs neither, and has no exception. That is still her call (the T-5833 open question, unanswered).

## What L1a did differently from what the L1b section assumed
- **I5 joins by metres, not node ids.**
  - design2 dropped Rule B's node check: consecutive path entries share a node by construction (railPolylines.ts:124-127, ARCHIVE T-5833).
  - So node ids are checked only at branch ends, and only "at least one end". A run's own end is not a gap (a temporary end, or a stand-in off the spine, T-5674).
- **Balloons are done.**
  - `back_run` is None for lines that run once (perdir.rs:1012), and run 1 is a copy of run 0 (service/build.rs:373).
  - So a balloon lap lies on the forward spine.
- **Stub turns are spine rows.** Their legs are path entries (stubturn.rs:19-21; `d_entry`, derived.rs:343-344).
- **The return spine is `back_run` only** (polylines.rs:313), not `return_path`.
  - `return_path` (paths.rs:565) is used only at route_search.rs:240 and :380.
  - Every two-way line stores a return at load (perdir.rs:1001-1003), and run 1 needs one (build.rs:350, :373).
- **Flags are already bits** (polylines.rs:19-21).
  - New kinds are new bits: 16 turn, 32 terminal, 64 alt, 128 pair, 256 hidden.
  - Only `branch` (T-5852) and `drawn_by` (T-5878) are new columns.
- **L1a removed `moved` from `EntryAt`** (:219-223, :269), because nothing then read it. Turn rows need it back.
- **Stands off the spine already send via_entry -1** (polylines.rs:474). But `check_i5` would panic on one (polylines_tests.rs:196).

## Two landings
- **T-5852, "Branch rows join the line spines", first.**
  - Goal: everything a line's trains do off its spine is sent as rows that join it.
  - About 80-90 min, Gemini Neon.
- **T-5878, "Pair rows keep the double-track look", {after:T-5852}.**
  - Goal: where a line uses double track both ways, it is one row on the middle of the two rails, proven to cover both rails, or the question goes to her.
  - About 70-80 min (about 20 if step 1 stops it).
  - **Builder: Claude Opus.**
    - Its proof runs with `npx vite-node`. worker_allowlist.py gives that only to Claude (`claude_allow`, :252). Gemini's rules (`agy_allow` :180-188, `agy_more_allow` :210-220, the `checks/*.mjs` list :158-165) have no form for it.
    - A wrapper script would be working around a refusal.
    - This departs from her 12-08 "Neon builds all track rework", so tell her.
- T-5853 waits on T-5878.
- Each landing changes the stride and its reader together.

## What the player will see
Nothing, in either landing.
- Until L3 draws from `line_polylines`, only the dev I5 check reads it (clockInvariants.ts:37).
- On 8800, a new I5 pill means a real break: a branch off its line, or a gap at a pair.
- No new player text, and no changelog item.

## Row layout
**T-5852, stride 16:** `line, run, entry, piece, key, dir, from, to, flags, app_entry, stretch, node_a, node_b, branch, first, count`.
- **Spine rows:** `branch` -1, otherwise unchanged.
- **Every branch row:**
  - `branch` is a per-line id, from 0 in emit order. Spine rows come first, then turn, terminal and alt rows.
  - `app_entry` -1: no band slot of its own. That is L3's call.
  - `node_a`/`node_b` come from `net.path_nodes` of its own entry, the same kind of id as spine rows.
- **Turn row:**
  - `run` is the service run r. `entry` is the index in `ls.runs[r].segs`. Turn bit set.
  - Points and the lead bits (1, 2) come from that run entry's `EntryAt` from `line_entries` (:252).
  - Stretch is worked out as in runrows.rs:51-53.
  - Faded bit iff `!(ls.ok && ls.running)`. Blueprint bit iff `!entry_built(d_path_entry(seg))`.
- **Terminal row:**
  - `run` is the spine it extends. `entry` = 0, 1, ... in walk order outward. One `branch` id per terminal end. Terminal bit set.
  - No lead bits. Stretch is the end row's.
  - Faded bit is copied from the spine's end row. Blueprint bit from `entry_built` of its own entry.
- **Alt row:**
  - `run` is the end's run (new field `TerminalAlt.run`). `entry` 0. Its own `branch`. Alt bit set.
  - dir and stretch come from the row's own columns. Faded iff the line isn't running. Blueprint as for terminal rows.

**T-5878, stride 17:** `drawn_by` goes in column 14, so first and count are 15 and 16.
- `drawn_by` is the forward spine row's per-line `entry` k, never a buffer index, so `line_polylines_of(&[l])` still equals the whole (polylines_tests.rs:256). It is -1 on every other row.
- In both strides, first and count stay last, so `row_pts` (polylines_tests.rs:126-130) is unchanged.

## Changes, T-5852
- **wasm/polylines.rs**
  - `LINE_STRIDE` goes to 16 (:15). New flag consts beside :20-21. Update the docs at :624-627 and :635-638.
  - `EntryAt` gets `moved: u8` back, and `line_entries` keeps it from `lead_ends` (:269).
  - `line_polylines_in` (:345):
    - The `pieces` set (:355-357) also takes each live run's seg pieces (`net.d_piece(x.edge())`, as `drawn_lines` :282 does) before `leads_at` (:358), so turn rows get their lead ends.
    - **(a) Turn rows:** for each line with a live service, look each entry of `line_entries(...)[r]` up in a sorted copy of both spines' `d_entries`. Emit each off-spine stretch as rows. Sampling is the same as spine rows (:394-405).
    - **(b) Terminal rows** at each spine end, on an open line, where trains reverse. Terminal when there is no other spine, or `net.path_nodes(last).1 != net.path_nodes(other_first).0`, or `net.turns_back(last, other_first)`. This is the converse of `runs_on` (crossovers.rs:2014-2017; polylines_tests.rs:308 is the run-on case).
      - Walk `platform_walk_from` at `stops.last()`. Piece and s come from `anchor_of` (stations.rs:375), else the end entry's piece at the station node, with key `[end key]`.
      - Side 1 if the end entry runs a to b, else side 0.
      - Emit one row per piece, minus what the end row's window covers, sampled with plain `RailAt`. Nothing past a track end (no `extend_end` stub).
      - Move the per-side hop loop of `platform_way_in` (:543-552, :556-565) into one helper both use.
    - **(c) Alt rows:** `api.terminal_alt_ends(l)`. The track index maps to a key through `piece_tracks(e)`, and fractions times the piece length give the window. Sampled with plain `RailAt`.
- **wasm/crossovers.rs:** `TerminalAlt` gets `run: u8`, set from the end it walks (:2037-2041: 0 for r0's end, 1 for r1's). Its other readers ignore it (runrows.rs:107, platpic.rs:605, crossover_tests.rs:393, :403).
- **app/src/workers/railPolylines.ts**
  - `LINE_STRIDE` 16 (:6). `lineEntryRows` reads `branch` (:43-82).
  - `i5Breaks` (:117-134):
    - join rows only with the same line, run and branch, and the entry equal to the previous one plus 1;
    - keep a Set of spine nodes per line; a branch with neither end node in it is a break.
- **wasm/polylines_tests.rs**
  - `join_gaps` (:134-153): the same chain key; `entries in order` checked per chain.
  - `check_i5` (:158-202): the same branch rule. The via lookup (:196) filters `r[13] == -1.0`. A stand with via_entry -1 skips :196-198, and :190-191 still covers it.
  - The L1a tests filter spine rows by `r[13] == -1.0` (:705-706, :746-747, :770-771, :789-790), and so does `run_on_end_stand_faces_the_way_the_run_leaves` (:313).
  - The `mend_tests.rs` callers (:63-71 `check_i5`, :344 `join_gaps`) need no edit.
- **wasm/stubturn_tests.rs:** at the end of `t5415_stub_turn_arrival_side` (:94), assert line `l` has no branch rows and call `crate::track::wasm::polylines::polylines_tests::check_i5`. `arrival_pair` (:70) is private, so the assert goes in this file.
- **notes/T-5473-s5a.md** :28-41: the layout and the rule.

## Changes, T-5878 (pairs)
1. **The proof comes first** (app/src/map/strokeWidth.test.ts).
   - Widen the shader slice (:15-21) through `w` and `lane_off` (rendererShaders.ts:328-370).
   - For zoom 10 to 20 in 0.1 steps, using `laneState` (rendererParts.ts:99-105), `LINE_PX` (:35) and the modes the renderer draws (rendererDraw.ts:222):
     - assert the rail at G/2 px lies inside the colour of the stroke or of the lane on its side;
     - check the Line view line, the Traffic view line at its thinnest width, and a blueprint line;
     - print the worst margin in px for each view.
   - **If any view misses at any zoom, stop.** Report the table (view, zoom, miss in px) as `Ask Anita:`, with the T-5833 question: keep the wide stroke and accept the miss, or draw each direction on its own rail.
   - Guess: Traffic view lines under 4 px miss by up to about 1.5 px where the rails are 1.5-4 px apart (about z15.5-16.2 in NYC). This never showed before, because today the app folds every stroke onto the centre line (strokeWidth.test.ts:63-95).
2. **wasm/polylines.rs `line_polylines_in`.** Pair forward row k with return row j when all of these hold:
   - same piece; two partner tracks; `!drawn_by_track` (compile.rs:389-391);
   - opposite directions and the same window within `SAME_S`;
   - no lead bits on either row;
   - the same faded and blueprint bits;
   - the rails `TRACK_PITCH_M` apart, within 0.01 m, at every sampled chainage.

   Then:
   - Row k gets the midpoints and the pair bit.
   - Row j gets the hidden bit, `drawn_by` = k, and count 0.
   - Where the windows differ there is no pair, and no split.
   - `LINE_STRIDE` goes to 17.
3. **railPolylines.ts:** the stride and `drawnBy`. In `i5Breaks`:
   - a hidden row reads as its pair row's points, reversed;
   - joins and stand distances that touch a pair row allow an extra `PAIR_COVER_M = TrackApi.draw_params()[0] / 2`.
4. **wasm/polylines_tests.rs:** one helper, `drawn_pts(row)`: a hidden row's points are its `drawn_by` row's points, reversed. Its readers:
   - `join_gaps`: :140 asserts two points only on drawn rows; joins use `drawn_pts` and the pair allowance.
   - `check_i5` :196-198: the stand is checked against `drawn_pts(via)` with `JOIN_M + PAIR_COVER_M` where the via row is a pair or hidden row.
   - `run_on_end_stand_faces_the_way_the_run_leaves` :314: `drawn_pts(first)`.
   - New test: `double_line()`'s two-way line pairs every plain double row, and I5 holds.
5. **wasm/mend_tests.rs:** `t5531_real_saves_hold_invariants` (:368) prints "pairs N of M two-way double rows" for NYC and Tallinn.
6. **docs/track-rules.md** R38: the test column adds "a pair stroke covers both rails". **notes/T-5473-s5a.md**: the same.

## Readers, from a search
- **`line_polylines` / `_of`:**
  - app: clockInvariants.ts:37; railPolylines.ts:60, :117.
  - tests: polylines_tests.rs:135, :177, :245-256, :290-312, :429, :703-789; invariants_tests.rs:426-460, :522 (calls only); mend_tests.rs:63-71 and :344 (through `check_i5` and `join_gaps`).
- **The strides:** clock.worker.ts:265 `checkStrides` throws at load on a mismatch, and boot-smoke catches it.
- **`terminal_alt_ends`:** runrows.rs:107, platpic.rs:605, crossover_tests.rs:393, :403.

## Edit time and derived state
- **Edit time ok.**
  - Per line, the work is linear: one sort of the spines' `d_entries`; `line_entries` (which `stop_stands_in` already runs); at most two platform walks; `terminal_alt_ends` (already run per line by `line_run_rows`); a hash map for pairs.
  - I5 gains one Set per line. Its O(stops x rows) stand loop (notes/T-4442-later-clicks.md:24) is unchanged.
  - Hidden rows drop the return rail's points.
- **Derived state: none.** Everything is worked out from the stored plan, tracks and runs on each read, like the spines.

## Done command, fixture, budget
- **T-5852** (Neon; all allowed, per the check):
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`. New I5 breaks there are real: report them.
  - `npm run check --prefix trainworld/app`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/boot-smoke.mjs --city nyc`
  - `node trainworld/checks/gates.mjs --change feature`
- **T-5878** (Claude): the same, plus `npx vite-node src/map/strokeWidth.test.ts` from `trainworld/app`.
- **Fixtures:**
  - **Turn rows:** her layout, wasm/polylines_tests.rs:686, which prints the off-spine run-1 entries at :716-719. Assert each is now a turn row, and that I5 holds.
  - **Terminal and alt rows:** `double_line()` (wasm/tests/scenes.rs:115, imported as `crate::track::wasm::test_util::scenes`, as polylines_tests.rs:442 does), whose Terminals have scissors. Assert terminal rows reach the platform's end and alt rows attach.
  - **Stub turn:** wasm/stubturn_tests.rs:81, as above.
  - If a shape doesn't reproduce in 2 runs, stop and report the shape needed.
- **Budget:** "Trip figures, sim", without `--full`. The service is untouched, so the NYC figure diff can be skipped. One boot-smoke per landing.

## Production files and overlap
- **T-5852:** wasm/polylines.rs, wasm/polylines_tests.rs, wasm/crossovers.rs, wasm/stubturn_tests.rs, app/src/workers/railPolylines.ts, notes/T-5473-s5a.md.
- **T-5878:** wasm/polylines.rs, wasm/polylines_tests.rs, wasm/mend_tests.rs, app/src/workers/railPolylines.ts, app/src/map/strokeWidth.test.ts, docs/track-rules.md, notes/T-5473-s5a.md.
- **Read only:** net/stations.rs, service/build.rs, app/src/map/rendererShaders.ts, rendererParts.ts, rendererDraw.ts.
- **Overlap with open trees:**
  - **t5675** changes polylines.rs:380.
  - **t5837** changes railPolylines.ts (`railsByPiece`).
  - So T-5852 launches after both have landed.
  - **t5127** changes drawn.rs, which `RailAt` reads (compile risk only).
  - **t5827** changes clock.worker.ts, which this plan doesn't edit.

## Neon's check, finding by finding
1. **Terminal condition inverted:** right. It now matches crossovers.rs:2014-2017.
2. **`npx vite-node` refused for Gemini:** right (worker_allowlist.py:252). T-5878's builder is Claude Opus.
3. **Readers that break on hidden and pair rows:** right. `join_gaps` :140, `check_i5` :196-198 and `run_on_end_stand...` :313-315 go through `drawn_pts`, and the via lookup filters spine rows.
4. **Off-spine pieces missing from `leads_at`:** right (polylines.rs:355-358). Run pieces are added, and `moved` is restored on `EntryAt`.
5. **Row fields underspecified:** right. See "Row layout"; `drawn_by` is the per-line spine entry.
6. **mend_tests.rs:** right. :344 calls `join_gaps` and :354 is the real-save test; mend_tests.rs is now in T-5878's files.
7. **Fixture paths:** right. `double_line` lives in wasm/tests/scenes.rs and is reached as `test_util::scenes`. The crossover_tests.rs:1809 fixture is dropped (`double_line` covers Terminal scissors). The stub-turn assert sits in stubturn_tests.rs, because `arrival_pair` is private.

## Estimate
- **Similar work:** L1a's landing run took 58 min (Neon, +229 lines), and 141 min across three runs (launches.jsonl:492-499, landings.jsonl:322).
- **T-5852:** about 190 lines: **80-90 min**.
- **T-5878:** about 150 lines plus the proof: **70-80 min**, or **about 20 min** if the proof stops it.

VERDICT: simplest
edit time ok
derived state: none
visible: nothing until L3 draws the rows; dev I5 pills on 8800 only where a branch or pair really breaks
gaps: three, with owners: band slots for branch rows and for lines sharing a pair (L3, R39); the wide-stroke question, which goes to her if T-5878's proof misses; T-5878's builder is Claude because Gemini can't run vite-node, an exception to her "Neon builds all track rework" that she should hear about
