# T-7021 plan: a line keeps one width through a crossover beside a station

**Call made mid-build, 12-18 17:21 (orchestrator, answering t7021's question 1):** Orchestrator: option A. A crossover single whose offset lies between a host-host LINE_PAIR's two tracks joins that pair stroke, so Edward St draws one stroke at every zoom. Write the close-in look (both host tracks coloured, the X rails bare underneath while trains ride 30) in your report with a crop at z17 and z18, master beside after, so I can judge it; and have check_strokes check absorbed members lie between the two halves. Lady Lane and the single-host cases as planned. Question: "Master probe on Leeds found a surprise at Edward St (line 2, pieces 30 and 12) that disagrees with the plan. The plan assumed line 2 only had two rows there (30 forward, 12 k=1 return), but alt_ends_in emits two LINE_ALT rows there too: 12 k=0 (which ALREADY pairs with 12 k=1 into a LINE_PAIR stroke on master) and 14 (the other scissors leg). So there are 4 rows in host 12s frame: 30 (spine), 12 k=1 (spine), 12 k=0 (LINE_ALT), and 14 (LINE_ALT). Under the plan as written, 30 pairs with 12 k=1 and 12 k=0 pairs with 14, leaving TWO overlapping LINE_PAIR strokes on Edward St instead of one. Optio"

**Call made mid-build, 12-18 17:49 (orchestrator, to t7021):** Review findings: C:\Users\anita\projects\maps\artifacts\trainworld\claude-reviews\t7021-code.md (PASS WITH FIXES, no plan changes). Fix them, run your full tests (agent_cargo.py test, and the ignored t6592_real_saves_two_track_strokes), then on her Leeds save take the zoom sweep the plan asks for, every 0.2 zoom from 14 to 18, at Edward St and Lady Lane, into artifacts/trainworld/scratch/t7021/, and report. As always: ask before you change a test's expected result, loosen a check or change a rule; fix everything else and carry on.

**Call made mid-build, 12-18 18:16 (orchestrator, to t7021):** Visual review: C:\Users\anita\projects\maps\artifacts\trainworld\claude-reviews\t7021-visual.md. Widths pass in every frame shown, but the Edward St X-crossover leaves the frame above z17.0, so the close-in check (z17.4-18.0, both host tracks coloured with the X rails bare underneath) was never shot. Screenshots only, no code change: re-shoot Edward St centred on the crossover at z17.0, 17.2, 17.4, 17.6, 17.8 and 18.0, master and your tree side by side at the same dpr, into artifacts/trainworld/scratch/t7021/, and report the paths.

**Call made mid-build, 12-18 18:22 (orchestrator, answering t7021's question 1):** Answer from the orchestrator: A. Report the six centred after frames with the master frames you already have; the review needs the close-in look at the crossover itself, and master's look there is known from the earlier crops. No master WASM swaps. Question: "I shot after frames dead-centre on Edward St crossover [-1.53950, 53.79872] at z17.0, 17.2, 17.4, 17.6, 17.8, 18.0 (artifacts/trainworld/scratch/t7021/after/edward-xo-line-z*.png) and verified all 6 look clean (both host tracks coloured, bare grey X rails in the gap, train on track). Because my worktree now has the rebuilt after WASM and worker rules disallow git checkout, play.mjs start on master, or overwriting wasm files, I cannot shoot matching master frames at [-1.53950, 53.79872] for z17.2-18.0 from this session. Options: (A) report the 6 centred after frames (plus existing master/lady-l"

**Call made mid-build, 12-18 18:46 (orchestrator, to t7021):** The close check refused landing: C:\Users\anita\projects\maps\artifacts\trainworld\review\close-check-T-7021-2026-12-18.md. ribbonSlots.ts shapeOf leaves out drawnOff, so a line edit that adds or drops a host+crossover pair leaves the other lines on that host piece with stale packing slots and possible overlap (goal L3 further away). Fix it at the owner: whatever decides a row's packing shape reads drawnOff, so packing is recomputed whenever the pairing changes. Add one ribbonSlots test that adds and drops such a pair and checks the neighbours repack. Run your tests (agent_cargo.py test, ribbonSlots.test.ts, typecheck, gates) and report. No new screenshots needed unless the drawing changes.

**Call made mid-build, 12-18 18:59 (orchestrator, to t7021):** Landing stopped: the rebase onto master stopped on a conflict in trainworld/docs/ui-map.md (T-6998 landing 2 changed the same section). Resolve it keeping both changes, each describing what is true now, then run node trainworld/checks/agent-tree.mjs continue t7021, then npm run check --prefix trainworld/app and gates.mjs --change fix, and report. No other changes.

Written 12-18 against master 45564deb6 (T-7008 landed as 4d4e157a7). Read only; nothing built or run except a Python
read of her Leeds save (`pipeline/readsave.py`, scratch script). Paths under `trainworld/sim/src/track/` unless they
start with `app/`, `docs/` or `notes/`.

## What the two shapes are (from the save and the code)
Both are **separate pieces**, not "wider than PAIR_LIMIT_M": on each, one run of the line is on a crossover single and
the other run on a track of its host double beside it, between the same two nodes. `cut_rows` and `stroke_groups`
bucket rows by `rail.e`, so a row on the single and a row on the host can never meet.
- **Edward St** (Line 3, line id 2): forward runs piece 26, 7, then crossover single **30** (nodes 19-18, 82.0 m), then
  4-track piece 13 (platforms slots 1-2, box from 1.6 m off node 19). Return runs 13, then host double **12** (nodes
  18-19, 82.0 m), 7, 26. Single 14 is the X's other leg, unused by the line. 30 runs b-to-a of 12 (host reversed). Piece 7
  and piece 13 already pair, so the single crosses the return's track: an X, rails one pitch apart at each end.
- **Lady Lane** (Line 5, line id 4): forward 38, crossover single **39** (nodes 46-47, 98.4 m), double 36 (33.9 m), 34
  (platform). Return 34, 36, host double **37** (nodes 46-47, 98.4 m, same way as 39), 38. On 38 both runs share one
  track (the grey bare track in debug-lady.png), so the single leaves the return's track: a Y, gap 0 to one pitch.
- Gap between the two rails stays at most one pitch (4 m) on both, far under PAIR_LIMIT_M (26 m). The bulge: two
  one-track strokes side by side are W + 4 m wide where the pair on either side is W (T-6998 L1), z15-16.4.

## Simplest model and invariant
- **Invariant:** a crossover single with one host piece per stretch is, for drawing, a track of that host. A line's rows
  on two neighbouring tracks of a built piece or its crossovers have the same window over their overlap and draw as one
  pair stroke, exactly as two tracks of one piece do today (E19).
- **How:** each routed row on a built crossover single (`net.crossover(e)`, the stored crossover mark first) is read in
  its host's frame: host piece, same way or reversed, and the proportional chainage map `crossover_diamonds` already uses
  (`u * chain_len` on the host, `u * e_len` on the single). `cut_rows` first cuts such a row where its host chain changes
  piece, then cuts and groups as now with each row's frame piece and frame window in place of `rail.e` and `window`. The
  pair is sampled as now, the single's points read through the map. `rejoin_lone` glues lone pieces back, so a row
  that pairs with nothing is sent exactly as on master.
- **Nothing simpler works:** storing the crossover as a host track (one piece, three tracks) rewrites the track model,
  saves and routing for a drawing fault. Bucketing by "pieces between the same two nodes" misses a single over a split
  host (Leeds leg 29 over 27 + 31) and still needs the map for 30's reversed direction. The app or shader only draw what
  the sim groups; they cannot tell two one-track strokes from two lines.
- **Track rules:** 0 rows added, 0 removed. E19 rewritten, 26 words to 29: "Where a line runs on two neighbouring
  tracks of a built piece or its crossovers, that stretch is drawn as one wide stroke down their middle, following the
  tracks." Its code column gains `compile.rs` `HostRun`. Its check column already names 5 tests (MAX_TESTS): the new
  test stays unnamed; `t6592_real_saves_two_track_strokes`, already named, carries the Leeds asserts.
- **Goals:** no refusal, rollback or undo added; nothing made less true. L1 ("A line's width depends only on how many
  lines run beside it") is the point of the fix. L2 (no gaps at joins) is kept by the `joinLineAxes` change below. L4
  unchanged: trains come from `run_samples` on real rails.

## Changes
- **compile.rs `HostRun`:** new method `spans` (per host piece: piece, same way, start and end along the chain) and the
  single-to-host chainage map, the one copy of the map. **capacity.rs `crossover_diamonds`** uses it in place of its
  own span loop (a straight swap: its tests must pass unchanged).
- **wasm/polylines.rs**
  - New small `Copy` frame type (host piece, reversed or not, map) and a fn giving a row's frame from its piece and window
    middle: `None` off a crossover, on a planned single or host, or on a tail merge. `LineRow` carries it (set by
    `cut_rows` pass 1, cleared when `rejoin_lone` glues), with accessors for frame piece and window (own when `None`).
  - One predicate "these two rows may share a stroke" for both `cut_rows` and `stroke_groups` (written twice today):
    same track (piece and key) or neighbouring tracks of the frame piece.
  - `neighbouring_tracks`: keys in, unchanged for its callers; its body moves into a core taking two offsets (the
    single's offset at the middle, sign flipped when reversed) so a single is judged against the host's other tracks.
  - `cut_rows`: pass 1 cuts a crossover row at its host chain's joints (own chainage); pass 2 as now, by frame piece and
    frame window, breaks mapped back to own chainage before cutting, so moved-end bits and travel order stay own-piece.
  - `stroke_groups`: buckets by frame piece, matches frame windows; the same-shape test also compares pieces (a key
    alone matches across pieces); the PAIR_LIMIT_M test becomes rail point distance over k (equal to the offset
    difference on one piece), so one rule covers both.
  - `stroke_lead`: a host row leads before a row on its crossover (the stroke takes the host's piece and window, for
    ribbons and Traffic stretches). `line_polylines_by`'s stroke loop picks the lead's rail by row index, not key (keys
    repeat across pieces); `sample_mid` and the pair chainages read the single through the map (`mid_chainages`
    unchanged: draw.rs uses it). Doc comments on `stroke_groups` and `TrackApi::line_polylines` say a pair may be a host
    track and its crossover.
- **app/src/map/networkLines.ts `joinLineAxes`:** which end of its stroke a row's end meets, and which `across` end, are
  read from geometry (the row's first point nearer the stroke's first or last point), not from `row.dir === stroke.dir`
  and `row.dir === 0`. Same answer on one piece; right on 30, whose a-to-b runs against host 12's.
- **wasm/polylines_tests.rs `check_strokes`:** "missing pair stroke", "off its stretch" and "invalid pair" read each
  row through the same frame fn (a row on a single is checked against its host's stroke and tracks). New test
  `t7021_crossover_beside_its_track_is_one_pair`: on `straight(2, 3000, A at 300, B at 2700)` plus `draw_xo` near A,
  a line whose one run takes the single and the other the host track beside it; it must show both rows naming one
  `LINE_PAIR` stroke whose points meet the pair strokes on either side within `SAME_S`, and `check_i5` holding. If the
  router won't take the single in 2 tries (pinned platform at A, or an exact line), stop and report the shape needed.
- **wasm/mend_tests.rs `t6592_real_saves_two_track_strokes`:** add a count "unpaired crossover stretches" (a line's
  row on a crossover single and its row on the host, overlapping, neighbouring, within PAIR_LIMIT_M, not one pair
  stroke), print each with line, pieces and lon/lat, assert 0. Leeds: every row of line 2 on pieces 30 and 12 and of
  line 4 on pieces 39 and 37 names a `LINE_PAIR` stroke.
- **docs/track-rules.md** E19 as above. **docs/ui-map.md** "Close in, trains keep to their side": "Where a line uses
  both tracks of a built double, over the stretch it uses both" becomes "Where a line uses both tracks of a built double,
  or one track and a crossover beside it, over the stretch it uses both". **notes/T-5473-s5a.md**: stroke rows over a
  host track and its crossover; the lead rule.

## Readers, from a search
| What | Readers (file:line) | Owner |
|---|---|---|
| `cut_rows`, `rejoin_lone`, `stroke_groups` | wasm/polylines.rs:407, :503, :546 (defs), :807-809 | polylines.rs |
| `stroke_lead` | wasm/polylines.rs:583 (def), :823 | polylines.rs |
| `neighbouring_tracks` | wasm/polylines.rs:385 (def), :435, :563; mend_tests.rs:775; polylines_tests.rs:232, :274, :439 | polylines.rs |
| `mid_chainages`, `sample_mid` | wasm/polylines.rs:74, :80 (defs), :566, :830; draw.rs:870; mend_tests.rs:778 | polylines.rs |
| `PAIR_LIMIT_M` | wasm/polylines.rs:373, :567; mend_tests.rs:778; polylines_tests.rs:238 | polylines.rs |
| `line_polylines_by` | wasm/polylines.rs:593, :601 `rows_after`; lines.rs:1135 `dry_click` (hover ghost) | polylines.rs |
| `HostRun`, `crossover()` | compile.rs:39, :873; capacity.rs:887; read-only callers unchanged: cycle.rs:1191, xo_room.rs:301, :437, turns.rs:498, :887, crossovers.rs:932, stations.rs:1535, impact.rs:266 | compile.rs |
| stroke vs member (app) | networkLines.ts:622 `joinLineAxes` (def), :626-632, :1236; :1160-1166 `planOf` pairs (each member's own piece, fine); :1224, :1234 `rowStrokes`; drawnJoins.ts:34, :57 (geometric already); railPolylines.ts:42, :179 | polylines.rs (rows), networkLines.ts (joins) |

## Deletes
- The second copy of the pair test in `cut_rows` (one predicate now); the offset-difference PAIR_LIMIT_M test (point
  distance replaces it); the key-only lead-rail pick in the stroke loop; `crossover_diamonds`' own span loop; the two
  `dir` comparisons in `joinLineAxes`.

## What the player will see
On her Leeds save, Line 3 over the X just before Edward St's box and Line 5 over the crossover about 35 m before Lady
Lane's box draw as one line, the width of the line either side, at every zoom: no bulge at z15-16.4. Close in the two
tracks part along it as on any double: at Lady Lane they start together on the shared track and spread to the two
platform tracks, at Edward St they cross in an X. Traffic view gives the stretch one band, not two. Any line whose two
directions use a crossover and the track beside it draws the same way; everywhere else the rows sent are master's.

Changelog (raw, area map, `--fix`, `--note "fixes unreleased T-6998 L1 bulge too"`): "A line that takes a crossover in
one direction and the track beside it in the other now draws as one line, not two thin ones." No new player text.

## Not asked for
- Nothing visible beyond the fix. Side effect, consistency only: a turn leg on a crossover beside a host track the same
  line runs only one way now pairs with it too (where the host carries both directions it is already paired, as today).
- Idea: a line on a tail merge (two singles side by side off a double's end) could pair the same way. Out of this
  build; its own task if you want it.

## Edit time and derived state
- **Edit time ok.** Per line read: one `crossover()` lookup per row on a marked single (a walk over its two nodes' ports,
  at most 16 host hops), then T-7008's per-piece sort. No whole-world scan, no loop over stops or lines, no cache
  skipped. The hover ghost (`rows_after`) pays the same per line.
- **Derived state: none.** Frames are worked out from the stored joins on every read, like the rows.

## Steps, done command, budget
1. **Probe master first:** add the count to `t6592_real_saves_two_track_strokes` and run it before other edits; note each
   save's count (Leeds should list line 2 on 30/12 and line 4 on 39/37) and print the two rows' keys and windows.
2. **Sweep master** before code, her Leeds save on the tree's own Vite: copy artifacts/trainworld/scratch/t6998/sweep.js
   (Line and Traffic, z14-18 every 0.2), one spot centred on each crossover (lon/lat from the probe's print), shots to
   artifacts/trainworld/scratch/t7021/master/.
3. Code, tests, WASM, the same sweep to `.../t7021/after/`, a contact sheet per spot master beside after. Name any frame
   where the crossover stretch is wider or narrower than the pair either side, shows a step or notch at its ends, where
   a train sits off its track close in, or where anything away from the two stretches differs from master.
- **Stop rules:** each save's count after is 0 and no higher than master's in the same run; the Leeds asserts and
  `t7021_crossover_beside_its_track_is_one_pair` pass; `check_strokes` holds in every existing scene; capacity tests
  pass unchanged; any new I5 break in the real-save tests is reported, not loosened.
- **Done command:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6592_real_saves_two_track_strokes -- --ignored --nocapture`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, `npm run check --prefix trainworld/app`
  - `node trainworld/checks/track-rules.mjs`, `node trainworld/checks/gates.mjs --change fix`
- **Budget:** "App logic" row plus the Rust tests (not `--full`: routes and capacity don't move) and the sweep. No
  benchmarks, no figure diff (service untouched; `crossover_diamonds` is a straight swap).

## Production files
- trainworld/sim/src/track/compile.rs#HostRun#spans
- trainworld/sim/src/track/capacity.rs#crossover_diamonds
- trainworld/sim/src/track/wasm/polylines.rs#LineRow#cut_rows#rejoin_lone#stroke_groups#stroke_lead#neighbouring_tracks#sample_mid#line_polylines_by#line_polylines
- trainworld/sim/src/track/wasm/polylines_tests.rs#check_strokes#t7021_crossover_beside_its_track_is_one_pair
- trainworld/sim/src/track/wasm/mend_tests.rs#t6592_real_saves_two_track_strokes
- trainworld/app/src/map/networkLines.ts#joinLineAxes
- trainworld/docs/track-rules.md (E19), trainworld/docs/ui-map.md ("Close in, trains keep to their side"),
  trainworld/notes/T-5473-s5a.md
- Read only: wasm/draw.rs, app drawnJoins.ts and railPolylines.ts, wasm/tests/scenes.rs, util.rs (`draw_xo`). Overlap:
  check open trees for polylines.rs and networkLines.ts at launch (T-6998 landing 2 edits renderer files only).

## Estimate
Similar: T-7008 (cut_rows/rejoin_lone, +154/-7, about 61 min Neon from launch to landing); T-6955 (stroke_groups
neighbours, +44/-25, 28 min Astra). About 110 lines in polylines.rs, 15 in compile.rs and capacity.rs, 8 in
networkLines.ts, 60 in tests, plus probe and sweep: **about 85 min**, Gemini Neon. One landing.

VERDICT: simplest
