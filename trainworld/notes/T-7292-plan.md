**Call made mid-build, 12-20 19:29 (orchestrator, to t7292):** Design round done: your approach (the drawnEnd stored-axis fallback) failed review (artifacts/trainworld/review/t7292-review.md: it hides real stray dots on non-East-West track). The plan is rewritten on master: read it with git -C C:/Users/anita/projects/maps show HEAD:trainworld/notes/T-7292-plan.md (checked: notes/T-7292-check2.md). Build that: drop zero-length rows where line_polylines_by makes them; back out the drawnEnd readAcross fallback, bandConstants.ts and the NYC zero-stroke test; keep the per-row report and notes as the plan says. Then run the plan's done command, agent_cargo.py test, npm run check, gates.mjs --change fix, and report. Ask before changing any test's expected result, loosening a check or changing a rule.

**Call made mid-build, 12-20 19:32 (orchestrator, answering t7292's question 1):** Confirmed: change i5_breaks as the checked plan's step 5 says, with your two additions (every row longer than SAME_S, and a join check across the missing entry at M). The plan already approved this change; the additions make the test stricter, which is fine. Question: "T-7292 revised step 5 explicitly changes the i5_breaks test assertion from exactly +1 to increasing entries or equal on the same piece. Your resume says ask before changing any test expectation or loosening any check. Please confirm this specific change. I recommend the plan with the added > SAME_S check on all rows and a join check across the missing entry at M, since path indices must stay unchanged."

Rewrite after the t7292 review (artifacts/trainworld/review/t7292-review.md, FAIL "redo simpler"); replaces the 12-20 three-owner plan.

# T-7292 plan: no drawn line row has zero length

Written 12-20 against master b3ffcf3a0 (tree t7292 is on 577698307), from the t7292 worker's dump (its log, codex.jsonl line 32; its notes/T-7292.md in
tree t7292) and a read of the code below. Nothing here was run. Paths are under `trainworld/`.

**Before anything else**
- **The cause, from the worker's dump.** Line 0, run 0: entry 2 is piece 6 `[0, 732.699]`, entry 3 is piece 6
  `[732.699, 732.699]` (zero length, same app entry 2, stretch 0 -> 1), entry 4 is piece 1. Run 1 has the mirror rows.
  The two zero rows sit on neighbouring tracks of one window, so `stroke_groups` pairs them into a zero-length pair
  stroke (drawnBy 2). The app's segment has no direction, `acrossAt` gives axis (0, 0), and the check puts the rail on
  the middle: 2.00 m.
- **Why a zero row exists.** A station placed on a node is an anchor at that end of an incident piece
  (`station_at`, stations.rs: `s = 0` or `edge_len`), so its cut is at the piece end. `derive_parts` (derived.rs) then
  makes an empty part beside it (`d_window` clamps it to `[len, len]`), and every line through the station has a
  zero-length path entry there. This is the routing model working as built; the empty part is how a run goes from the
  station node to the piece's end node. So every double-track line through a node station has this row, which is why
  T-6544 and T-6899 show the same "2.00 m (pair)".
- **The review is right.** The shader (`STROKE_VS`, `ACROSS_GLSL`) can't orient a zero segment either: it falls back to
  `nrm = (0, 1)`, so on track that isn't east-west it draws the pair's two lane dots along the centre line. The tree's
  fallback in `drawnEnd` made I5 quiet over a real stray-dot defect. The fix goes where the zero row is emitted.
- Nothing here differs from her ask, makes a goal less true, or adds a refusal.

## Simplest model and invariant
- **Invariant (R37, E19, I5): every row `line_polylines` emits, routed or stroke, is longer than `SAME_S` (1 mm).**
  A row is something the map draws; a zero-length one has nothing to draw and no direction.
- **One owner: `line_polylines_by` (sim/src/track/wasm/polylines.rs).** It drops every routed row whose window is
  `<= SAME_S` once, right before `cut_rows`, for all four row kinds. Terminal rows (`end_walk`) and alt rows already
  apply this exact filter; spine and turn rows didn't. `cut_rows` only splits rows at breaks more than `SAME_S` inside
  them (`split_row_at`), so no zero row can come out of it, and `stroke_groups` never sees one.
- **Rows join by order, not by entry number.** A dropped row leaves a gap in a run's entry numbers (entry 2 then 4).
  `consecutive_rows` (sim) and `consecutiveRows` (app) today say "same run and branch, and entry + 1 or same entry on the
  same piece". Rows are emitted in travel order per run and branch, and `i5_breaks` (polylines_tests.rs) already asserts
  that adjacent rows of one chain are consecutive by that test. So the entry clause adds nothing; it becomes "adjacent,
  same run and branch". One clause instead of two, and the join across a node station stays checked and its lone row
  still takes its pair target (`row_pair_targets`).
- **`entry` keeps its meaning (the path index).** Stands name their spine entry by it (`stop_stands_in`, `via_entry`).
- **Why nothing simpler:**
  - Fixing it in the app (`rowStrokes` or `StrokeBuilder` skipping zero segments) leaves the zero pair stroke in the
    sim, so the row has no stroke and `drawnJoinBreaks` reports "stroke missing"; three places then special-case it.
  - Keeping the zero row but marking it "not drawn" needs a third `drawnBy` meaning beside "drawn by stroke k" and
    "draws itself" (-1). A second state to keep in sync.
  - Not cutting at a piece end (no empty part) is the cleanest model, but it changes routing parts, saves and paths.
    That is a separate design (see "Not asked for").
- **Track rules:** adds 0 rows, removes 0. R37's checks column may name the new test (no new rule).

## Changes
1. **Back out of the tree** (t7292): the `drawnEnd` fallback (the `readAcross` branch), all of bandConstants.ts
   (`readAcross` has no other reader), and the "NYC piece 6 ends in a point stroke" case in drawnJoins.test.ts (it feeds
   a zero-length stroke, which can no longer exist).
2. **Keep from the tree:** `drawnJoinBreaks` reporting each side's miss from its own row end ("drawn row R is N m off
   its rail (parted)"), with `drawnEnd`'s rail taken along the segment axis only (`acrossAt`, as master), and its half
   gap as `laneVal * LANE_M / 2` (the shader's own `0.5 * G`) in place of `HALF_GAP_M` (the sim pitch). The
   `|a.p - b.p|` comparison stays gone. The notes/T-7292.md diagnosis stays, its last section rewritten to this fix.
3. **Sim, `line_polylines_by`:** one `retain` on `routed` before `cut_rows` drops rows with window `<= SAME_S`; delete the
   alt rows' own copy of the check. `end_walk` keeps its filters (runrows.rs reads it too).
4. **Sim, `consecutive_rows`; app, `consecutiveRows` (railPolylines.ts):** same run and branch only; `ChainRow` drops
   `entry` and `piece`. Their callers pass adjacent rows already (table below).
5. **Sim test helper `i5_breaks`:** its "entries in order" assertion becomes "entries never go back" (`q.entry > p.entry`,
   or equal on the same piece), and it asserts every row, routed and stroke, spans more than `SAME_S`. Every `check_i5`
   caller then guards the invariant.
6. **Stop rule:** if a stand names a dropped row (`check_i5`'s "stand's entry" panics), the fix is in `stop_stands_in`'s
   segment pick (take the segment past a zero one, same `SAME_S` rule), not in the test. Any other test whose expected
   result names a zero row: stop and ask (question.py), with the test, expected and got.

## Readers, from a search (file:line on master)
| Thing | Defined | Readers |
|---|---|---|
| routed rows pushed | polylines.rs:1058 spine, :1089 turn, :1120 terminal, :1143 alt (own filter :1133) | `cut_rows` :1147 (only reader); `stroke_groups` :1148, `rejoin_lone` :1149 after it |
| `consecutive_rows` | polylines.rs:928 | `row_pair_targets` :955, :958 |
| `consecutiveRows` | app/src/workers/railPolylines.ts:261 | `i5Breaks` :298; app/src/map/drawnJoins.ts:110 (`drawnJoinBreaks`); app/src/map/networkLines.ts:690 (`joinLineAxes`) |
| chain order assertion | sim/src/track/wasm/polylines_tests.rs:115-116 (`i5_breaks`) | `check_i5` :388; `check_drawn_joins` :191-193 finds adjacent spine rows by piece |
| stand `via_entry` | polylines.rs:1250-1253 (`stop_stands_in`, segment pick :1225) | polylines_tests.rs:408-414; app railPolylines.ts:234 (parsed, read nowhere else) |
| `appEntry` per row | polylines.rs:1035, :1058 | networkLines.ts:173-174 (`spineEntries`), :194-198 (`matchRunRows`, by app entry; a zero part shares its app entry with the part beside it) |
| row points (spines) | `line_polylines` | checks/held-saves.mjs:82-91 (compared by distance; two duplicate points gone change nothing) |
| zero windows already skipped | mend_tests.rs:832, :859-864 | (unchanged) |
| `drawnEnd`, `drawnJoinBreaks` | drawnJoins.ts:50, :102 | clockInvariants.ts:44; drawnJoins.test.ts |
| `HALF_GAP_M` | app/src/map/trackStrokes.ts:421 | networkEdges.ts:202-203, networkMarks.ts:180, strokeWidth.test.ts:686 stay; drawnJoins.ts:65 goes |
| `readAcross` | tree only (bandConstants.ts) | tree drawnJoins.ts only; backed out |

One owner each: rows are `line_polylines_by`'s; the join rule is `consecutive_rows`, with the app's copy in
`consecutiveRows` (two languages, same one clause); the drawn check is `drawnJoinBreaks`.

## Deletes
- The tree's `drawnEnd` fallback, `readAcross`, and its zero-stroke test case.
- The alt rows' `b - a <= SAME_S` check in `line_polylines_by` (the one `retain` covers it).
- The entry arithmetic in `consecutive_rows` and `consecutiveRows`, and `ChainRow`'s `entry` and `piece`.
- In `drawnJoinBreaks`: the `|a.p - b.p|` comparison and the `HALF_GAP_M` import (as the tree has it).
- No system is replaced; saves are untouched (rows are rebuilt from the network on load).

## What the player will see
At close zoom, a line on double track through a station placed on a track joint no longer draws two stray dots of its
colour between the rails there, on track that doesn't run east-west. On 8800 and dev builds, the red "I5 parted rails"
banner stops showing for these lines, and a real parted join names the row that is off. No new text. No changelog item
unless the worker's game run shows the dots on master; then one `--fix` item, area schematic.

## Not asked for
- Idea, internal (no question for Anita): a station on a node cuts its piece at the piece end, making an empty routing
  part on every line through it. Making a node station cut nothing would remove the empty part at the source. It
  changes routing parts and saves, so it is its own design round if the orchestrator thinks it pays.

## Edit time and derived state
- **Edit time ok.** One `retain` over a line's rows per `line_polylines_by` call; the join rule gets cheaper. No
  whole-world scan, no skipped cache, no per-edit work added.
- **Derived state: none.** Rows are rebuilt per line from the network.

## Test and fixture
- **Sim regression** (polylines_tests.rs): `chain(api, None)` (docs/test-scenes.md), plus a 200 m station placed with
  the station tool on node M (kind 1, so its anchor is at a piece end), a line W, M, E set with trains. It shows: no row
  of the line spans `<= SAME_S` (master has two), and `check_i5` passes with the join across M checked.
- **App:** drawnJoins.test.ts keeps the tree's displaced 2 m control, rebuilt on a stroke with length: the moved row is
  reported by its own index at 2.00 m. Existing cases pass unchanged (T-7156's 0.76 m reports on its one side).
- **Done:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, then `agent_cargo.py wasm`;
  `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app src/map/drawnJoins.test.ts`; one
  play.mjs rerun of the two NYC `across` edits on the worker's own Vite: no I5 banner. Then
  `node trainworld/checks/gates.mjs --change fix`.
- **Budget:** "Trip figures, sim" row without `--full` (no route or capacity change) plus the one game run. No benchmarks.

## Production files
- `sim/src/track/wasm/polylines.rs#line_polylines_by#consecutive_rows`
- `sim/src/track/wasm/polylines_tests.rs#i5_breaks` and the new test (a new fn; `#*` if gates wants it)
- `app/src/workers/railPolylines.ts#consecutiveRows#ChainRow`
- `app/src/map/drawnJoins.ts#drawnEnd#drawnJoinBreaks`
- `app/src/map/drawnJoins.test.ts#*`
- `app/src/map/bandConstants.ts` back to master (no edit lands)
- `notes/T-7292.md`; `docs/track-rules.md` R37 checks column only if the test is named there
- Only if step 6's stop rule hits: `sim/src/track/wasm/polylines.rs#stop_stands_in`
- Overlap: check the "taking" marks for polylines.rs and railPolylines.ts before starting.

## Estimate and builder
- About 55 min of one worker: 5 min back-out, 15 min sim change and test, 15-20 min Rust suite and WASM build, 10 min
  app edits and test, 5-10 min NYC rerun and gates.
- Similar: the t7292 run itself (16 min, diagnosis plus an app-only fix), T-7008 (a polylines.rs pair fix, +154/-7).
- Builder: resume the t7292 Astra worker in its tree (it holds the repro and the dump); Gemini Neon fits as well.

VERDICT: simplest
