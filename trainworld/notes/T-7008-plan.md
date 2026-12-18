# T-7008 plan: a double split by a station draws as one pair

**Call made mid-build, 12-18 15:33 (orchestrator, to t7008):** Review findings: artifacts/trainworld/claude-reviews/t7008-review.md (PASS, four non-blocking). Fix them now. Finding 1 (PLAN CHANGE, accepted: it makes the plan's own promise true, rows that already paired or pair with nothing are sent as master's): cut_rows takes breaks only from rows on the same or a neighbouring track that overlap the row. Finding 2: the Leeds save path in t6592_real_saves_two_track_strokes resolves from both the tree and the main checkout (copy the both-locations default the reviewer names) and panics if missing, never silently skips. Finding 3: the mismatches assert allows a double pushed wider than PAIR_LIMIT_M. Finding 4: correct the claim in notes/T-7008.md (check_strokes runs on built scenes only). Then agent_cargo.py test, the real-saves test with --ignored, check, wasm, typecheck, gates, and report. A failing test: fix your own code and carry on; ask before changing a test's expected result or loosening a check beyond these.

Written 12-18 against master 052421083 (T-6955, T-6966 and T-7004 landed). Read only; nothing run. Paths under
`trainworld/sim/src/track/` unless they start with `app/`.

## The fault
`wasm/polylines.rs` `stroke_groups` puts two routed rows of a line into one stroke only when their piece windows match
(`same_window`, within `SAME_S`). On her Leeds save, line 3, piece 26 (351.6 m) and piece 16 (255 m): station 34 cuts
the forward run's track into two path entries, `[0, 170]` and `[170, 336]`, while the return runs the other track as one
entry, `[0, 336]` (T-7004's probe, notes/T-7004.md). No window matches, so all three rows draw themselves: two one-track
strokes side by side for 350 m. Nothing about high speed causes it; any line whose two runs are cut at different places
on one double has it (a stop only one run makes, a shunt leg, a turn leg over part of a piece).

## Simplest model and invariant
- **Invariant:** on any piece, a line's routed rows that overlap on two neighbouring tracks have the same window over
  that overlap, so `stroke_groups` pairs them exactly as it pairs any double today.
- **How:** before `stroke_groups`, cut each routed row at the window ends of the line's other routed rows on the same
  piece (breaks within `SAME_S` of each other or of the row's own ends are one break). Group the cut pieces with
  `stroke_groups`, unchanged. Then glue back the neighbouring pieces of one row that ended up in no stroke of two or
  more, so a row that pairs with nothing is sent exactly as on master.
- **Why cut the row and not the stroke:** the app already draws one app entry from several rows with different strokes
  (`entryOf` in app/src/map/networkLines.ts makes a `cut`), which is how the forward rows `[0, 170]` + `[170, 336]`
  are drawn today. Cutting the return row the same way, into `[170, 336]` + `[0, 170]` in its travel order, reuses that
  path untouched. Each piece keeps its row's run, entry, app_entry, stretch, nodes and branch.
- **Nothing simpler works:**
  - **One stroke per piece over the union window:** it takes one stretch for both sides of station 34, so the Traffic
    width is wrong past it. `joinLineAxes` (networkLines.ts) would also join the stroke's two far ends to each other at the
    `[0, 170]` to `[170, 336]` joint.
  - **One row drawn by several strokes** (`drawn_by` as a list): new code in `rowStrokes`, `joinLineAxes`, `entryOf` and
    `drawnJoinBreaks`, all for a shape the app already handles as several rows.
  - **The app or the shader:** they only draw what the sim groups; E19 lives in the sim.
- **Track rules:** 0 rows added, 0 removed. E19 is rewritten shorter (30 words to 26), dropping "between the same two
  places": "Where a line runs on two neighbouring tracks of a built piece, that stretch is drawn as one wide stroke down
  their middle, following the tracks." Its test column gains the new test. No goal is made less true: L2 ("A line's
  drawn path has no gaps at joins, on any save") and L1 (width depends only on lines beside it) get truer, and nothing is refused or undone.

## Changes
- **wasm/polylines.rs**
  - New fn `cut_rows` (beside `stroke_groups`): per piece, the sorted, deduplicated window ends of the line's routed
    rows; each row is replaced, in place and in its travel order, by its pieces between the breaks inside its window.
    A piece keeps the index of its source row. Moved bits (1 a, 2 b) stay only on the piece whose window reaches that
    end of the piece. `LineRow` (and `Rail`, if needed) derive Clone.
  - New fn `rejoin_lone`: after `stroke_groups`, neighbouring pieces of one source row that are both in groups of one
    become one row again, its window the two joined. Group member indices are remapped to the final rows.
  - `line_polylines_by`: `cut_rows`, then `stroke_groups`, then `rejoin_lone`, before `drawn_by` is set. Sampling,
    `stroke_lead`, `put` and the stroke rows are unchanged (a stroke's window is its lead piece's).
  - `stroke_groups`: unchanged. Its doc comment: rows are cut to each other's breaks first.
  - The `line_polylines` doc on `TrackApi`: a routed row is an entry, or a piece of one cut where another row of its
    line ends on that piece; pieces of one entry are consecutive with the same entry.
- **app/src/workers/railPolylines.ts `consecutiveRows`:** also true for the same run, branch and entry on the same
  piece (a cut entry's next piece), so I5, `joinLineAxes` and `drawnJoinBreaks` join a cut row across its cut. Today two
  rows never share run, branch and entry, so this changes nothing else.
- **wasm/polylines_tests.rs**
  - `i5_breaks`: the "entries in order" assert accepts the same entry on the same piece, as `consecutiveRows` does.
  - `check_strokes`: the "missing pair stroke" check runs on any earlier row of the piece whose window overlaps by more
    than `SAME_S` (not only the same window), with `fits` over the overlap only. That makes every `check_i5` caller,
    real saves included, check the invariant.
  - `check_i5`: the stand's entry is the nearest of the rows with that run and entry, not the first.
  - New test `t7008_double_cut_on_one_track_is_one_pair`: the line's rows on the piece all name pair strokes, the
    strokes cover the piece window without overlap, and `check_i5` holds. Shape: copy Leeds line 3 at piece 26 onto
    `double_line()` (wasm/tests/scenes.rs, `crate::track::wasm::test_util::scenes`) after reading why only one run
    is cut there (first step below). If it doesn't reproduce in 2 tries, stop and report the shape needed.
- **wasm/mend_tests.rs `t6592_real_saves_two_track_strokes`** (ignored): add her Leeds save (env `T7008_SAVE`, default
  `artifacts/trainworld/scratch/t6904/trainsworld-leeds-day-2.save`, as `t6431_boblovespi_joins_meet` does) beside
  NYC and Tallinn. Assert every line 3 row on pieces 26 and 16 names a `LINE_PAIR` stroke; print each save's
  "unpaired neighbouring stretches" count and, per stretch, line, piece and lon/lat (the sweep picks its regular-line
  spot from this list).
- **docs/track-rules.md** E19 as above. **docs/ui-map.md** "Close in, trains keep to their side": "uses both tracks
  of a built double between the same two places" becomes "uses both tracks of a built double, over the stretch it
  uses both". **notes/T-5473-s5a.md**: the routed-row line under `line_polylines` and the I5 line, as in the doc
  comment.

## Readers, from a search
| What | Readers | Owner |
|---|---|---|
| `stroke_groups` | wasm/polylines.rs:404 (def), :665 | polylines.rs |
| `line_polylines_by` | wasm/polylines.rs:451 `line_polylines_in`, :459 `rows_after`; lines.rs:1135 `dry_click` (T-6966 hover ghost) | polylines.rs |
| routed rows, `drawn_by` (app) | networkLines.ts:626 `joinLineAxes`, :1160 `planOf` pairs, :1168 `drawnRows`, :1224/:1234 `rowStrokes`; drawnJoins.ts:57; railPolylines.ts:42 `drawnRows`, :123, :179 `lineRailsOf`; lineToolAhead.ts:79 hover preview; clockMain.ts:475 | polylines.rs |
| `consecutiveRows` | railPolylines.ts:217 (def), :254 `i5Breaks`; networkLines.ts:635 `joinLineAxes`; drawnJoins.ts:60 | railPolylines.ts |
| `same_window` | wasm/polylines.rs:380 (def), :409; polylines_tests.rs:198, :396; mend_tests.rs:756 | polylines.rs |
| entry order (Rust) | polylines_tests.rs:116 "entries in order", :288 stand's entry | polylines_tests.rs |

`matchRunRows` / `spineEntries` (networkLines.ts:167-186) group spine rows by `appEntry` and turn rows by run, piece,
way and branch, so a cut row's pieces land in their entry's group with no change. `stop_stands_in` reads
`line_entries`, not routed rows: unchanged. The hover ghost (`rows_after`) gets the pairs for free.

## Deletes
- Nothing goes. (`same_window` stays: `stroke_groups` still matches cut pieces by it.)

## What the player will see
On her Leeds save, line 3 near Marcelo Bielsa Way (piece 26, about 350 m, and piece 16, about 255 m) draws like the
rest of its double: one wide stroke with the high speed middle (white zoomed out, pale with a thin centre line close
in), instead of two one-track strokes side by side. A regular line in the same spot today also draws as two one-track
strokes there: zoomed out they overlap into about the pair's width, but each has its own casing and round ends where it
meets the pair on either side; close in in Line view the see-through gap between the tracks is missing; in Traffic view
each track carries its own traffic band instead of the pair's one band. After, it is one pair stroke, cut at station 34
into two that meet there, as on any double where both runs stop. Everywhere a line's rows already paired or pair with
nothing, the rows sent are the same as master's. The hover ghost when adding a stop shows the same pairs.

Changelog (raw, area map, `--fix`): "A double track where a station sits on only one of the tracks now draws as one
line down the middle, not two thin ones." No new player text.

## Not asked for
- Nothing visible beyond the fix. Side effect, consistency only: where two of a line's rows run the same track over
  part of a piece (a turn leg over part of a spine row), the overlap now shares one stroke, as E19 already does for
  whole matching windows; a faded line there no longer draws twice at 55%.

## Edit time and derived state
- **Edit time ok.** Per line, one sort of each piece's window ends among that line's own rows (already bucketed by
  piece in `stroke_groups`); no whole-world scan, no loop over stops or lines, no cache skipped. The same per-line cost
  in `rows_after` per hover.
- **Derived state: none.** Rows are worked out from the stored plan, tracks and runs on every read, as now.

## Steps, done command, budget
1. **Probe first, master's figure:** run `t6592_real_saves_two_track_strokes` with the Leeds save added, before any
   other edit; note each save's count and why only one run is cut on piece 26 (print line 3's rows there: run, entry,
   key, window, and the stops each run makes on the piece).
2. **Sweep master first** (deciding check, before code): copy `artifacts/trainworld/scratch/t7004/sweep_t7004.js` (its
   `setView` checks `aria-pressed` on the view button) and `compare_sweep.py`. Her Leeds save, z14 to z18 every 0.2:
   piece 26 in Line and Traffic, and one regular-line spot from the probe's list (NYC or Leeds) in Line and Traffic.
   Shots to `artifacts/trainworld/scratch/t7008/master/`, from the tree's own Vite before the first edit.
3. Code, tests, WASM, then the same sweep to `.../t7008/after/` and a contact sheet per spot, master beside after.
   Name any frame where the pair is not one stroke over the whole piece, shows a step or notch at the station or the
   piece ends, or where anything away from those stretches differs from master.
- **Stop rules:** the probe's count after is no higher than master's on every save in the same run, and the Leeds
  assert passes; `t7008_double_cut_on_one_track_is_one_pair` passes; any new I5 break in the real-save tests is
  reported, not loosened.
- **Done command:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6592_real_saves_two_track_strokes -- --ignored --nocapture`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/boot-smoke.mjs --city nyc`
  - `npm run check --prefix trainworld/app`
  - `node trainworld/checks/gates.mjs --change fix`
- **Budget:** "App logic" row plus the Rust tests (not `--full`: routes and capacity don't move) and the sweep. No
  benchmarks, no figure diff (service untouched).

## Production files
- trainworld/sim/src/track/wasm/polylines.rs#cut_rows#rejoin_lone#line_polylines_by#stroke_groups#LineRow#line_polylines
- trainworld/sim/src/track/wasm/polylines_tests.rs#i5_breaks#check_strokes#check_i5#t7008_double_cut_on_one_track_is_one_pair
- trainworld/sim/src/track/wasm/mend_tests.rs#t6592_real_saves_two_track_strokes
- trainworld/sim/src/track/drawn.rs#Rail (only if Clone is needed)
- trainworld/app/src/workers/railPolylines.ts#consecutiveRows
- trainworld/docs/track-rules.md (E19), trainworld/docs/ui-map.md ("Close in, trains keep to their side"),
  trainworld/notes/T-5473-s5a.md
- Read only: app/src/map/networkLines.ts, app/src/map/drawnJoins.ts, wasm/lines.rs, wasm/tests/scenes.rs.
- Overlap: no open tree touches polylines.rs or railPolylines.ts; t6837 changes networkLines.ts, which this plan only reads.

## Estimate
Similar: T-6955 (stroke_groups neighbouring tracks, +44/-25, 28 min Astra); T-6004 (stroke_groups itself, +198/-217,
62 min Opus); T-7004's Leeds sweep took about 20 min of its run. About 70 lines in polylines.rs, 30 in tests, one in
railPolylines.ts, plus probe and sweep: **about 70 min**, Gemini Neon.

VERDICT: simplest
