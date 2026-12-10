# T-6004 plan: a line draws one stroke per stretch of track (half 2 of the 12-10 diagnosis)

**Calls made mid-build, 12-10 (orchestrator 10):** `RailAt::mid` goes; `sample_mid` averages both rails 1:1 at the union
of their chainages (one mean, the same points on plain rails). Line view changes too on an own-ways double such as
Madara's (a line drawn once per track there becomes one ribbon, 0.8-0.9% of pixels at z17): the same fault, so the same
fix; "Line view unchanged" below holds only for standard doubles.

Read-only plan against master 84b114981. Paths under `trainworld/` unless they start otherwise. Nothing here was run;
the Madara cause is read from the code and must be confirmed in step 1 before any edit.

## Why her Madara stretch doubles, and only in Traffic view
- **The sim sends two rows there.** E19 (`wasm/polylines.rs` `pair_rows`) folds a line's rows into one stroke only
  when a forward spine row and a return spine row share a piece and window, with the same faded and blueprint bits,
  on a double that is drawn as one stroke (`!drawn_by_track`: not tracks running ways of their own, not pushed apart
  by a station's platforms), both rails `plain` and one pitch apart. Anywhere else each row is its own stroke on its
  own rail. Purple is paired almost everywhere; east of Madara one of those tests fails, so it is two strokes, one per
  track. Which test fails is step 1's reading (likely `drawn_by_track` or not `plain`; T-5244 notes a Madara bypass).
- **Line view hides it, Traffic view does not.** Both strokes take the same slot, and the ribbon pull moves each from
  its rail toward the middle by at most 0.4 line widths (`ribbonPull`, docs/ui-map.md "fold back onto the piece's
  centre line"). In Line view what is left of the 4 m apart (1-2 px at zoom 16-17) is swallowed by strokes 0.8-1.24
  line widths wide. In Traffic view each stroke is its riders' width (`rendererShaders.ts` `tk`/`lineK` are 1 for a
  traffic line), and T-5878's widening to span the double (`rendererShaders.ts`, the `trafficLine && !shared` line)
  applies only to a lane-255 pair stroke, never to these lane-0 rail strokes. So two thin strokes show side by side,
  "twice usual width", only there.
- **Bastioni is the same fault.** Line 4 runs only its return run, out and back over a double: both legs are return
  rows, which E19 never pairs; on piece 505 Lines 2 and 17 are unpaired because a station pushes the tracks apart.
  Bastioni also shows in Line view because Line 4's two legs read different return-band entries, so they land in
  different slots. Kaubamaja (the grey gap) is half 1, T-5464, not this.

## Simplest model and invariant
- **Invariant:** for each line, every routed row (a path entry on its track) is drawn by exactly one stroke, and each
  stretch of a piece (piece and window) a line runs has exactly one stroke, whatever run, leg, branch or faded bit.
  Rows on one track share a stroke on that rail; rows on both tracks of a double share one on the middle, where the
  double's tracks are a pitch apart as drawn (one stroke, or ways of their own). Where the tracks are drawn apart for
  another reason (a station pushes them apart, one is still a blueprint, three or more tracks) each track keeps its
  own stroke, so the stroke never leaves its rails and a planned track still shows as planned.
- **Model: one place, the sim, decides strokes; routed rows and strokes are separate rows.** `line_polylines_in` builds
  a line's routed rows (spine, turn, terminal, alt) as now, each with its own rail points, then groups them by piece and
  window. A group of two or more becomes one **stroke row**, appended after the line's routed rows; each member names
  it in `drawn_by`. A lone row draws itself. Every view reads the same rows, so no view can disagree.
- **Why not simpler:**
  - Widening `pair_rows`' tests while hidden rows keep no points: I5 keeps its pair slack and reversed-points special
    cases, now for every kind of group (same-direction legs too). Separate stroke rows let I5 check routed rows on
    their own rails with no slack at all (the slack code goes).
  - Folding in the app (the old `rowSides`, or `drawnOn` today) is a second place deciding strokes; T-5854 deleted one.
  - Widening lane-0 strokes in Traffic view fixes one zoom and leaves Bastioni's Line-view slot split.

## Places that change
- **sim/src/track/wasm/polylines.rs**
  - `SpineRow` becomes the one row struct for all four kinds (adds run, entry, branch). The spine, turn, terminal and
    alt sections push into one per-line list; one emitter writes rows (today's four copies of the 17-number row go).
  - `pair_rows` is replaced by `stroke_groups`: rows bucketed by piece, plus the track unless the piece is a double
    whose tracks may share a stroke (`edge_tracks == 2` and not pushed apart by a spread, not `edge_planned`; own ways
    allowed). Inside a bucket, rows join a group when their windows match within `SAME_S` (a scan of the bucket, not a
    rounded float key, so no window splits on a rounding edge). One predicate decides "may share", next to
    `drawn_by_track`, which it does not replace (bare track keeps its rule).
  - Per group of two or more: one stroke row with every column of its lead (its run, entry, branch, app_entry, dir,
    stretch, kind bits), the group's window, `drawn_by` -1. Lead: the first spine member whose faded bit is clear, else
    the first member whose faded bit is clear, else the first; a spine lead keeps the stroke in its band. Flags: new
    `LINE_STROKE` (256), `LINE_PAIR` when two tracks, faded only if every member is faded. Blueprint needs no rule: two
    tracks only share a stroke on a piece with no planned track. Points: one track, its rail; two tracks, the mean of
    the two tracks' rails 1:1 (never weighted by member count), sampled at the union of their chainages (plain rails
    keep `RailAt::mid`).
  - Members keep their own points; `drawn_by` is the stroke's index among the line's stroke rows. Stride stays 17.
  - Doc comments: the flags block, `line_polylines` (the layout).
- **app/src/workers/railPolylines.ts:** `LINE_STROKE`. `lineRailsOf` splits a line's rows into `rows` (routed) and
  `strokes`. `i5Breaks` skips stroke rows; `pairs`, `slack` and the reversed `ends` go, as every routed row has points.
- **app/src/workers/protocolState.ts:** `LineRails.strokes`; the `drawnBy` comment.
- **app/src/map/networkLines.ts `rowStrokes`:** the loop over `lr.rows` works out each row's band as now (members
  still end their run's spine for terminal rows) but draws only rows with `drawnBy` -1. Then each stroke row is drawn
  with the same per-row code (its columns are its lead's, branch included, so the `q.branch === -1` band lookup, way
  and stretch come out as the lead's would; a terminal-led stroke reads `ended` like its lead) and members take
  `rowStroke` from it. The stroke pass reads `ended` but never writes it. `drawnOn` and `fwdStroke` go. A stroke starts
  its own distance along at 0.
- **Tests (sim/src/track/wasm/polylines_tests.rs):** each must show its claim and I5 (`check_i5`).
  - One helper, `routed(rows)`, drops `LINE_STROKE` rows (stroke rows carry their lead's kind bits). Every flag or
    chain reader goes through it: `join_gaps`, `check_i5`, the turn-row count (:768), the construct_all check (:806),
    the terminal/alt filters (:926-927, :1005) and `crossover_tests.rs` (:1770-1779). `drawn_pts`, `slack`,
    `PAIR_COVER_M` go.
  - t5878 plain-double test: one stroke row per plain two-way entry, its points at the mean of the two rails
    (`rail_polylines`), both members naming it.
  - `t5878_double_with_own_ways_pairs_nothing` becomes the own-ways case: one stroke row per group, PAIR set.
  - Island spread (`double_track_with_islands_and_turnback_crossovers` scene): on a pushed-apart piece each track
    keeps its own stroke (no PAIR), and the plain pieces either side get one stroke over both.
  - A double with one built and one blueprint track: the line's rows on the two tracks stay two strokes, the planned
    one with its blueprint bit.
  - Out and back (Bastioni): a run whose legs pass both tracks of one piece gets one stroke there.
  - Single track (`run(1, ...)`): a two-way line's rows share one stroke on the rail, no PAIR bit.
- **sim/src/track/wasm/mend_tests.rs** `t5531_real_saves_hold_invariants`: print strokes over two tracks and members
  per save in place of "pairs N of M".
- **Docs:** track-rules.md E19 (rule: "All of a line's rows over one window of a piece are drawn as one stroke: on the
  rail where they share a track, on the middle of a double's two rails where they use both, unless a station pushes
  the tracks apart or one is still planned there."; code
  `stroke_groups`; checks the new tests and `app/map/strokeWidth.test.ts`). docs/ui-map.md: the two sentences on pair
  rows (the `rowStrokes` sentence, and "a line run both ways over a plain double is one row"). notes/T-5473-s5a.md:
  the row layout, `drawn_by`, bit 256, I5 without pair slack.

## Readers, from a search (master 84b114981)
| What moves | Readers (file:line) | Owner |
|---|---|---|
| `drawn_by` (run-0 entry -> stroke index) | polylines.rs:471-487, :915-918; railPolylines.ts:57, :74, :97, :138-144, :188-193; networkLines.ts:1155; protocolState.ts:495; polylines_tests.rs:136-149, :158, :245, :362, :959, :984; notes/T-5473-s5a.md:43-44 | polylines.rs |
| `LINE_PAIR` (stroke rows only) | polylines.rs:19-27, :486; railPolylines.ts:13, :188, :190; networkLines.ts:8, :1160, :1171 (lane 255, `own`); polylines_tests.rs:149, :955, :984; mend_tests.rs:419 | polylines.rs |
| `pair_rows` -> `stroke_groups` | polylines.rs:368-396, :470-476 | polylines.rs |
| stroke rows (`LINE_STROKE`, lead's columns) | app reads them only from `LineRails.strokes`, so `lr.rows` readers are unchanged: networkLines.ts:186-188 (`spineEntries`), :1040 (`taken`), :1033-1046 (`bandIn`), :1142-1171, :1197; network.ts:333 (`rowEdges`, pieces only); railPolylines.ts:105-125 (`linesById`, contiguous per line), :200-229 (skips them); sim tests through `routed`: polylines_tests.rs:162-167, :206-224, :233, :768, :806, :926-927, :1005; crossover_tests.rs:1770-1779; stubturn_tests.rs:110-114; mend_tests.rs:416-419 | polylines.rs |
| "may share a stroke" (new predicate) | polylines.rs `stroke_groups` only; `drawn_by_track` (compile.rs:377-379) and its readers unchanged | compile.rs |
| hidden rows' points (back) | railPolylines.ts:98, :138-145; polylines_tests.rs:128-131, :140-143 | polylines.rs |
| `drawnOn`, `fwdStroke` | networkLines.ts:1138, :1155, :1158-1162, :1168 | networkLines.ts |
| pair stroke width (unchanged) | rendererShaders.ts:348; strokeWidth.test.ts:120 | rendererShaders.ts |

## Deletes
- `pair_rows`; the four hand-written row emitters (one emitter).
- App: `drawnOn`, `fwdStroke` (networkLines.ts); `pairs`, `slack`, the reversed `ends` (railPolylines.ts).
- Sim tests: `drawn_pts`, `slack`, `PAIR_COVER_M`.

## What the player will see
East of Madara in Tallinn, purple and salmon are each one line over the double in Traffic view, as on the rest of their
route; Line view looks as before. At Bastioni (pieces 106-408), purple, red and salmon sit side by side at zoom 16 and
17 rather than red covering the ribbon. Anywhere a line uses both tracks of a double whose tracks run ways of their
own, or a run goes out and back over a double, it is one line. On a piece where a station's platform pushes the two
tracks apart (Bastioni's 505), or one track is still a blueprint, each track keeps its own line as today, so zoomed in
the line follows its rails round the platform and a planned track still shows as planned. Nothing else moves. No new text. One changelog item, map area,
`--fix`, note "fixes unreleased T-5854's Bastioni look": "A line on both tracks of a double track is drawn once in
every view, not twice side by side".

## Edit time and derived state
- **Edit time ok.** Grouping is one hash map per line over its own rows; `line_polylines_of` still runs only for
  changed lines. No whole-world scan, no loop over stops or pairs, no whole-save work per edit or preview.
- **Bytes go up:** hidden rows get their points back and each group adds a stroke. Ask for one `perf_bench` NYC run
  and report the line rows' bytes and memory against master.
- **Derived state: none.** Stroke rows are built on each read from the stored plan and tracks, like the rows.

## Production files
- sim/src/track/wasm/polylines.rs; sim/src/track/compile.rs (the "may share a stroke" predicate beside
  `drawn_by_track`); app/src/workers/railPolylines.ts; app/src/workers/protocolState.ts; app/src/map/networkLines.ts.
- Tests: sim/src/track/wasm/polylines_tests.rs, crossover_tests.rs, mend_tests.rs.
- Docs: docs/track-rules.md (E19), docs/ui-map.md, notes/T-5473-s5a.md, notes/T-6004.md (step 1 reading, shots).
- Read only: rendererShaders.ts, lineBands.ts, trafficBands.ts, strokeWidth.test.ts.
- **Shared with T-5464 (building, tree t5464):** docs/ui-map.md (other paragraph), docs/track-rules.md (R39 vs E19);
  T-5464 reads `rowStrokes` and this edits it. No code file in common; whichever lands second rebases.
  tw/t5861b also edits mend_tests.rs and track-rules.md (rebase only).

## Done command and tests (Claude; vite-node is Claude's)
1. **Before any edit, on master:** with `checks/play.mjs` on `artifacts/trainworld/tallinn-repro-day77.save` (maps
   root), read lines 1, 7 and 22's rows (as `artifacts/trainworld/scratch/t5854/rows.js` does) on the pieces east of
   the Madara stop and Bastioni's 106-408, 505. Record in notes/T-6004.md each piece where a line has rows on two
   tracks over one window with no pair bit, and which E19 test fails.
   - **Stop rule:** if purple's rows east of Madara are paired on master, the doubling has another cause: stop and
     report what the rows show. If this save has no doubling there in Traffic view, ask for her save.
2. **Before shots, master, same run:** `node trainworld/checks/look.mjs --url http://localhost:<port>/ --fixture
   artifacts/trainworld/tallinn-repro-day77.save --steps artifacts/trainworld/scratch/t5854/tallinn.json --shots
   <scratch>/before`, plus Madara east at zoom 16 and 17 in Line and Traffic views; the same with `t5854/nyc.json` on
   the real NYC save. Traffic widths need trips: if look.mjs's no-demand start leaves them flat, take the Traffic shots
   with play.mjs after `wait.final()`.
3. **After:**
   - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, then
     `... agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture` (0 breaks, stroke counts).
   - `agent_cargo.py wasm`; `npm run check --prefix trainworld/app`; from trainworld/app `npx vite-node
     src/map/strokeWidth.test.ts`; `node trainworld/checks/boot-smoke.mjs --city nyc`.
   - The same shots into `<scratch>/after`, compared with `t5854/diff.py`.
   - **Stop rule:** Madara east is one stroke per line in Traffic view, Line view unchanged; Bastioni z17 shows three
     colours side by side over 106-408, and 505 is as master. Any other changed pixels lie on a line using both tracks
     of an own-ways double or going out and back; name each. Anything else: stop and report.
   - If step 1 finds Madara's stretch is pushed apart by a station (so this plan leaves it two strokes), stop before
     coding and report: the fix there is a stroke that follows the spread rails (a lane per point past the pitch in
     the stroke shader), a separate renderer task.
   - I5 with `?invariants=1` on NYC and Tallinn: 0 breaks. `node trainworld/checks/gates.mjs --change fix`.
- **Budget:** Trip figures, sim row, without `--full` (routes and capacity untouched; skip the NYC figure diff), plus
  the look sheets as the game run; one `perf_bench` NYC run for bytes, the orchestrator's call.
- **Fixtures:** `double_line()` (wasm/tests/scenes.rs, via `test_util::scenes`), `drawn_crossover()` and `run(...)`
  (polylines_tests.rs:59, :75), the island scene (:264). Out and back: built from step 1's rows if no scene has a run
  over both tracks of one piece; stop after 2 tries and report the shape needed.

## Estimate and builder
- **Similar:** T-5852 about 67 min (Neon, +292/-50), T-5858 about 64 min, T-5854 54 min over two Opus runs
  (+347/-764), T-5878 +123/-21.
- **This:** about +300/-250 over sim, app and tests, a reading and two look sheets: **110-140 min, one landing.** The
  row format and its readers must land together, so no clean split; if it outgrows one context, stop after the sim and
  its tests and hand back with the app reader filed.
- **Builder: Claude Opus.** Half of it is app map drawing (`rowStrokes`), and the width proof runs under vite-node.

Neon check (notes/T-6004-check.md) folded: spread and planned doubles keep a stroke per track, window match by scan, 1:1
rail mean, stroke rows carry the lead's branch (spine lead preferred), one `routed` test filter. Rejected: accepting the
middle stroke through a pushed-apart station (zoom 17 splits it 4 m across the platform, off both rails) and the
all-members blueprint rule (a built-plus-blueprint double must keep showing which track is planned); the old "as before
12-09" claim was wrong and is gone.

VERDICT: simplest
edit time ok
derived state: none
