I couldn't save this to a file because writing files is turned off in this session, so the full plan is below. It replaces `trainworld/notes/T-5833-plan.md`. I only read code; nothing was run.

---

# T-5833 plan, revised after Fable's review (2026-12-08)

This revises the plan after Fable's review (`artifacts/trainworld/review/t5833-fable-review-2026-12-08.md`). Fable's verdict: the model is right, but the plan must state where the running part meets the plan part, state a join rule with no tolerance a visible gap could pass, split L1, measure edit speed in L3, and give the sim one set of changed lines. Timing and memory figures are estimates.

**Cause, confirmed from the code and her screenshot (board pad `20261208-150439-615a.png`):** the map never draws `line_polylines`. It rebuilds each line in TypeScript from `line_run_rows`, matching it against the plan path (`networkLines.ts:1150-1511`, `lineRows.ts`). `line_run_rows` sends faded rows only for the forward direction (`runrows.rs:96-102`). So the return track over a part where trains don't run yet is never drawn. That is the grey arrowed track by both stations in her screenshot. I5 checks `line_polylines`, which nothing draws and which covers only the running part (`polylines.rs:278-286`).

## 1. The model, its two rules, and why storing it once is simpler

**Model:** for every rail line and each direction, the sim sends one list of rows. It works them out on each read from the stored plan and tracks. The map strokes the drawn rows' points as sent, adding only the band shift (R39), the colours and the flags. I5 checks the same buffer the map draws, so a gap on screen is an I5 break.

**Rule A: the spine, and where the running part meets the plan.** Each direction has one spine: its plan path from first stop to last, built or not.
- Forward spine: `line_path`. Return spine: `back_path` where the line has one, otherwise the forward path reversed.
  - Most lines have no stored return (`paths.rs:554`), so the reversed path is the usual case. Her brown line is one of these.
- The reversal already exists in two places: `route_search.rs:242` skips closed loops, `route_search.rs:384` doesn't.
  - L1a merges them into one `Network` helper, and the spine uses it too.
  - A one-way loop has no return spine.
  - L1a also checks whether 384 leaving out the loop check was on purpose.
- The running part is a stretch of the spine, never separate rows. The sim already requires runs to lie on the path or the return path (`invariants.rs:156`).
  - Where trains run, the spine's rows drop the faded flag.
  - So the place where running meets plan is just a flag changing partway along one continuous list. Nothing joins there, so there is nothing to leave a gap.
- Everything trains do off the spine is a branch:
  - turnback legs and stub turns at a temporary end
  - balloons
  - terminal platform rows (T-5770)
  - T-5350 alt ends
- A branch must start and end on a spine node or a track end. I5 checks both ends.
- This covers the stub-turn case Fable raised: the spine carries on, faded, past the temporary end, and the turn leg hangs off it as a branch.

**Rule B: rows join by node, never by distance.** Every row carries the track node it starts at and the one it ends at, and its end points are exactly those nodes' positions.
- Consecutive spine rows join if they share a node. I5 compares node ids, so there is no metre tolerance for a gap to slip through.
- **The one exception: pair rows.** A pair row is a double track drawn as one stroke, sent as the centre of its two rails. Where it meets a single-rail row on one of those rails, the join counts only if the stroke width rule (`rendererShaders.ts:274-296`) covers that rail at every zoom. That means one of two things:
  - the shader splits the pair into its two lanes, sitting on the rails, or
  - the wide stroke's half-width reaches past the rail.
- L1b proves this with a test in `strokeWidth.test.ts`, one zoom level at a time.
- If the test can't pass at some zoom, L1b stops and reports. It does not add a step that bends the pair's end onto the rail: that would fight the shader's own lane split, and it is exactly the kind of after-the-fact repair this plan exists to remove. The way out then is her call on dropping the wide stroke (see open questions).

**Why simpler:** today there are three copies of where a line goes:
- the sim's runs,
- `line_run_rows`,
- the TypeScript rebuild: row matching, `sides`, cover spans, the T-5349 coverage patch, the T-5119 terminal guess by heading, the T-5350 extra strokes.

Every fix so far patched the third copy. After this there is one copy, worked out in Rust from the stored plan and tracks on each read, never repaired. The service only says which stretch is running and supplies the turn legs. The rows' shape never depends on whether service updates are still pending.

**Deleted:**
- `networkLines.ts` stroke loop (about 360 lines, replaced by about 80).
- `networkLines.ts` terminal extension (80) and `rowSides` (16).
- `lineRows.ts` matching and cover code (about 120 of 150; `runWindowsOf` stays).
- `terminalLineStrokes.ts` (64).
- `runRows.ts` `rowsLeft` and `uncoveredSpans` (about 55).
- In Rust: the `faded` and `extra` blocks of `runrows.rs` (about 16), and one of the two reversal copies.

**Added:** about 150 lines of Rust and about 120 of TypeScript. Net about -450 lines.

**On the edge:** pair rows, and hidden rows with `drawn_by`, exist only to keep today's double-track look (R38). Without that look, the model is one rail-exact row per direction and Rule B has no exception. Dropping it changes how every double-track line looks, so that is her call.

## 2. What the player will see

- A line is drawn as one unbroken path while its track is still blueprint, in both directions, faded where trains don't run yet.
- On her brown line, the grey arrowed track by both stations gets the faded brown line.
- Through the blueprint crossover, the line follows the crossover's own curve at the double's width. Today it is a pale band offset from the tracks either side.
- At a terminal, the line covers the whole platform on the track trains stand on, including where the platform carries on past the station node.
- A line that doesn't run at all yet (fewer than two built stations) is drawn on its planned tracks instead of piece centres. On one-way double track that means two faded strokes where today there is one centre stroke.
- Right after an edit, a line no longer drops to piece centres for a moment.
- Unchanged: band offsets, colours, the fade, the blueprint look, stroke widths, buses and ferries.

**Trains and the drawn line.** Trains keep sampling `run_polyline`, through the worker's `lineMerc`, `lineDrawn` and `backDrawn`. Runs lie on the spine, so:
- on a single-rail row, trains sit on the drawn line;
- on a pair row, they sit on one rail inside the wide stroke, as today.

Merging the trains' caches into `lineRails` is a follow-up task, not part of this one.

## 3. Landings, in order

Estimates come from `agent_tokens.py stats` medians: sim 45 min, app logic 18, edit speed 41. The T-4812 stroke rework took 44 + 38 min. Every landing keeps master working.

**L1a (T-5833a): the spines. Rust plus the stride reader, about 70-90 min, Opus.**
- `line_polylines` sends both spines in full. Each row gets:
  - `app_entry`: index into the spine
  - `stretch`: rows split at stops, replacing `cuts`
  - its start and end node
  - flags: moved a/b (as today), faded, blueprint
- The one reversal helper from Rule A, used by both `route_search.rs` sites and by the spines.
- I5 (`railPolylines.ts` `i5Breaks`) joins spine rows by node (Rule B).
- Must ship in the same landing or the game won't load: `LINE_STRIDE` and `lineEntryRows`.
- Test, in `polylines_tests.rs`:
  - Her layout: the `crossover_tests` one-way double, with an auto blueprint crossover and built stations. Both spines join end to end, before and after `construct_all`.
  - Also a line that never runs, and a one-way loop.
  - If her layout doesn't reproduce in 2 runs, stop and report the shape needed.
- Done command: `agent_cargo.py test`, `npm run check`, boot-smoke. The map is unchanged.

**L1b (T-5833b): branches and the double-track look. Rust plus I5, about 70-90 min, Opus.**
- Branch rows:
  - turnback legs, stub turns and balloons
  - terminal platform rows from `platform_way_in` (T-5770)
  - alt ends from `terminal_alt_ends`
  - I5 checks that both ends of each branch sit on a spine node or a track end.
- Pair rows.
- Hidden rows with `drawn_by`: a run-1 row on the same lane as a run-0 row, split at the run-0 row's ends. Hidden rows carry no points.
- New flags: pair, hidden, terminal platform, terminal alt. The stride reaches its final width here, with the reader changed in the same landing.
- The `strokeWidth.test.ts` proof that a pair stroke covers the rail it joins (Rule B). If it can't pass, stop and report.
- Test: a Terminal scissors, and a temporary end with a stub turn, both joining under I5. Done command as in L1a.

**L2 (T-5833c): one changed-lines set, and the worker keeps each line's rows. Sim plus app worker, about 60-75 min, Sonnet.**
- **The one set is the existing `take_changed_lines` (`snapshot.rs:31`).** It replaces a union of `dirty_lines`, `take_moved_lines` and the lines over `railReach`.
- Its per-line stamp (`touched.rs:92-110`) hashes path ids and service, but not the shape of the track under them. A dragged node could move a line's rails without changing the stamp, and the line would be missed.
  - L2 adds to `line_stamp` the vertices (`store.rs:1011`) of every piece on the line's spines and branches.
  - Rust test: moving a node under a line lists that line.
- `clockMain.ts`: a per-line `lineRails` cache, in mercator (like `railMerc`) and in local units (like `railDrawn`).
  - It is refreshed only from that set, which already returns every line after a load or a reprice, and when a line is removed.
- `ClockRender.lineRails` added in `protocolState.ts`. `clockPatchLines.ts` carries a patched line's rows.
- **Dev I5 keeps its fresh full read** of `line_polylines` and compares it with the cache. A stale cache then fails loudly instead of passing against itself. I5 already reads every line today (`clockInvariants.ts:37`), so this costs nothing extra.
- Test: `npm run check`, and one game run with I5 at zero. The board worker runs 1 `edit_bench` on NYC. Nothing new is drawn yet.

**L3 (T-5833d): the stroke switch. About 100-120 min, Opus.** `networkLines.ts` draws from `lineRails`.
- One stroke per drawn row: `linePoints` with band entry = `app_entry`, and flags and stretch from the row.
- `firstStroke`, `cuts` and `backStroke` for `makeSamples` are built from the rows. `rowOffsets` reads key and track from them.
- Deletes the TypeScript list in section 1.
- The per-entry stroke copy (T-4153, `networkLines.ts:1309-1310`) exists for edit speed. L3 replaces it by rebuilding only the lines in the changed set, and keeps a per-line stroke cache if `edit_bench` says it's needed.
- Test: `npm run check`, `strokeWidth.test.ts`, a look.mjs before/after sheet on Tallinn day77 and NYC at zoom 13 and 17, her layout in a new game on the agent's Vite, and I5 at zero on NYC.
- **Benchmarks:** the board worker runs 1 `edit_bench` and 1 `perf_bench` on NYC. Memory is judged here, because the old copies are only freed in this landing.
- **This is the landing that makes the gap in her screenshot go away.**

**L4 (T-5833e): remaining readers and cleanup. About 50-60 min, Sonnet.**
- Moved here from L3: `networkMarks.ts` `pathTrack`/`pathLen` (484-487) and `TrackInspector.tsx` `runsOnTrack` (128) read the rows.
- Drop the `faded` and `extra` blocks from `line_run_rows` (`runrows.rs`, `runRows.ts`, their Rust tests).
- `line_run_rows` stays the owner of which tracks a run takes, for the schematic, the inspector and the back path.
- The R37 row's Code column: drop `railPoints`, add the worker reader.
- Test: `agent_cargo.py test`, `npm run check`.

## 4. Edit time and memory

**Per edit, only changed lines are read:** `line_polylines_of(take_changed_lines())`.
- A full read happens only when the set says every line: on load, on a reprice, and on `forget(all)`.
- `spread_all` is cached (`spread.rs:1583`) and `leads_at` works per piece.
- NYC has 109 lines and a typical edit touches a few, so I'd expect about 1 ms or less, plus hashing the vertices of those lines' pieces for the stamp.
- The `edit_bench` runs in L2 and L3 measure it.

**Memory on NYC (estimate, not measured):**
- About 5,000 run-km at roughly one point per 20 m.
- Hidden rows carry no points, and mirrored doubles may halve the total.
- Fable's count without that halving is about 6 MB in mercator plus 3 MB local. So plan for 3-6 MB plus 1.5-3 MB.
- L3's `perf_bench` decides, after the old copies are freed. If memory is more than 5 MB over the last publish, keep only the local copy and re-read on an anchor move.

## 5. Derived state

- **Sim:** nothing stored. Spines, branches, the run-1 split and pair centres are worked out on each read. The stamp in `take_changed_lines` already exists; L2 widens what it hashes.
- **Worker:** the `lineRails` cache, the same pattern as `railDrawn` and `lineMerc`. It is refreshed from the one set and on line removal, and dev I5 compares it with a fresh read.
- **Map:** the cache keys (`rowsKey`, `termKey`, `sides`, `stubsKept`) collapse to one: "the line's rows or its band changed".

## 6. Readers, from a search, and their one owner after

- **`line_polylines`:**
  - Readers: `clockInvariants.ts:37`, `railPolylines.ts:40-51` and `84-101`, `polylines_tests.rs:135-429`, `invariants_tests.rs:426-522`.
  - After: the worker's `lineRails` is the only app reader for drawing. Dev I5 also reads it fresh, to check the cache.
- **`line_run_rows`:**
  - Direct readers: `stateRowsParts.ts:623` (fills `ClockLine.runRows`), `clockMain.ts:243`, `clockPatchLines.ts:59`, and the Rust tests (`runrows_tests`, `crossover_tests:580-1935`, `vias_tests:732-777`).
  - Readers of `ClockLine.runRows`:
    - `networkLines.ts:1041-1605`: moves to the rows (L3).
    - `lineRows.ts:86-101` and `terminalLineStrokes.ts:27,43`: deleted (L3).
    - `networkMarks.ts:484-487` and `TrackInspector.tsx:128`: read the rows (L4).
    - Unchanged, with `line_run_rows` staying their owner: `cut.ts:105` and `graph.ts:286` (`runWindowsOf`), `repeatTrack.ts:9`, `terminalBays.ts:274`, `network.ts:332`, `clockClient.ts:863`, `clockSnapshot.ts:77,120,547`, `clockWordStations.ts:21`, `stateRows.ts:403,412`.
- **Line strokes from `networkLines.ts`:**
  - Readers: `network.ts:274` and `352-370` (to the renderer), `networkMarks.ts:420-434` (one-way loop chevrons), `lineAhead.ts:253`, `strokeWidth.test.ts:8`, and `makeSamples` (`networkLines.ts:710`, `1543-1607`, the train sample tables).
  - After: the strokes come only from `lineRails`.

## 7. How this relates to T-5836 (branch dot) and T-5827 (station box wobble)

The T-5836 diagnosis (`artifacts/trainworld/review/t5836-track-geometry-diagnosis-2026-12-08.md`) didn't exist yet when I wrote this, so this paragraph is based on the task text only. The three bugs look like one kind of problem: the app works out where track is on its own (piece centres, a double's centre line, a guess by heading) instead of using the rail positions the sim owns. A dot "between the two tracks" is exactly a centre-of-double point. This plan fixes that for line strokes only; it doesn't move the branch dot or the station box. If the diagnosis finds those two use their own geometry, their fix follows the same rule (the sim sends rail-exact points once, and the app draws and snaps to them), but in their own tasks, not folded into T-5833. Nothing should snap to `lineRails` pair rows, because those are deliberately centre points for drawing. The clean shared source for snapping is the per-rail track geometry (`railDrawn`). If she chooses to drop the wide double-track stroke, pair rows disappear and that warning goes with them.

## 8. Risks mid-way

- **Stride change (L1a, L1b):** if the TypeScript stride isn't changed in the same landing, the worker throws at load. Both landings include it, checked with boot-smoke.
- **Dev I5 pills between L1 and L3:** with Rules A and B, a pill means a real break: a branch not ending on the spine or a track end, or spine rows not sharing a node. The map already draws those places badly. Tell her pills may show on 8800 before L3 lands.
- **Pair cover proof (L1b):** it may fail at some zoom. Then the landing stops and the wide-stroke question goes to her.
- **Stale cache (L2 onward):** caught by dev I5's comparison with a fresh read.
- **L3 switch:** every line changes source at once.
  - Guards: the look sheet, I5 at zero on NYC, the band code untouched, `?patch=check` on the trains' sample tables, and L3's own `edit_bench` and `perf_bench`.
  - A wrong `firstStroke` mapping would show as trains with the wrong band offset or stretch colour.
- **Unchanged paths:** ferries, buses, one-way loops, trams and old saves with leads keep their current behaviour.

Model: PASS (on the edge: pair and hidden rows exist only for the double-track look)
Invariant: PASS (Rule A: the running part is a flag on one continuous spine, and branches end on the spine or a track end. Rule B: joins by node; the pair exception must be proven from the stroke width rule, or the landing stops)
Landings: PASS (L1 split into spines and branches; edit and memory benchmarks in L3; marks and inspector readers moved to L4)
Edit time and memory: PASS (one changed-lines set, `take_changed_lines`, with track shape added to its stamp; dev I5 checks the cache; memory judged after L3)
VERDICT: PASS

## Open questions for Anita

- On one-way double track, a line that doesn't run yet would show as two faded lines, one on each track, instead of today's single line down the middle. Is that fine?
- Would you accept each direction of a line always drawn on its own track, with no single wide line over double track? It changes how every double-track line looks. It is the simplest version and leaves nowhere for a gap to hide. I'd keep the wide line unless you like the idea, or unless the width check in the second sim landing (L1b) fails.
