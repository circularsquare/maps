History, 2026-12-03 audit. Current rules: docs/track-rules.md.

**Rule precedence hierarchy for v0.5 (track, turnbacks, exact stops, line drawing)**

Read-only consult on master. I had no write tool in this session, so there is no plan file: this message is the deliverable. Paths are under `trainworld/`. The four area verdicts are on the current code, read but not run.

## Across all four areas

1. An explicit player act (clicked anchor, picked platform, bought Terminal, a removal) wins over
2. existing things staying put (rails, crossovers, other lines' routes), which wins over
3. the cheapest automatic choice (shortest turn, fewest new crossovers), which wins over
4. looks (uniform width, tight packing).

Three habits cause most of the collisions:
- **Ordered yes/no checks where a cost comparison is needed.** "Is there a tail? then stop looking" can never pick the shorter option.
- **A preview or a can-I check written as a second copy of the edit.** It should be a dry run of the edit itself.
- **Geometry recomputed from neighbours on every edit.** It should be stored once when the track is placed.

## 1. Track geometry (T-5401, T-5400, T-5399, T-5343)

**(a) Precedence**
1. Existing rails never move, in sim or on the map. The only exceptions are edits that target that rail: station spread on its own tracks, the move tool, delete.
2. The clicked loose end or track is the exact start of the new track.
3. The far end meets the exact rail it joins.
4. Everything between is the new piece's problem: per-track taper, then shift, then refuse. It never falls back to moving 1-3.

**(b) Invariant**
A rail's world path depends only on data stored on its own track record, never on its neighbours, its piece's length or its piece id.
- Store each track's offset profile (end offsets plus taper spans in absolute chainage) when the piece is created.
- A split cuts the profile at the cut point. A join concatenates.
- `drawn_at` computes ends only for pieces created by the current op.

Test, in `edit_fuzz` and one cargo test per edit path (track, extend, branch, crossover manual and auto, split, station on a neighbour, preview sketch and unsketch): sample `track_pos_at` every 5 m on all rails before the op. After it, every sample must lie within 1 cm of some rail. Match by position, since ids change on a split.

**(c) What violates the order now**
- `sim/src/track/drawn.rs:44-61` `eased_off_at`: taper length is `TAPER_M.min(len/2)`, ease is `EASE_M.min(len)`, and a full S runs over `len`. A split changes `len`, so both halves re-taper from the new nodes. This is the structural cause of T-5401: the crossover splits the tapered 4-track host.
- `drawn.rs:366-416`, the same-count spacing rule: it picks who tapers by spread, then built, then port order. The comment says "earlier piece", but ports and recycled or split ids do not record age. When both pieces carry a push it falls to port order.
- `drawn.rs:593-614`, the old merge: all of a double's tracks move onto a newly attached single's line.
- `drawn.rs:500-506`: a single with a base offset is pulled to the node point when another single arrives.
- `drawn.rs:89-112, 129-199` `hold_off` / `held_for`: an existing single's ease depends on which neighbours leave the node, so adding a branch moves it.
- `net/spread.rs:52-64` `Push`: the span is in piece chainage and is "carried along" on splits (`spread.rs:7`). That is a second carry that can drift.
- `wasm/route.rs:1873-1886` `route_shift_of`: one number for both ends. Line 1882 returns 0.0 when the ends disagree, which drops both anchors onto the bundle centre.
  - That is T-5400: "ends agree" outranks "clicked end exact".
  - It is likely T-5399 too: a midpoint cannot carry width, and after T-5343 removed per-slot matching, a spread-to-spread join rests on the `drawn.rs` tie-break.
- `route.rs:1401-1402, 1441-1494`: the `on_track(±shift)` plus `moved_left` path either moves an open-ground node or forces the pinned end back. When that fails it re-lays or returns `Reversal`.

Replace the last two with per-end, per-track offsets: the start is fixed from the click, the end is fixed from the target rail, and the taper sits between. Delete the "agree or 0" rule.

VERDICT area 1: FAIL — rail positions are derived from neighbours and piece length, so no tie-break can make them stay put.

## 2. Turnbacks and auto-crossovers (T-5348, T-5357, T-5350, T-5294)

**(a) Precedence**
1. Terminal is a Rule 1 obligation, not a rung: a Terminal station always builds arrival-side scissors whatever else exists. Reversals at any line stop (terminus or mid-run) or bare/tail end use physical stub-and-adjacent-crossover moves (Option B) without flipping pieces two-way.
2. Otherwise take the cheapest valid full cycle (`Run 0 -> turn -> Run 1 -> turn`) in effective seconds (traversal + real turnaround/dwell time, no fixed 600 s penalties), treating continuous track identically across inline split nodes and dropping lengthwise 200 m / 600 m caps (lateral corridor spacing derived from `TRACK_PITCH_MAX_M`).
3. Candidate unbuilt crossovers carry a +20 s tie-break surcharge so existing crossovers/turns win ties and near-ties.
4. A distant turnback is just a higher-cost candidate, not a separate fallback.
5. Refuse only when no valid cycle exists.

**(b) Invariant**
- `chosen.cost <= cost(c)` for every candidate `c`.
- A new crossover is laid only when its cycle effective time beats every existing candidate by >20 s.
- The same `TurnNeed` gives the same choice from every entry point.
- Test: Kadaka tee and Bastioni kaigud fixtures, plus one property test over the candidate list.

**(c) What fights now** (`sim/src/track/wasm/crossovers.rs`)
- The same ladder is written four times, each slightly different:
  - the pre-check at 3097-3137
  - the lay loop at 3204-3230
  - the guards in `plan_turnback_ops` at 2495-2524
  - the placer at 4488-4513, which never plans the facing crossover and passes no scissors cap
- No rung compares length:
  - `has_physical_tail_turn` (1677-1718) wins over a nearby crossover. Its 600 m cap is skipped when a bare end is used (1694).
  - An existing far-side crossover is considered only when a new arrival-side one cannot fit (2515-2523, 3120-3131). That is "new beats existing", the reverse of T-5357.
  - `crossover_on_side_info_net` (603-645) gives up at the first junction or at `TURNBACK_REACH_M`. So a usable crossover just past a junction is invisible (T-5348).
- Terminal's second crossover is blocked by the tail check (2500-2504), so a Terminal with a tail never gets scissors (T-5350).
- `prefer_adjacent_turnback_pair` (2942-3029) re-routes before and `reroute_share_real_loop` (2752) after. Both become unnecessary if the candidate list is built per track pair and the route is taken from the chosen candidate.

Collapse to one full-cycle search with costed candidate crossovers and Option B stub reversals; delete the four ladders, `has_distant_turnback`, `existing_far_tail_crossover`, and `TURNBACK_REACH_M` / 600 m caps.

VERDICT area 2: FAIL — four copies of an ordered ladder with no cost comparison.

## 3. Exact stops and line editing (T-5393, T-5394, T-5342, T-5348, T-5416, T-5417)

**(a) Precedence**
1. A `Pinned` stop (explicit Exact or Pick-platform click) keeps its clicked `(station, single-track unit, side)` and is never redirected (supersedes T-4749); Simple-mode stops default to `Auto` (re-pickable on track/station edits, never wiped on unrelated clicks).
2. Manual stop, platform, and station removals always succeed (supersedes T-4374); if the remaining cycle cannot route, the line becomes not-running and stays so.
3. One end-side convention, loop/stop identity keyed by `(station, single-track unit)` (never piece/node id), and split-node continuity across inline splits.
4. One full-cycle router and validator (`check_line`) evaluate the same `Run 0 -> turn -> Run 1 -> turn` cycle. Track edits freeze valid unrelated lines, re-deriving only edited, broken, or newly bridged lines with a confirm/undo report.
5. `can_platform_stop` is a dry run of the real edit.

**(b) Invariant**
- For every platform row and every line state, `can_platform_stop(x) == (the real edit sketched) succeeds`.
- After a successful add, `stops_at_pick` is true for the clicked `(station, side, place)`.
- No stop, platform, or station removal ever refuses.
- For every line, `stops` and cycle `path` derive from the single per-run stop list (`Pinned`/`Auto`), never the reverse.

**(c) What to unify**
- `wasm/platforms.rs:213-223` `exact_end_side` (first stop is `1 - leave_side`, last is `arrive_side`) is read under three different guards:
  - `platform_on` 256-262: exact, non-Terminal, one place
  - `stops_at_side` 1397: any open line
  - `preserve_exact_ends` 227-244
  
  Make one helper with one guard. The inversion itself is Audit A's claim; I did not re-derive it.
- `crossovers.rs:3040-3046`: a three-way guess at whether `stops` or `exact_stops` is the truth. Delete it. Exact mode means `exact_stops` is the source.
- `crossovers.rs:4383, 4442`: the planner routes `d.stops` and its reverse. `build_pending_line` (4005-4028) verifies `exact_stops[0]` and `[1]`. That is T-5394. Give both one shared `runs_of(d)`.
- `guard_exact` (3161-3168, 3330-3335) and the `no_room_station` refusal (3313-3315) also fire on removals. Removals should skip both and set not-running.
- `can_platform_stop` (`platforms.rs:650`) is a parallel predicate. Replace its body with sketch, run the edit function, unsketch.

VERDICT area 3: FAIL — two sources of truth for an exact line, and the planner and verifier route different runs.

## 4. Drawn line continuity, width, ribbons (T-5349, T-5265, T-5398)

**(a) Precedence**
1. The drawn path is continuous along the sim's run.
2. One track is one width, and one line on one track is one width, whatever the piece's track count or the colouring mode.
3. Ribbon packing: slot pitch equals stroke width, and base track never shows inside a ribbon.

Where 3 would break 1 (band order changes at a junction), the bands ease over a fixed length.

**(b) Invariants**
- **Continuity:** for each line and run, walking `runRows` in order, the end point of each emitted polyline equals the start of the next within 0.5 m of world distance, crossover singles and station spans included. Chainage coverage is not enough.
- **Width:** for each of Line, Traffic, Level, Speed, Profit, at zooms 10-16, the per-track stroke width on a 1-track piece equals that on 2- and 4-track pieces within 0.5 px. Put the width in one TS function that the shader mirrors, and test the function.
- **Packing:** for N lines on one track, the centre pitch equals stroke width plus the fixed band gap, and base track width is no more than the ribbon width.

**(c) What conflicts**
- `app/src/map/networkLines.ts:1384-1389, 1603`: four geometry sources for one span (`sideLane`, `trackLane`, `leadLane`, the piece centre line). The guarantee pass at 1593-1614 checks chainage windows per `(piece, track)`, so a span drawn on the wrong lane counts as covered.
  - 1377-1380 marks both tracks of a double as covered when the centre line was drawn.
  - 1602 and 1604 skip silently.
  - Fix: line strokes take geometry only from the per-track path, the same function as `drawn.rs` `track_pos_at`. Delete the centre-line fallback for lines.
- `app/src/map/rendererShaders.ts:247-254`: bare track forces `lfd = 0`, the single scale (T-5265). Line strokes take `lfd = member ? 1 : lfw`, the double scale on bundles (T-5235), plus `grow` at 269. Traffic escapes through `tk = 1` at 253-254. Overlays escape because lines are not drawn (`rendererDraw.ts:307`). So Line is the only mode where the two rules meet, which matches her 12-03 report. T-5235 and T-5265 are opposite rules: keep T-5265 and delete the `mix(SINGLE, DOUBLE, lfd)` for lines.
- `rendererDraw.ts:250-251, 274` and `rendererShaders.ts:290`: the overlay width is patched in three places (`trackW = wLine`, the 0.5 in `barePartPx`, `eachCore`). One `trackPx(zoom)` should replace them.
- T-5398, likely cause, not traced to the pixel: the slot pitch is a full line width (`rendererDraw.ts:155` `slotPx = wLine`), while the stroke on single track is scaled by `SINGLE_WIDTH`. The gap per line is then the difference, and bare track's `G + lt` floor (`rendererShaders.ts:267-269`) shows through it.

VERDICT area 4: FAIL — continuity is checked by coverage, not by position, and line width still depends on track count in Line mode.

## Locked (2026-12-03, Anita)

- Area 1: Per-end stored offsets and S-bend tapers sliced cleanly on track splits (supersedes T-4727) plus station-spread/move/delete exceptions confirmed; everything else stays frozen.
- Area 2: Terminal arrival-side scissors stays a Rule 1 obligation outside cost ranking; effective seconds + 20 s unbuilt-crossover tie-break and Option B physical stub reversal confirmed.
- Area 3: Single per-run stop list (`Pinned` vs `Auto`), always allow removals, and freeze valid unrelated lines on track edits confirmed.

## Not checked

- The in-flight agent trees for T-5401, T-5349, T-5265 and T-5398. I read master only.
- The Audit A claims behind T-5393.
- The T-5398 and T-5399 causes are read from code, not reproduced.

VERDICT: FAIL — all four areas resolve conflicts by ordered special cases where a single stored invariant or cost comparison is needed.
