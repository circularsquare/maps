# T-6024 plan: drag hints and order refusals come from the edit itself

**Calls made mid-build, 12-10 (orchestrator 10), after the close check (artifacts/trainworld/review/close-check-T-6024-2026-12-10.md):**
- `hop_reaches` at a bare end follows the node's stored turns (`nt.turns`), not a plain same-track reversal, so an
  ordinary double track's bare end isn't read as one-way.
- `track_steps` takes its own `rev_one_way` parameter: with ways ignored, a train may turn back on a one-way single-track
  stub at a terminal or bare end (compile.rs strips `nt.turns` there when `way != 3`). A player can build that stub.
- Anchored stations in mid-piece (`net.anchor_of(s)`, neither end of the piece) skip the leaving-direction and arrival
  checks, matching `one_way_station_tracks`.
- The game run was a Providence sandbox drag and drop (artifacts/trainworld/scratch/t6024/drag-hint.png).

Written 12-10 against master after T-5686 (ad25cc6ad). Paths are under `trainworld/sim/src/track/` unless they start
with `app/` or `docs/`. Nothing here was run.

## Simplest model and invariant
- **Invariant:** whether a stop order is accepted, and what it builds, is answered only by `order_stops`: a drag hint
  is its dry run (R36), a drop is its commit. Words for a refusal come after it, from track facts, and never decide.
- **Today two other judges stand in front of it, both on the old router.** `order_gaps` colours every gap at drag start
  with `route_memo` (lines.rs:248). `orderStops` asks `order_fault` (`route_hops`) *before* committing and refuses on
  its say (clockEdits.ts:467). So a drop the commit would build (a reversal past a switch, R27; crossovers the game lays
  or offers) is refused with "turning back at a junction", and a gap shows a drop line the commit then refuses.
- **The model:** `order_gap(line, from, gap)` is `dry(|a| a.order_stops(..))` for the one gap under the pointer.
  The drop commits first; only a refusal whose issue is `LinePath` (no route found) is then worded by `order_fault`.
- **One walk words refusals, for both readers.** The cycle router fails a whole cycle and says nothing about which hop,
  so naming a hop needs one track fact: `hop_reaches(a, b, tram, ways)`, a train getting from station a to station b
  over stored moves (R9), turning back only at a bare track end (`turn_end`), each track only the way it runs (R12)
  when `ways`, either way when not. Failing both ways is literally "can't get from A to B without turning back at a
  junction"; failing only with `ways` is "one-way runs the wrong way". `no_route` uses it in place of `net.route` and
  of `one_way_blocks`. (Ordinary double track runs one way per track, `default_way` in compile.rs, so
  `one_way_component` finds "one-way" on any network with double track: as the classifier it would turn nearly every
  junction refusal into `OneWayReach`, and `order_fault` would never fire. Neon check, item 5.)
- **Why nothing simpler:** dry-running every gap at drag start is up to 50 commits on NYC's 49-stop line before the
  first colour; dropping the walk loses T-3429's "No way back" message and the named pair; putting the pair into a new
  `Issue` so the app needs no second call touches the Issue enum, `issue_kind`, two issue lists (copy.rs:96,
  history.rs:391) and moves the wording into issues.ts, for the same result.
- **The one lie (say so in DECISIONS.md, Lines):** the walk does not model shunts (R27). After a `LinePath` refusal it
  can name an earlier pair a train could shunt through when the real failure is later. Rare; never changes acceptance.

## Changes
- **wasm/lines.rs**
  - `order_gaps` goes. New `pub fn order_gap(&mut self, line, from, gap) -> f64`: the same early zeros as now (bus or
    ferry, `from` out of range, a loop's ends, `gap == from` or `from + 1`, two equal stops side by side), then the
    trial order as `order_gaps` built it, then `self.dry(false, ..)` of `order_stops(line, &trial)`. Refused and no
    offer: 0. Accepted with a path: 2 when `turn_nodes` of the trial gains a turn node the stored line lacks (the
    `order_gaps` rule, moved as is), else 1. Refused with an offer (`out.offer`, as `can_platform_stop`): 1.
  - New `first_blocked(&self, order, tram) -> Option<(usize, bool)>`: the first neighbouring pair k with no
    `hop_reaches(.., ways: true)`, and whether it does reach with `ways: false` (true: the track's way is why). One
    helper, read by `no_route` and `order_fault`, so the classification is written once.
  - `order_fault(&self, stops)`: words the refusal `order_stops` just made. Keeps the early return for a stop that is
    no station (`!node_ok || platform_len == 0`, so `[s0, j]` with junction j stays empty). Empty unless `self.issues`
    is exactly one `Issue::LinePath`; then `first_blocked` giving `(k, false)` returns `[joined ? 1 : 0, a, b]`, else
    empty. Its `route_hops` call and its tram branch go (a train kept off tram track is refused `TramTrack`, never
    `LinePath`). Doc rewritten.
  - `no_route`: TramTrack as now; then `first_blocked(stops)`: `(_, true)` -> `OneWayReach`; `(_, false)` ->
    `LinePath`; none (every hop out reaches) -> `first_blocked` of the stops reversed (the way back): `(_, true)` ->
    `NoWayBack`, else `LinePath`. The `net.route` and `one_way_blocks` calls go, so it no longer runs
    `one_way_component` once per stop (Neon check, item 2). (Change: "No way back" and "One-way track runs the wrong
    way" are said only when a track's way is what blocks a hop.)
  - New `hop_reaches(&self, a, b, tram, ways) -> bool` beside `one_way_component`: search over (track, heading) states
    from `one_way_station_tracks(a, tram)` each way the track runs (both, when `!ways`), to any of
    `one_way_station_tracks(b, tram)`; a step enters the next track away from the node only where its `way` allows
    (always, when `!ways`); reverse on the same track only at a `turn_end` node; tram-barred pieces skipped as
    `one_way_component` does.
  - `one_way_component`'s per-node step (moves, and its unusable-node one-way-single side links) moves into one helper,
    `track_steps(t, u, tram, ..)`, read by both walks, so the move rule is written once. Its result is unchanged.
- **app/src/workers/clockEdits.ts** `orderStops`: commit first; on `r !== 0` ask `order_fault`; three numbers give
  `{ r: ORDER_REFUSED, fault }`, else `{ r }` (the commit's own issues stand: one-way, tram, crossover offer, no room).
- **app/src/ui/inspector/LineInspector.tsx** `rowDown`: `start()` no longer asks for every gap. At most one
  `{ what: "orderGap", line, from, gap }` is in flight per drag: `move` asks for the current gap when none is out, and
  each answer, unless the drag is `done`, asks for the gap now under the pointer if it is unasked. No-op gaps
  (`from`, `from + 1`) are never asked. Answers go in the drag's `gaps` array by index; an unasked or unanswered gap
  reads 1, as today's loading state does. (Non-poll reads go straight onto the worker's queue, clockClient.ts:1429,
  so a fast drag over NYC line 1 would queue about 40 dry runs, some 4 s, in front of the drop: Neon check, item 2.) `gapState` reads
  `gaps[gap] ?? 1`. The state comment at :583 says `order_gap`. `orderWhy` is unchanged.
- **app/src/workers/clockQueries.ts, protocolEdits.ts, clockClient.ts:** `orderGaps` -> `orderGap` (with `gap`),
  answered `new Float64Array([a.order_gap(..)])`; the STOP_READS entry renamed. protocolEdits.ts:246's doc: kind 1 only
  after a no-route refusal.
- **Docs:** ui-building.md "Stop order by hand" (:1219-1228): each gap the pointer reaches is a dry run of the drop
  (`order_gap`); the drop is tried first, and only a no-route refusal names the two stops. track-rules.md R36: Code adds
  `wasm/lines.rs` `order_gap`, Check adds the new test. code-map.md: nothing names these.
- **Player text:** none added or changed (`orderNoTrack`, `orderJunction`, `issues.*` reused as they are).

## Readers, from a search
| Thing | Owner | Readers |
|---|---|---|
| `order_gaps` (deleted) | wasm/lines.rs:248 | app clockQueries.ts:28 <- LineInspector.tsx:744; protocolEdits.ts:582; clockClient.ts:90; stop_order_tests.rs:108, :120, :166, :167 |
| drag state `gaps`, `gapState` | LineInspector.tsx:584 | LineInspector.tsx:739, :743, :746-747, :772, :802-803, :807, :893 |
| `order_fault` (rewritten) | wasm/lines.rs:232 | app clockEdits.ts:467; scan_tests.rs:55; stop_order_tests.rs:100, :101, :104, :105 |
| `ORDER_REFUSED`, `fault` (kept) | clockEdits.ts:740, :59 | clockEdits.ts:468; clock.worker.ts:35, :674, :699; LineInspector.tsx:719 (`StopOrder:` parse) |
| `no_route` (rewritten) | wasm/lines.rs:1169 | lines.rs:1162 `commit_stop_edit` <- `set_line_with_trains` :64, `set_stops` :72, `order_stops` :85 (`sort_stops` :155 passes None) |
| `one_way_component` (step shared) | wasm/lines.rs:1233 | lines.rs:1193 `one_way_blocks` (<- :1135 `refuse_no_insert`; loses :1178 `no_route`), :1206 `one_way_blocks_cached` (<- :926 `tiers_in`, T-5683's) |
| `turn_end` (read by the walk) | net/validate.rs:519 | many; read only |
| `dry` (new reader) | wasm/edits.rs:1200 | lines.rs:420 `click_path`; platforms.rs:731 `can_platform_stop` |
| `turn_nodes` (read only) | wasm/route_search.rs:856 | lines.rs:261 (moves into `order_gap`), :419, :905, :1382 |
| `net.route`, `route_hops` (lose wasm/lines.rs) | net/paths.rs:1022, :1030 | lose lines.rs:238, :1175; keep bench.rs:199, bin/lanes_parity.rs:213, saves.rs:83, world/load.rs:713 and tests (T-5687's) |
| `route_memo`, `HopMemo::of` (lose `order_gaps`) | route_search.rs:155, :82 | lose lines.rs:263, :275; keep route_search.rs:660-757, standin.rs:52, `tiers_in` (T-5683, T-5687) |

## Deletes
symbols: order_gaps
net lines: about +40 (the walk is new; `order_gaps` and the pre-commit check go)
- `order_gaps` and the `orderGaps` query; `start()`'s whole-list query in LineInspector.
- `order_fault`'s `route_hops` call and tram branch; `no_route`'s `net.route` call; the pre-commit `order_fault` in
  clockEdits.ts. What held each up: the old router's hop search; now the dry run, the commit, and `hop_reaches`.

## What the player will see
While dragging a stop in the line panel, the drop line and the small reversal icon now say exactly what dropping there
does, because each gap is the drop tried first. A drop the game can build is no longer turned down before it is tried:
orders the old check refused, such as ones needing a reversal just past a switch or crossovers the game lays, now go
through, or bring up the crossover offer when Auto crossovers is off. When a drop is refused, "No track joins A and B."
or "Trains can't get from A to B without turning back at a junction." shows only when no route was found at all; a
refusal because of one-way track, tram track or crossover room says that instead. The colours appear gap by gap as the
pointer reaches each (one edit's routing, about 0.1 s on NYC's longest line) rather than all at drag start; on a fast
drag a gap the pointer only passed over may stay uncoloured. A stop edit (drag, panel or new line) says "No way back
from this station on one-way track." or "One-way track runs the wrong way between these stations." only when a
track's way really blocks it; a junction it can't turn at gets "No track joins these stations in this order.", or in
a drag the named-pair message.
Changelog (area lines, `--fix`): "Dragging a stop shows exactly where it can go, and a drop the game can build is no
longer refused."

## Edit time
- `order_gap`: one dry `order_stops` per gap the pointer reaches, asked once per drag and one at a time; before, up to
  n + 1 old-router routes at drag start. A hover-rate read like `click_path`, never per frame, never queued deep.
- `hop_reaches` runs per neighbouring pair (out, then back; the failing pair twice), but only on a refused stop-list
  commit (`no_route`) and in `order_fault` after one: each search stops at its target, and the old `net.route` ran a
  hop search per pair there too, plus `one_way_component` per stop, which goes. A refused gap's dry run pays it once;
  accepted edits never do. No cache skipped; no whole-save work added per edit.

## Derived state
None stored. The per-gap answers live in the page for one drag only, as `gaps` does now.

## Production files
sim: wasm/lines.rs, wasm/stop_order_tests.rs, wasm/scan_tests.rs. app: src/ui/inspector/LineInspector.tsx,
src/workers/clockEdits.ts, src/workers/clockQueries.ts, src/workers/protocolEdits.ts, src/workers/clockClient.ts.
docs: ui-building.md, track-rules.md, DECISIONS.md (the shunt lie). Read only: wasm/edits.rs, wasm/route_search.rs,
wasm/platforms.rs, net/validate.rs.
**Shared with T-5683 (planned alongside):** wasm/lines.rs (`one_way_component` feeds its `tiers_in`; different
functions, adjacent at most), wasm/scan_tests.rs (both may add a BUDGET row: the second to land rebases the array
length), clockClient.ts:90 (the same STOP_READS line), clockQueries.ts and protocolEdits.ts (adjacent query lines),
track-rules.md R36 row. Launches first; T-5683 now runs after it (it reads `first_blocked` and deletes the hop memos once `order_gaps` is gone); T-6040 and T-6030 touch other lines.rs functions.

## Done command, tests, fixtures, stop rules
- **First, before any production edit:** add a "drag" phase to `edit_scans_real_nyc` (scan_tests.rs), before "order":
  `order_gap(l, i, i + 2)` (the same swap) is 1 or 2, and `line_stops(l)` is unchanged after it. Its BUDGET row (array
  length 8) is set by the file's rule from the first passing run. Drop :55's `order_fault` assert ("order"'s RouteHops
  then falls; a drop needs no change).
  - **Stop:** any "drag" figure above the "order" row's (it is that commit, dry), or over `MOST_SECS`: report the scan
    and count.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (no `--full`: the commit is unchanged, no route
  moves); `npm run check --prefix trainworld/app`; `agent_cargo.py wasm`, then one game run (`checks/play.mjs`, a new
  game in a small city, a 4-stop line, edit stops, drag a row: drop line on an accepted gap, none on a refused one);
  `node trainworld/checks/track-rules.mjs --enforce`;
  `node trainworld/checks/gates.mjs --change fix --deletes trainworld/notes/T-6024-plan.md`; `tools/changelog.py add`.
- **Tests:**
  - New, stop_order_tests.rs, `t6024_drag_hint_is_the_drop`, on `detour_fixture` (stop_edit_tests.rs:93) as
    `order_gaps_marks_reversing_gaps` sets it up: for every `from` and gap, `order_gap` is nonzero exactly when
    `order_stops` with that order returns 0 (then `undo`) or leaves a crossover offer (`crossover_offer_info` not
    empty); after all the `order_gap` calls, stops, path and `hand` are as before (dry is clean).
  - `an_order_with_no_route_names_its_hop` (:72): each `order_fault` assert follows a refused `order_stops` on that
    order; [t, b, m] still gives `[1, b, m]` after `issue_kinds()` == "LinePath"; [s0, t, z1] gives `[0, t, z1]`;
    :108 becomes `order_gap(id, 1, g) == 0` for g in 0..=3.
  - `order_gaps_marks_reversing_gaps` (:113) and :166-168: the same values through `order_gap` per gap.
  - [t, b, m] in `an_order_with_no_route_names_its_hop` is the classifier's own check: its network has double track
    and a one-way piece, so `no_route` built on `one_way_blocks` would say `OneWayReach` there; it must be `LinePath`.
  - Must hold as they are: oneway_tests.rs `a_stop_with_no_way_back_says_so` (NoWayBack: out reaches, the way back
    only ignoring ways),
    `t5193_one_way_branch_tier_and_refusal`, slot_parity_tests.rs:85's test, `a_hand_order_is_kept_until_sorted`,
    `t5685_click_path_is_the_commit`, `t5416_can_equals_click_and_dry_is_clean`, tram_tests.rs.
- **Stop rules:** [t, b, m]'s refusal is not `LinePath` on master's commit: report its issue, restate that assert to
  it, and say whether the junction wording ever fires on that fixture. A shape that doesn't reproduce in 2 runs: stop
  and report the shape needed. Don't bring back a pre-commit check or a whole-list query.
- **Budget:** "App logic" plus the Rust suite; no benchmarks. NYC figure diff at landing: none expected (no edit runs
  at load, `order_stops` unchanged).

## Estimate and builder
- Similar: T-5875 80 min (a hover made a dry run of its edit, sim and app, +112/-122; launches.jsonl:589,
  landings.jsonl:407); T-5686 85 min (+171/-272; launches.jsonl:639, landings.jsonl:450). This: about +130/-90, one
  new walk with its classifier, three tests restated, one new, one scan phase, the one-in-flight drag read. **About 85
  minutes**, one landing, Gemini Neon, the usual Opus review.
- **For T-5683, not folded here:** `refuse_no_insert` (lines.rs:1135) and marker tier 11 (`one_way_blocks_cached`,
  :926) read the same `one_way_component`, which counts ordinary double track as one-way; so on most networks an
  unreachable station is refused and marked "One-way track runs the wrong way". `first_blocked` is the fix there too.
- **Follow-up considered, not proposed:** naming the pair in one-way refusals too. The player would read "from A to B"
  instead of "between these stations"; I'm not sure that is worth a new string.

Neon check (notes/T-6024-check.md), all four taken after checking the code: the orderGap flood (one in flight),
`one_way_blocks` per stop in `no_route` (gone, with the classifier), `no_route` silencing the junction message
(confirmed: `default_way` makes every double track one-way per track; now `first_blocked` with and without ways), and
the non-station guard in `order_fault` (kept). None rejected.

VERDICT: simplest
