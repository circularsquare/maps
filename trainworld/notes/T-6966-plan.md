# T-6966 plan: the hover ghost is the click's own rows, track by track, in every stop mode

**Call made mid-build, 12-18 13:24 (orchestrator, to t6966):** review findings: artifacts/trainworld/claude-reviews/t6966-review.md (FIX - 2, no plan change). Fix them, then run the full suite (agent_cargo.py test --full), typecheck, changelog if a player would notice (the hover ghost shows exactly the tracks the click will use), gates --change fix, and report. A failing test: fix your own code; ask before changing an expected result, loosening a check or changing a rule.

Written 12-18 against master 24bb253f9 (T-6910 landed as e783a3906). Paths are under `trainworld/` unless they start
with `app/`, which means `trainworld/app/src/`. Nothing here was run. Builder: Astra (sim reads plus app).

## What is there today
- **The ghost is whole pieces.** `hoverPath` (map/lineToolAhead.ts) draws `pieceStrokes(net, edges)` (map/trackStrokes.ts):
  every rail of every piece in `drawn_edges`. On a four-track approach that is all four tracks, while the click puts
  the line on two. The track choice is in the dry run (each path entry has its track key) but `drawn_edges` drops it.
- **The real line is drawn from `line_polylines` rows** (wasm/polylines.rs `line_polylines_in`): both spines on their own
  rails, plus turn legs, terminal platforms and alt platforms (from the line's service), plus E19 stroke rows. The map
  draws a line's rows with `drawnBy < 0` and its stroke rows (networkLines.ts `planOf`, `rowStrokes`).
- **Exact mode has no ghost.** Over a platform circle `StopMarkers.hover` asks only `platformReach`
  (`platform_reach_at`, one dry `platform_stop` per off button, none for an on button); Shift over a circle shows
  "Add waypoint" with no read, though the click is `addVia` at `viaTrack`, the same edit as `via_path`.
- A line's service is `service::build_line(net, l)`, a pure function of the network (settle stores exactly it,
  service/build.rs `update_from`). A dry run doesn't rebuild services, so `svc_geom` inside one still holds the old service.

## Simplest model and invariant
- **Invariant: the ghost is `line_polylines` of the line in the click's own dry run, with the service `build_line` gives
  there, drawn row by row from the rows the map draws the line with; no other code decides what the ghost covers.**
- One Rust owner, `dry_click`, runs the click's edit dry and, on success, takes the line's rows inside the dry state.
  Every hover read packs its answer from it: stations (`click_path`), track spots (`via_path`), platform circles
  (`platform_reach_at` with `path`). One TS owner decodes the answer and one painter draws it.
- Why the fresh service: the spines alone fix the four tracks but would miss turn legs and the second terminal
  platform (T-6965's case), which come from the service; the old service would draw the old path's legs as turn rows.
  `build_line` is what settle will store, so after the click (and its settle) the line's rows equal the ghost's.
- Why nothing simpler: the plan's track keys alone are a second derivation of the drawn rows (what she forbids);
  running the map's `rowStrokes` on dry rows needs the whole page network and every line's ribbon slots, which shift a
  line sideways within its track (looks) and never change which track. Rows are where the track choice lives.
- **Track rules: 0 rows added, 0 removed.** This is R36 ("A preview is a dry run of the real edit, so the preview and
  the edit always agree") applied to the drawn rows; R36's Where cell gains `platform_reach_at`, its test cell the new
  test. E25 (no R77 reorder on hover) is unchanged and stays the one known gap.
- **Goals: none made less true.** No refusal or rollback; hovering isn't an edit.

## Changes
- **wasm/polylines.rs**
  - `line_polylines_in(api, ids)` becomes a wrapper over new `line_polylines_by(net, ids, svc)`, where `svc` gives a
    line's service (the wrapper passes `svc_geom`). Its two `svc_geom` reads and its `terminal_alt_ends` call use `svc`.
  - New `rows_after(api, line)`: `build_line` on the current network, then `line_polylines_by` for that one line with
    that service (kept only when `ok`, as `svc_geom` does).
- **wasm/crossovers.rs:** `terminal_alt_ends` becomes a wrapper (`svc_geom`) over new pure `alt_ends_in(net, id, ls)`;
  `drawn_geom`'s two conditions (run below `live_runs`, segs not empty) move into it. Other callers keep the method.
- **wasm/lines.rs**
  - `dry_path` becomes `dry_click(line, edit, taken) -> DryClick`: code, offer, issues, `taken`'s pair, `drawn_edges`
    (still filtered by `edge_ok` after the rollback) and, on success, `rows_after` taken before the rollback.
  - `refusal_tier(issues)`: today's issue-to-tier match (3, 9, 11, 12 with its stations), moved out unchanged.
  - `put_tail(out, click)`: appends `[n, edges(n), rows...]`. One owner of the tail layout.
  - `click_path` returns `[tier, a, b]` on refusal or no line, as now; else `[tier, a, b]` plus the tail.
  - `#[cfg(test)]` `tail_edges(v, prefix)` and `tail_rows(v, prefix)` for the tests.
- **wasm/vias.rs** `via_path`: the same, through `dry_click`.
- **wasm/platforms.rs**
  - `platform_reach_at(line, station, side, place, path)`; `reach_row` takes `path`.
  - `can_platform_stop` is `dry_click` with `platform_stop` (reach from code, offer and first issue, as now).
  - With `path`, `reach_row` runs that one dry click for the button whether it is on or off (an on button's click takes
    the platform off) and appends the tail to its six numbers; reach and `moves` are as now. Without `path`, as today.
    Test-only `platform_reach` passes false.
- **app/src/workers/railPolylines.ts**
  - `pathTail(data, prefix)`: the tail's edges and rows as subarrays, or null when there is none. One TS owner.
  - `drawnRows(lr)`: the rows a line is drawn with (`drawnBy < 0`, then the stroke rows), now inline in `planOf`.
- **app/src/workers/clockState.ts:** `worldXY(x, y)` (sim plane to world units, the body of clockMain's `worldOf`);
  **clockMain.ts** `worldOf` uses it.
- **app/src/workers/clockQueries.ts:** `clickPath`, `viaPath` and `platformReach` (when `path`) turn the tail rows'
  points into world units in place with `worldXY`, through `pathTail`. **protocolEdits.ts:** `platformReach` gains
  `path?: boolean`.
- **app/src/map/networkLines.ts** `planOf`: uses `drawnRows`.
- **app/src/map/lineToolAhead.ts**
  - `PathTarget` adds `platformReach` with `path: true`; `readFor` compares station, side and place for it.
  - `hoverPlatform(line, station, side, place, landed)`, the twin of `hoverStop`; `landed` gets the answer.
  - `hoverPath` draws `lineRailsOf(rows, identity)` through `drawnRows`, each row's points by `worldToLocal` with
    its `lane`, as one `strokesFromDrawn(parts, false, true)`. Same dedup on (answer, network) and same clearing.
  - `stopPath` reads edges through `pathTail`. `pieceStrokes` is no longer imported here (xoDrop keeps it).
- **app/src/map/stopMarkers.ts**
  - `hover`, over a circle with no Shift, not refused there and not just clicked: target = `hoverPlatform`; its
    `landed` stores the six reach numbers in `platReach` and refreshes the tag, the body of `askPlatReach`'s answer
    moved into one private method both use. `askPlatReach(id, skipHovered)` skips the hovered button when the hover asked it.
  - The `shiftVia && this.exact` branch (Shift over a circle or marker) asks `hoverVia(viaTrack(...))`, as the
    track branch does; that is the click `lineClick` makes there.
  - `clickedStation` becomes `clicked`: the marker's id or the circle's `${id}/${side}/${place}`; `activate` sets it
    for circle clicks too, so the read behind a click never paints the next click's ghost.
- **Docs:** docs/ui-building.md, "Making and editing lines" (the ghost follows the tracks the line will use, both ways,
  turn legs and terminal platforms included, and track the click would lay; drawn on the track's middle) and
  "Waypoints" (Shift over a circle in exact mode too), and the exact stops paragraph (hovering a circle shows its
  click's ghost); docs/architecture.md (the `pointerRead` sentence: the answers carry the dry run's rows);
  docs/track-rules.md R36 Where and test cells.

## Readers, from a search
| Thing | Owner | Readers |
|---|---|---|
| `click_path` layout (prefix unchanged, tail added) | wasm/lines.rs | clockQueries.ts:20; tests/route_tests.rs:47, :142, :174, :182; stop_edit_tests.rs:136, :264, :282, :284, :288; tests/reach_tests.rs:487; runs_tests.rs:139; edit_fuzz.rs:372; buildings.rs:243 |
| `via_path` layout | wasm/vias.rs | clockQueries.ts:19; vias_tests.rs:41, :42; runs_tests.rs:146 |
| `dry_path` (becomes `dry_click`) | wasm/lines.rs | lines.rs:377; vias.rs:21; new: platforms.rs `can_platform_stop` |
| `platform_reach_at` / `platformReach` | wasm/platforms.rs | clockQueries.ts:28; stopMarkers.ts:559; protocolEdits.ts:585; oneRead.ts:62 (comment) |
| `can_platform_stop` | wasm/platforms.rs | platforms.rs:946; runs_tests.rs:73 |
| `line_polylines_in` | wasm/polylines.rs | polylines.rs:872, :876 |
| `svc_geom` inside it | wasm/service.rs | polylines.rs:443, :453 |
| `terminal_alt_ends` | wasm/crossovers.rs | polylines.rs:611 (switches to `alt_ends_in`); platforms.rs:311; platpic.rs:538; plats_tests.rs:20; crossover_tests.rs:170, :180, :231, :240, :250 |
| `read`, `readFor`, `hoverPath`, `hoverStop`, `hoverVia`, `hoverTier`, `PathTarget` | map/lineToolAhead.ts | main.ts:445; lineTool.ts:28; tools.ts:206, :324, :333, :334, :537; stopMarkers.ts:41, :1149, :1203, :1209, :1245, :1263, :1293, :1334; lineToolAhead.ts:79 (`stopPath`) |
| `lineRailsOf` | workers/railPolylines.ts | clockMain.ts:475; new: lineToolAhead.ts `hoverPath` |
| drawn-row selection (`drawnRows`) | workers/railPolylines.ts | networkLines.ts:1092 (`planOf`); `rowStrokes` walks the same set with indices (:1148-1157), unchanged |
| `worldOf` | workers/clockMain.ts | clockMain.ts:341, :431, :437, :475 |
| `clickedStation` | map/stopMarkers.ts | stopMarkers.ts:268, :310, :331, :1197, :1208, :1270, :1284 |
| `pieceStrokes` (trackStrokes) | map/trackStrokes.ts | xoDrop.ts:79 stays; lineToolAhead.ts:60 goes |

## Deletes
- `pieceStrokes` as the ghost's painter (lineToolAhead.ts).
- `dry_path`'s inline packing and issue match (into `dry_click`, `refusal_tier`, `put_tail`).
- `can_platform_stop`'s own `dry` closure (now `dry_click`).
- The `drawnBy < 0` plus strokes expression in `planOf` (into `drawnRows`).
- The exact-mode Shift branch's tag-only return in `StopMarkers.hover`.
- docs/ui-building.md's sentences that the band covers whole pieces and leaves out new track.

## What the player will see
In Edit stops, resting on a station lights the tracks the line will actually use after that click, there and back,
and nothing else: on a four-track approach where the line will run on two, two. It includes where trains will turn
back off the line's own track, the second platform at an end where trains alternate, and a crossover the click would
lay. On an exact line, resting on a platform circle shows the ghost for that circle's click (on or off), and Shift over
a circle shows the waypoint ghost, as on plain track. Where several lines share a track the ghost sits on the track's
middle, not where this line's colour is offset to. A refused click still shows no ghost. No new text or control.

## Not asked for
- Should the stop list's armed "Add a stop after" and "Add a waypoint after" show the ghost too? They click other
  edits (`addExactStopAfter`, `addVia` at the row's place), so each needs its own dry read through `dry_click`: a small
  follow-up task.
- Should the ghost show only what changes (pieces the line gains in the ghost, pieces it leaves in red)?

## Edit time
- Per hover answer that succeeds: one `build_line` of the hovered line and its `line_polylines`, both linear in that
  line's length, inside the dry run already being paid for. No scan of the whole world, no loop over lines.
- Platform circles: the hovered one's dry click now also serves its reach, so an off circle costs what it does today;
  an on circle gains one dry removal (a reroute on existing track), the price of hovering a stop in normal mode. The
  station's other buttons are asked as today, without rows. No target is asked twice.
- Stop rule: in the game run, log the hovered station's `clickPath` read time and the click's answer time on the same
  station; if the read takes more than twice the click (the Performance goal's step size), stop and report both.

## Derived state
- None new. The answer is kept in `read`, trusted only for its (game, edits sent, line, target), as now.

## Production files
- trainworld/sim/src/track/wasm/lines.rs#click_path#dry_path#dry_click#refusal_tier#put_tail#tail_edges#tail_rows
- trainworld/sim/src/track/wasm/vias.rs#via_path
- trainworld/sim/src/track/wasm/platforms.rs#platform_reach_at#reach_row#can_platform_stop#platform_reach
- trainworld/sim/src/track/wasm/polylines.rs#line_polylines_in#line_polylines_by#rows_after
- trainworld/sim/src/track/wasm/crossovers.rs#terminal_alt_ends#alt_ends_in
- trainworld/sim/src/track/wasm/stop_edit_tests.rs#t6966_ghost_rows_are_the_clicks_rows (and the `check_click` closure)
- trainworld/sim/src/track/wasm/tests/route_tests.rs#t6283_hover_leaves_out_the_reorder#stop_tiers_follow_the_line_tool
- trainworld/sim/src/track/wasm/vias_tests.rs#t6910_via_path_is_the_click
- trainworld/sim/src/track/runs_tests.rs#t5475_previews_leave_the_game_as_it_was
- trainworld/app/src/workers/railPolylines.ts#pathTail#drawnRows
- trainworld/app/src/workers/clockState.ts#worldXY
- trainworld/app/src/workers/clockMain.ts#worldOf
- trainworld/app/src/workers/clockQueries.ts#QUERY_HANDLERS
- trainworld/app/src/workers/protocolEdits.ts#ToClock
- trainworld/app/src/map/networkLines.ts#planOf
- trainworld/app/src/map/lineToolAhead.ts#PathTarget#readFor#askPath#hoverPlatform#hoverPath#stopPath
- trainworld/app/src/map/stopMarkers.ts#hover#activate#askPlatReach#leaveMap
- trainworld/docs/ui-building.md, trainworld/docs/architecture.md, trainworld/docs/track-rules.md

## Tests, done command, budget
- **`t6966_ghost_rows_are_the_clicks_rows`** (stop_edit_tests.rs, fixture `scenes::four_track()`):
  - Express (A, C) hovered at B: `tail_rows(click_path)` equals `line_polylines_of(&[express])` after the real click
    (`toggle_stop` under `with_order(false)`, as `check_click` does) and `settle_owed`; its rows on `main` name exactly
    the track keys the line's rows there name after the click, and fewer than the piece's four.
  - Local hovered at B (a removal): the same equality.
  - Local made exact: `platform_reach_at(.., path = true)` for one off and one on circle at B: tail rows equal the
    line's rows after that `platform_stop` and `settle_owed`; the six reach numbers equal `path = false`'s.
  - The game is unchanged after each read (t5475's snapshot).
- t6910 (vias_tests.rs) also checks the rows equal the line's after `add_line_via` and `settle_owed`; t5475 also calls
  `platform_reach_at` with `path`. The other existing `click_path` tests pass with only `[3..]` read through `tail_edges`.
- If the equality differs only in flags or only on one row kind, stop and report the differing rows; don't loosen it.
- Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, then `agent_cargo.py wasm`;
  `npm run check --prefix trainworld/app`; one `node trainworld/checks/play.mjs` run on her Leeds save
  (`artifacts/trainworld/scratch/t6904/trainsworld-leeds-day-2.save`): Edit stops on a line at a station whose
  approach has more tracks than the line uses, screenshot the hover and then the line after the click; set the line
  exact, hover a circle, screenshot; the timing log above; `node trainworld/checks/gates.mjs --change fix`.
- Budget row: App logic (typecheck + 1 game run), plus the Rust suite. No benchmarks.
- Changelog: one item, `--fix`, noted `supersedes` T-6910's unreleased item: hovering a stop shows the tracks the line
  will use, and works on platform circles in exact mode. No new or changed strings.
- Overlap: t6955 edits polylines.rs (`stroke_groups`, the `line_polylines` doc) and t6934 one hunk of crossovers.rs;
  rebase only. T-6965 (not launched) will change `terminal_alt_ends`; whichever lands second rebases, and after both
  the ghost shows Regent St's second platform with no extra work.

## Estimate
- About 120 Rust lines plus 70 of tests, about 110 app lines, a WASM build and one game run. T-6910 (Astra, +171/-92)
  ran about 15-25 min; T-6934's landing was +299/-158. **About 55-70 min**, Astra.

VERDICT: simplest
