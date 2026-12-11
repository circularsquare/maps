# T-5834 plan: click a proposed auto crossover to remove it, and it stays removed

Written 12-11 against master b20425738 (T-5486 L1 landed: `propose_cycle` in net/propose.rs). Paths are under
`trainworld/sim/src/track/` unless they start with `app/`, `docs/` or `trainworld/`. Nothing here was run. Rows touched:
D1, D2, R33, R35, R36 and the precedence's "an explicit player act" (a removal). Her 12-08 words: notes/T-5834.md.

## Simplest model and invariant
- **What a proposed crossover is today.** In Edit stops every click commits the line edit, and `lay_line` lays the
  crossovers its cycle needs as blueprint singles, recorded in `placed_turnbacks` (`is_blueprint_turnback`). Leaving
  Edit stops builds them (`finalize_line_crossovers`). Deleting one with the Delete tool would work, but the next stop
  click re-runs `lay_line`, and the proposer offers the same candidate again, so it comes back.
- **One stored fact: the line's dropped spots.** `LineData.xo_drops: Vec<[f64; 2]>`, the plane midpoint of each auto
  crossover the player removed from this line. Owner: the line (written only by the drop edit, carried by `Op::Line`,
  so undo, save and paste come with it). Reader: the one placer check below.
- **Invariant (I-drop):** no crossover the game lays for line L (cycle crossovers and Terminal scissors alike) passes
  through a spot in L's `xo_drops`. "Passes through": the spot projects inside the new single's end-to-end segment and
  lies within `TRACK_PITCH_M / 2` of it, which is "in the same gap between the same two tracks along its length". A
  crossover between other tracks is at least one pitch away, so it never matches.
- **The drop is a stop edit with one more fact.** `drop_auto_crossover(line, xo)`: the line's current data plus the
  spot, committed through the existing stop-edit path `commit_line(.., pre_ops, EditKind::Removal, ..)`, with the
  removal of `xo` (deletion, way restore, rejoin of the split halves) as its pre-ops. So the line is re-laid exactly as
  its next stop click would lay it: on existing track, or with the next-quickest crossovers, or not running (a removal
  never refuses, R35). One undo takes it all back, fact included.
- **Why the check sits in the placer, not the proposer.** The proposer prices a candidate on its piece and part
  (`Candidate { piece, part, keys, s0, s1 }`), but the placer lays it where it finds room nearest the platform, which
  can be on another piece (`arrival_start`, `far_start`). Only the laid single is the thing she clicked. `lay_input`
  already handles "the placer's result is unusable: disable the candidate and search again"; a dropped spot is one more
  reason in that loop, kept apart from `refused` so it never turns into "No room for crossovers".
- **Why nothing simpler works.**
  - Remembering only in `TrackApi` (like `placed_turnbacks`): undo would bring the crossover back but keep the veto, and
    a reload would forget it.
  - Storing the `Candidate`: piece ids renumber when the crossover splits its host and again when the drop rejoins it
    (the T-5486 heads-up), and Terminal scissors aren't candidates at all.
  - Storing `(piece, keys, s)` like a waypoint works too, but needs `TrackRemap::line`/`touches` edits and a validity rule
    for deleted pieces. A plane point needs neither: placed rails don't move (R3), and the frame and paste paths already
    carry plane points on lines (bus and ferry points).
  - One flag "no auto crossovers on this line" is coarser than her ask (she can already turn the feature off).
- **Per line, not per world.** She is editing one line; another line may still be given a crossover there. A world list
  would need its own op for undo and its own save and frame handling. Named in the ack so she can say otherwise.

## Two landings
- **L1 = T-5834, "Removed auto crossovers stay removed" (sim, tests, rules).** About 90-100 min, Gemini Neon.
  Safe stop: if time runs short, land without the save block (no player can drop anything until L2), and file
  "save, frame and paste carry dropped spots" as the rest, which must land before L2.
- **L2 = new task {after:T-5834}, "Click a proposed crossover to remove it" (app).** About 45-55 min. Neon by her
  "Neon builds all track rework"; it is a pattern-copy UI task that Sonnet also fits.

## Changes, L1
- **net.rs:** `LineData.xo_drops` (doc: T-5834, plane points, saved in the new block). `Network` column `line_xo_drops`
  beside `line_vias`. `same_service`'s `bare` clears it (a drop alone sets no rates).
- **net/store.rs:** the column in `new` and `grow_lines`, read in `line_data`, accessor `line_xo_drops(l)`.
  **net/edit.rs `set_line`:** written beside `line_vias`, cleared where vias are cleared.
- **Every `LineData` literal** gets `xo_drops: vec![]` (about 20, the compiler lists them).
- **wasm/crossovers.rs**
  - Split the per-crossover body of `sketch_cleanup_turnbacks` into `drop_turnback_ops(xo, sketched, ops)`; the
    cleanup keeps its `is_blueprint_turnback && !is_crossover_used` filter and calls it.
  - New `droppable_crossovers(line) -> Vec<u32>` (wasm): `line_crossovers(line)` that are `is_blueprint_turnback` and in
    no other rail line's `line_crossovers`, worked out in one pass over the other lines.
  - New `drop_auto_crossover(line, xo) -> u32` (wasm): refuse (`Issue::LinePath`) unless `xo` is droppable; spot =
    midpoint of `track_pos_at(xo, key, 0)` and `(xo, key, len)`; pre-ops from `drop_turnback_ops` (sketched, read, then
    unsketched); `d` = the line's data read while the pre-ops are sketched (so a waypoint on the rejoined piece comes
    remapped), plus the spot; then `commit_line(line, d, pre_ops, EditKind::Removal, true)`.
- **wasm/turns.rs**
  - New `fn on_dropped(&self, l, singles: &[u32]) -> bool`: I-drop's test for each single against `line_xo_drops(l)`.
  - `lay_input`: after `lay_candidate` lays something, if `on_dropped(inp's line, new singles)`, `unlay_to(mark)` and
    disable the candidate, without setting `refused`. The line id comes from `CycleInput` (add an accessor for its
    private `line`).
  - `ensure_terminal_scissors(l)`: the same check after each `lay_turn`, unlaying that leg.
  - Module doc (:3-9): one sentence that a dropped spot is never laid on.
- **Save:** a new trailing block after the newest one, copying `LRW1`/`LRW2`'s pattern (count, then per line its index,
  count and points on the 1 mm grid), with its level file `sim/save-levels/T-5834.level` and its line in save.rs's block
  docs. `every_written_block_is_listed_and_counted_in_the_level` must pass.
- **save/frame.rs `convert_frame`:** each line's points through `at_pt`, as bus points are.
- **wasm/copy.rs `ops_for`:** a pasted line keeps none (the spots are the source game's).
- **docs/track-rules.md** ("Turnbacks and auto-laid crossovers"; numbers at landing, since T-6122 and T-6124 add rows):
  - New rule row: "A crossover the player removes from a line's proposals is never laid again for that line through
    the same spot." Code `wasm/crossovers.rs` `drop_auto_crossover`, `wasm/turns.rs` `lay_input`, `on_dropped`. Check:
    the first test below.
  - New row, exception to D2: "A Terminal scissors leg the player removed is not laid again." Code
    `ensure_terminal_scissors`. Check: the Terminal test.

## Deletes
```
## Deletes
nothing goes by name; sketch_cleanup_turnbacks' body moves into drop_turnback_ops (refactor)
net lines: about +200 (the field and its ~20 literal sites, the block, two wasm fns, the check)
```

## Readers, from a search
| Thing | Readers (file:line) | Owner after |
|---|---|---|
| `sketch_cleanup_turnbacks` (body moves) | def crossovers.rs:1650; callers :1902, :1948, :2162, :2470, :2536 | crossovers.rs `drop_turnback_ops` |
| `lay_input` (gains the check) | def turns.rs:225; callers turns.rs:354, crossovers.rs:2389, detour.rs:104 | turns.rs |
| `ensure_terminal_scissors` (gains the check) | def turns.rs:429; callers turns.rs:339, crossovers.rs:2158 | turns.rs |
| `lay_candidate` (unchanged; T-6124 changes its return) | def turns.rs:102; caller turns.rs:265 | turns.rs |
| `is_blueprint_turnback` / `is_crossover_used` / `line_crossovers` (read by the list) | crossovers.rs:1469, :1500-1501, :1892, :1935, :1939, :2151, :2465, :2532, :2545, :2549; turns.rs:450; lines.rs:825; links.rs:259; saves.rs:375 | unchanged |
| `LineData` field and column (pattern: `vias`/`line_vias`) | net.rs:546, :622, :645, :1214; store.rs:114, :513, :629; edit.rs:413, :460; encode.rs:837-871; decode.rs:817; frame.rs:64-79 (plane points), :141; copy.rs:351 | the line (`Op::Line`) |
| `commit_line` (used, unchanged) | platforms.rs:682, :686-720 (the Removal branch) | platforms.rs |
| App, for L2 | world.ts:55 `TURNBACK_OPS`, :128 `queueStopEdit`; clockWord.ts:28; editTraits.ts:123; clockEdits.ts:447; protocolEdits.ts:235, :620; clockQueries.ts:73; tools.ts:506 (line hover), :548 (`lineClick`); toolDelete.ts:496 (the red `setPreview`) | app |

## What the player will see
Nothing until L2. After L2: while editing a line's stops, hovering a blueprint crossover the game laid for this line
(and no other line uses) draws it red, as the Delete tool does, with the tag "Remove crossover". A click removes it and
stop editing carries on. The line then runs as its next click would lay it: on other track, with a crossover the game
lays somewhere else, or, where it has no other way to turn, not running and shown broken until she changes something.
The game never lays a crossover through that spot for that line again, a Terminal scissors leg included; a crossover
she draws there herself still works. Undo brings it back. Crossovers on built track that she keeps are still built
when she leaves Edit stops. New strings: none; the tag reuses `tools.removeWhat` ("Remove {what}") with
`trackInspector.kind` crossover ("crossover"). One changelog item with L2. This adds a gesture and changes D2, so the
orchestrator files an ack.

## Edit time
- `on_dropped`: per laid single, a few point-to-segment tests; no scan.
- A dropped spot the proposer would pick costs one more `propose_cycle` round in `lay_input` (one per spot it hits,
  inside the existing `LAY_ROUNDS` cap). Lines with no drops run as today.
- `droppable_crossovers`: one pass over the other rail lines' `line_crossovers`, the same work `finalize_line_crossovers`'
  stale check does. L2 asks it once per world version on the first hover, never per pointer move.
- No whole-world scan in a loop over stops, pairs or lines; no cache skipped; nothing per preview.

## Derived state
None added. `xo_drops` is a stored player act. The droppable list is worked out on each ask.

## Tests (L1; what each must show)
Fixtures: turns_tests.rs `double(true)` and `add_line` (a W-E double whose ends get blueprint turnbacks), and
`scenes::double_line()` (wasm/tests/scenes.rs, Terminal scissors). Copy the save test from
`t6029_one_way_flag_round_trips_and_loads_from_old_pins`.
- **turns_tests.rs `t5834_a_dropped_crossover_is_not_laid_again`:** `droppable_crossovers(l)` lists the E turnback;
  dropping it returns 0, the single is gone and `xo_drops` holds one point; no auto single passes through it; a later
  stop edit (re-set the same stops) lays none through it either; one `undo` gives back the crossover and an empty list.
- **turns_tests.rs `t5834_a_terminal_scissors_leg_stays_dropped`:** on `double_line()`, drop one leg; the next stop edit
  leaves that leg unlaid and the other leg standing.
- **turns_tests.rs `t5834_a_crossover_another_line_uses_is_not_droppable`:** a second line over the same turnback; the
  list leaves it out and the drop is refused.
- **save/tests.rs `t5834_dropped_spots_round_trip`:** save and load keep the points (1 mm); `convert_frame` moves them
  with the track (one point added to `t5395_convert_frame_preserves_all_non_geometric_blocks`).
- **Stop rule:** every existing test runs with empty `xo_drops`, so nothing else may change. If any existing turns,
  crossover, stubturn, mend or save test fails, stop and report it (test, expected, got).

## Done command and budget
- L1: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`; `node trainworld/checks/track-rules.mjs --enforce`;
  `node trainworld/checks/gates.mjs --change feature`. Budget row "Trip figures, sim" without `--full`; the NYC figure
  diff can be skipped (no save holds a drop).
- L2: `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, one game run (`checks/play.mjs`) showing the red
  hover, the drop, and the next stop click not laying it back, with 1 screenshot; `gates.mjs --change feature`.

## L2 changes (app)
- protocolEdits.ts: edit op `dropCrossover { line, edge }`; query `{ what: "droppableCrossovers"; line }`.
- clockEdits.ts (case calling `drop_auto_crossover`), clockQueries.ts (answer), editTraits.ts (as `toggleStop`),
  world.ts `TURNBACK_OPS` and clockWord.ts `LINE_PATH_OPS` (so it clears bad notices and is worded like a stop edit).
- New map/xoDrop.ts: the list per world version; the pick (`railHit` over those edges' `edgePts`, as `viaTrack`); the
  red stroke through `renderer.setPreview(strokesFromDrawn(.., true, false))` as `drawGone` does; the tag.
- tools.ts line hover (:506): after the stop markers find nothing. lineTool.ts `lineClick`: after the marker and
  waypoint checks, before the station hit; sent through `queueStopEdit` so it stays in order with stop clicks.
- docs/ui-building.md "Stop editing mode": one bullet. Changelog item: "While editing a line's stops, click a blueprint
  crossover the game laid to remove it; the game won't lay one there for that line again."

## Production files
L1:
- trainworld/sim/src/track/net.rs#LineData#same_service#Network
- trainworld/sim/src/track/net/store.rs#new#grow_lines#line_data#line_xo_drops
- trainworld/sim/src/track/net/edit.rs#set_line
- trainworld/sim/src/track/net/cycle.rs#CycleInput (a `line()` accessor only)
- trainworld/sim/src/track/wasm/crossovers.rs#sketch_cleanup_turnbacks#drop_turnback_ops#droppable_crossovers#drop_auto_crossover
- trainworld/sim/src/track/wasm/turns.rs#lay_input#ensure_terminal_scissors#on_dropped
- trainworld/sim/src/track/save.rs (block docs), trainworld/sim/src/track/save/encode.rs#encode_as, trainworld/sim/src/track/save/decode.rs#decode_read_at, trainworld/sim/save-levels/T-5834.level
- trainworld/sim/src/track/save/frame.rs#convert_frame
- trainworld/sim/src/track/wasm/copy.rs#ops_for
- `LineData` literal sites: bench.rs, tests.rs, wasm/bus.rs, wasm/ferry.rs, wasm/lines.rs, save/decode.rs, and tests in net/cycle_tests.rs, save/tests.rs, wasm/balloon_tests.rs, wasm/built_day_tests.rs (the field only)
- tests: trainworld/sim/src/track/wasm/turns_tests.rs#t5834_a_dropped_crossover_is_not_laid_again#t5834_a_terminal_scissors_leg_stays_dropped#t5834_a_crossover_another_line_uses_is_not_droppable, trainworld/sim/src/track/save/tests.rs#t5834_dropped_spots_round_trip#t5395_convert_frame_preserves_all_non_geometric_blocks
- docs: trainworld/docs/track-rules.md

L2: app/src/workers/protocolEdits.ts, clockEdits.ts, clockQueries.ts, editTraits.ts, clockWord.ts; app/src/game/world.ts;
app/src/map/xoDrop.ts (new), tools.ts, lineTool.ts#lineClick; trainworld/docs/ui-building.md.

## Overlap with open trees and T-6124
- **t6122 (T-6122):** edits crossovers.rs near :1845 (`run_line_turnbacks_kind`), net.rs `Issue`, copy.rs `named`,
  platforms.rs :757, track-rules.md rows. All different items from L1's: merge only. Row numbers at landing.
- **t6080 (T-6080 + T-6108 L2):** edits net.rs `Network` (:1180), store.rs (:92), save.rs/encode.rs/decode.rs with its
  own level file. Level files don't collide; the hunks are near L1's column and block, so the second to land rebases
  (merge only). Its app edits (TrackPicture, blueprintPick) don't touch L2's files.
- **T-6124 (waiting on her wording):** deletes `turned_at`, the `fresh` vec and `lay_candidate`'s returned stop inside
  the same `lay_input` loop L1 adds its check to; text conflict only, the second rebases (about 5 min). No meaning
  clash: a drop stores a place, and pricing never reads it. Once the 400 m cap goes, one game-laid crossover may turn
  both ends of a short line; dropping it re-lays both ends by the new real price, which is the intended behaviour.
  Neither waits for the other.

## Estimate
- Similar: T-6029 (a save flag with load, +126/-109) 59 min (launches.jsonl:630, landings.jsonl:439); T-6022 (+102/-141)
  115 min; T-6040 (router rule and tests) 86 min.
- L1 about +230/-25 with about 20 one-line literal edits: **90-100 min**, Gemini Neon. L2 about +130: **45-55 min**.

VERDICT: simplest
edit time ok
derived state: none (xo_drops is a stored player act on the line)
visible: nothing in L1; L2 adds hover-red and click-to-remove on proposed auto crossovers while editing stops
gaps: per line, not per world (in the ack); a Terminal bought after a drop doesn't re-lay the dropped leg; moving the track away from a spot lets a crossover come back there
