# T-6127 plan: click a game-laid crossover to drop it

## Design round 1 (after the Opus review)
Read-only round, 12-11, against master and the t6127 tree's diff (artifacts/trainworld/claude-reviews/t6127-review.md,
verdict "redo simpler"). The tree's app work stays; this changes what the edit carries and adds one sim refusal.

### Simplest model
- **One stored fact, unchanged:** the line's dropped spots (`LineData.xo_drops`, owner the line, written only by the
  drop). One geometric rule already says which crossover a spot names: `on_dropped`'s "passes through" test (the spot
  projects inside the single's end-to-end segment, within `TRACK_PITCH_M / 2`). The fix is to make the drop edit use
  that same rule, so "what a click removes" and "what the placer never lays again" are one test, not two.
- **Finding 1: the edit names its crossover by its spot.** `dropCrossover { line, at: [x, y] }`; no edge id crosses the
  queue. The sim owns the spot: `droppable_crossovers` returns it, the app only echoes it back. When the edit runs,
  the sim drops whichever of the line's droppable crossovers passes through `at`. A stop edit in flight that re-lays the
  same turnback under a new id is still matched (it passes through the same spot); one that moved it away leaves
  nothing to match, and the drop is refused as gone. Edge ids stay inside one world version (drawing and picking).
- **Finding 2: a drop never stops a running line.** `drop_auto_crossover` commits as today (a Removal, so the re-lay
  finds the next way to turn), then: if the line ran before and does not run now, `take_back()` and refuse. This is the
  pattern `run_line_turnbacks_core`'s `commit` closure already uses for a broken Add. "Runs" is one helper,
  `TrackApi::line_running(l)` (`!line_broken && check_line(l).is_ok() && svc.lines[l].ok`, moved from
  `copy_tests.rs` `line_runs`, which then calls it). "Ran before" keeps a drop on an already broken line allowed, so it
  never blocks fixing one. R35 ("removing a stop, platform or station always succeeds") is about her own stops, not
  proposals, so nothing conflicts.
- **Why not grey out needed crossovers in the hover:** knowing in advance means a trial re-lay per crossover per world
  version, a derived list redone after every stop click. The case is rare (a line's last way to turn back), so the
  click finds out and says so. Not filed as a follow-up.

### Sim changes (wasm/turns.rs unless named)
- `crossover_spot(xo) -> [f64; 2]`: the quantised midpoint, moved out of `drop_auto_crossover` (its one owner).
- `passes_through(e, p) -> bool`: the per-single body of `on_dropped`, which then calls it.
- `droppable(line) -> Vec<u32>`: today's body of `droppable_crossovers` (Rust callers and tests use it).
- wasm `droppable_crossovers(line) -> Vec<f64>`: flat `[edge, x, y]` per droppable crossover, from the two above.
- wasm `drop_auto_crossover(line, x, y)`: `xo` = first of `droppable(line)` with `passes_through(xo, [x, y])`; none:
  `refuse(Issue::NoSuchEdge { edge: u32::MAX })` (precedent links.rs:899; "That track is not there any more.").
  Stores `crossover_spot(xo)`. After `commit_line` returns 0: `ran && !line_running(line)` gives `take_back()` and
  `refuse(Issue::TurnbackNeeded { line })`.
- net.rs `Issue::TurnbackNeeded { line: u32 }` (doc: T-6127, a drop that would leave a running line unable to turn
  back); the compiler lists the matches to extend (copy.rs:96 `named`, world/history.rs:388).
- copy_tests.rs: `line_runs` calls `TrackApi::line_running`.

### App changes (the t6127 tree's files)
- protocolEdits.ts: `dropCrossover { line; at: [number, number] }` (was `edge`).
- clockEdits.ts: `a.drop_auto_crossover(op.line, op.at[0], op.at[1])`. clockQueries.ts unchanged (already a Float64Array).
- xoDrop.ts: the cached list becomes `{ edge, at }` entries read from the triples; the pick still tests `edge`'s
  points; `xoAt` returns the entry.
- lineTool.ts `dropCrossover(tk, at)`: sends `at`. Nothing else in the queue code changes.
- issues.ts: `TurnbackNeeded: () => t("issues.turnbackNeeded")`; the key in en.json and context.json ("Refusal notice
  when the player clicks a proposed crossover to remove it while editing stops, and the line would have no other way
  to turn back").
- The refusal reaches the player through `edit()`'s normal path (world.ts:237 `refusalText`), with the knock
  (buildSound plays the pop only on `a.ok`). The hover stays red with "Remove crossover"; no other UI change.
- docs/ui-building.md bullet: add "refused, with a notice, when the line would then have no way to turn back".
- docs/track-rules.md: new row beside R63, "Removing a proposed crossover is refused when the line ran before and
  would no longer run after.", code `wasm/turns.rs` `drop_auto_crossover`, check the second test below. R63's check
  column gains the first test.

### What the player sees
As before, plus: clicking the crossover a line needs to turn back knocks and shows "The line needs this crossover to
turn back." Nothing changes and nothing is saved. New string (notice), `issues.turnbackNeeded`:
new -> "The line needs this crossover to turn back."
Reused: `issues.noSuchEdge` "That track is not there any more." (a click on a crossover a stop edit had just moved).

### Tests
- **Existing t5834 tests:** switch to `droppable(l)` and `drop_auto_crossover(l, sp[0], sp[1])` with
  `sp = a.crossover_spot(xo)`. If `t5834_a_dropped_crossover_is_not_laid_again`'s drop is now refused, that fixture's
  line had no other way to turn: stop and report (test, expected, got); don't change its expectation.
- **turns_tests.rs `t6127_a_drop_names_its_crossover_by_spot`:** on `double(true)` + `add_line`, take the E spot from
  the list; re-set the same stops (the line is re-laid, ids may change); the drop by that spot returns 0 and leaves no
  single through it; a drop at a spot 200 m off any crossover is refused with `NoSuchEdge` and changes nothing
  (crossovers, `xo_drops`, and one `undo` still undoes the earlier drop).
- **turns_tests.rs `t6127_dropping_the_last_way_to_turn_back_is_refused`:** a short straight double
  (`scenes::straight(2, 1600.0, ..)`, W at 300, E at 1300; tune if needed), repeatedly drop the line's E-end
  crossover: every accepted drop leaves `line_running` true; within 30 rounds one is refused with `TurnbackNeeded`,
  and after it the line still runs, `xo_drops` and the crossovers are as before the click, and one `undo` undoes the
  previous accepted drop.
- **Game run (play.mjs, one):** the red hover, a drop, the next stop click not laying it back (as the original Done),
  one screenshot. The refusal is shown by the sim test; screenshot its notice only if the run reaches it cheaply.

### Done and size
`agent_cargo.py test`, `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, `checks/track-rules.mjs
--enforce`, the game run, `gates.mjs --change feature`. Budget "App logic" plus the Rust tests. Sim about +70/-25,
app about +15/-10, two tests. **About 45 min** in the existing t6127 tree (resume its builder), one run; no split.
Same fault elsewhere, not in this run: `addVia`/`lineVia` also carry an edge id across the queue (review finding 1's
note). A stale one puts a waypoint on the wrong piece, visible and undoable, never stuck or hidden; worth a task only
if seen in play.

VERDICT: simplest

This is Landing 2 of notes/T-5834-plan.md (section "L2 changes (app)" and its L2 production files, the "L2" lines of
"Tests" and "Estimate"), checked with that plan (notes/T-5834-check.md). Landing 1 landed as T-5834 (fe2f9bc38): the
sim's `drop_auto_crossover` and `droppable_crossovers` exist and a line stores its dropped spots. Opus's code-written
review of landing 1 (artifacts/trainworld/claude-reviews/t5834-code-written.md) had a finding to fix before this
landing exposes the drop: it was fixed in landing 1; read that review's finding 1 to confirm.

Invariant: the only way a player drops a game-laid crossover is this click while editing a line's stops, sent through
`queueStopEdit` so it stays in order with stop clicks.

## What the player will see
While editing a line's stops, hovering a blueprint crossover the game laid for this line alone turns it red like the
Delete tool, tagged with the existing "Remove crossover" text; a click removes it, and the game never lays one through
that spot for that line again. A crossover drawn there by hand still works; undo brings it back. No new strings.
Changelog item: "While editing a line's stops, click a blueprint crossover the game laid to remove it; the game won't
lay one there for that line again."

## Production files
- app/src/workers/protocolEdits.ts#*; app/src/workers/clockEdits.ts#*; app/src/workers/clockQueries.ts#*;
  app/src/workers/editTraits.ts#*; app/src/workers/clockWord.ts#LINE_PATH_OPS; app/src/game/world.ts#TURNBACK_OPS;
  app/src/map/xoDrop.ts (new); app/src/map/tools.ts#*; app/src/map/lineTool.ts#lineClick; docs/ui-building.md

## Done
`agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, one game run (`checks/play.mjs`) showing the red hover
and a dropped crossover staying dropped after the next stop click, `node trainworld/checks/gates.mjs --change feature`.
Budget "App logic". About 50 min, Neon.

VERDICT: simplest (the T-5834 plan's, checked)
