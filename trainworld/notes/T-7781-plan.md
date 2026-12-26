# T-7781: stops and waypoints share one hover and click path

Written 2026-12-26 by the track lead, read on master d3d97cded (nothing run). Check: `T-7781-check.md`, pass with fixes, and three finds by a reader (`T-7781-read-readers.md`), all taken in. Replaces landing 2 of `one-stop-model-plan.md`. One landing, about 100 min, Claude Sonnet. **After T-7727 landing 2** (same functions; it lets a waypoint that can't be reached go in) **and after T-7864** (holds `add_exact_stop_after`). Before or after T-7782, either works.

Anita, 12-24: "make waypoints consistent with stops so that we stop having to implement things twice".

## Does the older plan still fit? Yes, with three changes

- **T-7863 and T-7864 don't change the design.** They touch `sim/` only, and the rows still name a place as they do today (`afterRun`, `afterHop`). T-7885 and T-7546 share no function with it.
- **"Why it won't go in" shrinks.** After T-7727 landing 2 a waypoint nobody can reach goes in and the line shows as broken, as with a stop. So the hover says "unreachable", as a stop's does. Two refusals stay: 4 between two stops already, and one-way track the wrong way.
- **It is not app only.** Taking a waypoint out, and the row buttons, have no preview in the sim yet: about 45 lines of Rust.

Switching a loop to one way with a waypoint that only fits the other way is T-7782's (its step 6), not this one's.

## The rule

**The hover asks the sim the same message the click will send, as a dry run, and one function sends the clicks.** Enforces R36: "A preview is a dry run of the real edit, so the preview and the edit always agree." Rule rows added, reworded or removed: 0.

## What the player sees

1. Pointing at a waypoint's dot draws the line without that waypoint. Today: words only.
2. With "Add stop" or "Add waypoint" armed on a row, pointing at a station, a platform or a track draws the route. Today: words only, for both.
3. Pointing at a track with Shift says when trains will newly reverse, when the waypoint can't be reached, and when it won't go in and why. Today: only "Add waypoint".
4. After a waypoint click that makes trains newly reverse, the tag says where, as after a stop click.

The click itself still draws nothing before the sim answers, for stops and waypoints alike: "Stop clicks show only the calculated line, no first guess" (T-6075, `LINE_PATH_AHEAD` off). The older plan's "route right at the click" is dropped for that.

Not previewed: dragging a waypoint (a question for each track passed), the touch buttons (no pointer), a right click.

## The change

**Sim**
1. `via_path` keeps its four arguments (Rust tests and `checks/lib/edit-steps.mjs` call it).
2. New beside it, three functions of the same three lines over `dry_click`: `via_path_at` (the arguments of `add_line_via_at`), `drop_via_path(line, index)` and `stop_after_path(line, run, after, station, side, place, insert)`.
3. All four report newly reversing trains with `insert_tier`, from a `click_snapshot` taken before. `add_line_via`, `add_line_via_at` and `add_exact_stop_after` record it as `toggle_stop`'s add does (`record_click_tier`, reset on entry as `platform_stop` does), so the click's answer has it too. A waypoint taken out reports none, as a stop's.
4. `refusal_tier` gains a code for `ViaFull` (12 is taken by "room": use the next free one); `OneWayReach` has 11.

**App**
5. `lineToolAhead.ts`: one kind of question, `{ what: "editPath", op }`, where `op` is the very `EditOp` the click sends: `toggleStop`, `lineVia`, `dropVia`, `addExactStopAfter`. The worker's one handler (`clockQueries.ts`) picks the sim function by `op.op`, for `lineVia` as `applyInner` picks the click's. `clickPath` and `viaPath` go, also from the `pointer` test in `handleQuery`, where `editPath` takes their place: without it a click would wait behind hovers again (T-7777 landing 3). `platformReach` stays: its answer has more in it.
   Two ops are the same question when all fields but `autoFast` match; for `lineVia` also without `at`, so moving along one track still costs one read.
   `hoverStop`, `hoverVia` and `hoverTier` become `hoverEdit(op)` and `hoverAnswer(op)`.
6. `lineGuess` and `LINE_PATH_AHEAD` stay as they are. `stopPath` only asks for its answer under the new name.
7. `stopMarkers.ts` `hover`: works out one target (station, platform, track spot, waypoint dot), then the op a click there would send, then asks and words it. The armed row comes in as the op's place, through `rowPosition` without its message. `words` and `unreachable` take the op.
   When the armed row changes or goes (Escape, a click, another row), the drawn route goes too: an effect of its own on `stopRowAdd` in the constructor calls `hoverPath(null)`. That covers every place that clears the row, so `tools.ts` and `main.ts` need nothing, and an answer still on its way then draws nothing.
8. `lineTool.ts`: `sendLineEdit(tk, make, opts)` replaces the bodies of `addVia`, `dropCrossover`, `dropVia`, `moveVia`, `addExactStopAfter` and `platformStop`. `make` returns the op when its turn comes, or null. What differs is passed in: whether the notice is quiet, whether a missing line stops it, and what to put back when refused (`resetVias`, `clearHot`, `settlePlatform`). A refusal's reason shows at the pointer for all of them, as it does for waypoints. `toggle` stays: plain stop clicks go at once (T-4114). `platformStop` may send `dropExactStop` instead, for a circle with two numbers (T-7864): keep that in its `make`.

About 160 out, 150 in, with the sim part.

**Fault to fix on the way** (read, not seen): after a stop click, `noteReversal` uses the hover's words, so it can say "Click to add a stop. Trains reverse at a station" about a stop just added. The two new "reverse" strings below fit both places.

## Strings (for Anita's review; the first four copy a stop's wording)

- "Unreachable waypoint" (stop: "Unreachable stop")
- "Unreachable waypoint. The line will not run if this waypoint is added." (stop: "Unreachable stop. The line will not run if this stop is added.")
- "Trains reverse at the end of the track" / "Trams reverse at the end of the track" (stop: "Click to add a stop. Trains reverse at the end of the track")
- "Trains reverse at a station" / "Trams reverse at a stop" (stop: "Click to add a stop. Trains reverse at a station")
- Reused: "Trains reverse at {name}", "Add waypoint", "Click to remove the waypoint", "Drag to move", and the refusals' own words in `issues.ts`.

## Production files

- trainworld/sim/src/track/wasm/vias.rs#via_path#add_line_via#add_line_via_at
- trainworld/sim/src/track/wasm/lines.rs#refusal_tier
- trainworld/sim/src/track/wasm/platforms.rs#add_exact_stop_after
- trainworld/sim/src/track/wasm/vias_tests.rs#t6910_via_path_is_the_click
- trainworld/sim/src/track/wasm/stop_edit_tests.rs#t7163_stop_click_reports_new_reversal_tier
- trainworld/app/src/map/lineToolAhead.ts#PathTarget#readFor#askPath#hoverStop#hoverVia#hoverPath#hoverTier#stopPath
- trainworld/app/src/map/lineTool.ts#rowPosition#addVia#dropCrossover#dropVia#moveVia#viaRefused#addExactStopAfter#platformStop#stopEdited
- trainworld/app/src/map/stopMarkers.ts#constructor#hover#words#unreachable#clickWords#activate#clickVia#noteReversal
- trainworld/app/src/workers/clockQueries.ts#QUERY_HANDLERS#handleQuery
- trainworld/app/src/workers/clockEdits.ts#applyInner
- trainworld/app/src/workers/clockClient.ts#STOP_READS
- trainworld/app/src/workers/protocolEdits.ts#EditOp
- trainworld/app/src/i18n/context.json
- trainworld/app/src/i18n/messages/en.json
- trainworld/docs/architecture.md
- trainworld/docs/ui-building.md
- trainworld/changelog/next.json

(the three new preview functions go in `wasm/vias.rs`, so `platforms.rs` isn't held whole; and the other language files, as `docs/text-style.md` says)

## Checks

- `t6910_via_path_is_the_click` grows a table: add a waypoint freely, from a row, take one out, add a stop after a row. For each: the hover's rows are the line's rows after the click, and the hover leaves the game as it was. Its scene is `detour_line()`, as now.
- Reversals go into `t7163_stop_click_reports_new_reversal_tier`, on its own scene: Z added after B from B's row, hover and click both say "reverses at B". Then a waypoint on the branch to Z: hover and click say the same, whatever it is. **If the waypoint makes no new reversal there, two tries at a scene, then stop and report the shape you need.** No new test function.
- `agent_cargo.py test --full`, `track-rules.mjs`, `agent_cargo.py wasm`, typecheck.
- `edit-work.mjs <tree> --saves typical`, then `--saves big`: a click does no more work than master's (within 1%, for the reversal it now reports). The new hovers only run where nothing was asked before. Each does at most one place's work: a waypoint out prices the line once, a row's add has its hop given. Count each once on the big save's lines 35 and 227. **Limit**: no more than master's `via_path` in the middle of the same line, in the same run (for a stop from a row: master's `click_path` of the same station). Over it: that one hover goes back to words only, the rest lands, and the report gives the counts.
- One game run on the typical save, a screenshot of each of the four things above, and: a fast click before the hover's answer is in still works; moving the pointer off clears the drawn route; an armed row then Escape leaves nothing drawn.
- Changelog, one item: `tools/changelog.py add "pointing at a waypoint, or at a station or track after a stop row's add button, draws the route you would get" --area track --task T-7781`.

**Done**: `clickPath`, `viaPath`, `hoverVia` and five of the six senders are gone, and the four things show. **Stop** if a hover and its click disagree anywhere: that is a fault in the sim's dry run, not something to word around.
