# T-7781: stops and waypoints share one hover and click path

Written 2026-12-28 by the track lead, read on master 5f539adb0 (nothing run). Replaces the plan of 12-26, which T-7977, T-8006 and T-8017 overtook; its check (`T-7781-check.md`) is taken in where it still applies. One landing, about 150 min, Claude Opus, safe to stop after step 2.

**It can start now.** It doesn't need T-8050 or T-8054: it asks the sim's edits as they are and changes none. They touch other functions of `wasm/lines.rs` and `wasm/platforms.rs`; whoever lands second rebases. The simpler rule for where a waypoint stands (`T-8050-plan.md` section 7) is no longer part of this task: it is a task of its own after T-8054. T-7805 can follow this one directly, T-7783 waits for T-8054 too.

Anita, 12-24: "make waypoints consistent with stops so that we stop having to implement things twice".

## The rule

**What the pointer is on is worked out once, for the hover and the click alike, and gives the one message a click there sends. The hover asks the sim that message as a dry run.** This is R36, "A preview is a dry run of the real edit, so the preview and the edit always agree." Rule rows added, reworded or removed: 0. No goal gets less true.

Why nothing simpler: today `lineClick` and `StopMarkers.hover` each decide what is under the pointer, in a different order, and each kind of target has its own question, its own "is this the click I asked about" and its own sender. A shared question alone would leave the two orders.

## Already there since the old plan

A waypoint's hover warns when the line would lose its route (`stopMarkers.breaksLineVia`). A hover pauses, goes on where it stopped, and is called off (`track/hover.rs`, `workers/stopSign.ts`). An unreachable waypoint goes in and the line is broken.

## What the player will see

1. Pointing at a waypoint's dot draws the line without that waypoint. Today: words only.
2. With "Add stop" or "Add waypoint" armed on a row, pointing at a station, a platform or a track draws the route, and the same warnings and reasons as without a row. Today: words only.
3. Pointing at a track with Shift also says where trains will newly reverse, and why a waypoint is refused (tram track, one-way track, four already between two stops).
4. After a click or a drag that puts a waypoint where trains newly reverse, the tag says where, as after a stop click.
5. On a line that is already broken, a station or track that no track joins to the line's stops says "Unreachable stop" or "Unreachable waypoint". Today: nothing.
6. With Shift held over a station, the hover says only what the Shift click does, with no warning about the plain click (T-7793).
7. The reversal goes on a line of its own under "Click to add a stop". Same words.
8. After a stop click the tag no longer says "Click to add a stop" about the stop just added (a fault, read in `noteReversal`).

Still words only: dragging a waypoint (a question for each track passed), touch (no pointer), a right click, Shift over a station (whether it can be one way takes a whole route search, as today).

## The change

**App: one answer to "what is the pointer on"**
1. `lineTool.ts`, new `aimAt(tk, px, py, shift)`: the first that holds, or nothing.

   | Order | Pointer and mode | Gives |
   |---|---|---|
   | 1 | the row's waypoint button is armed | track: `lineVia` at the row; else the hint |
   | 2 | the row's stop button is armed | platform circle, station mark or drawn station: `addExactStopAfter`; a refused station: its reason; else the hint |
   | 3 | exact line, Shift | the "any platform" circle: nothing; track: `lineVia`; else the hint |
   | 4 | platform circle | `platformStop`, or `dropExactStop` where the circle has a stop to drop |
   | 5 | station mark | `toggleStop`; with Shift `oneWayStop` |
   | 6 | waypoint's dot | `dropVia` |
   | 7 | proposed crossover, no Shift | `dropCrossover` |
   | 8 | drawn station without a mark | as 5; its reason if refused; the hint on an exact line showing circles |
   | 9 | Shift over track | `lineVia` |

   That is `lineClick`'s order today. It returns the target and the op, or the hint's text. `lineClick` keeps the touch Waypoint button and the bus branch, then acts on the aim. `StopMarkers.hover` acts on the same aim: cursor, highlight, words, question. `tools.ts` calls `aimAt` once per move and passes it on, so the crossover's own hover (`xoHover`) takes row 7 instead of asking again. `routeMarks.ts` `hit` keeps its own list of what lies on top: replace it with `aimAt` giving nothing.
   Where the hover said something else than the click did, the click is right. Known: Shift over an exact line's station with no track under it said "Add waypoint"; Shift over a dot.
   An armed row's place comes through `rowPosition`, split from its message so a hover never puts up a notice.

2. `sendLineEdit(tk, make, opts)` replaces the bodies of `addVia`, `dropCrossover`, `dropVia`, `moveVia`, `addExactStopAfter` and `platformStop`. `make` returns the op when its turn comes, or null. Passed in: whether the notice is quiet, and what to put back when refused (`resetVias`, `clearHot`, `settlePlatform`). A refusal's reason shows at the pointer for all of them, as it does for waypoints. `toggle` stays: plain stop clicks go at once (T-4114). `platformStop`'s wait for `lastStopAt` stays inside its `make`.

   **Safe to stop here.**

**Sim: every click has a dry run**
3. New file `wasm/click_path.rs`. `lines.rs` has 3 lines left, so what answers a hover moves there from it, from `vias.rs` and from `platforms.rs`: `click_path`, `via_path`, `exact_drop_at`, `dry_click`, `DryClick`, `put_tail`, `pack_path`, `refusal_tier`, `click_snapshot`, `record_click_tier`, `insert_tier`. `lines.rs` re-exports what tests name through it. Moved unchanged but for this:
   - `exact_drop_at` becomes `drop_stop_path(line, run, idx)`, in `pack_path`'s form.
   - New: `via_path_at` (the arguments of `add_line_via_at`), `drop_via_path(line, k)`, `stop_after_path` (the arguments of `add_exact_stop_after`). `via_path` keeps its four arguments: Rust tests and `checks/lib/edit-steps.mjs` call it.
   - `Pointed` (`track/hover.rs`) gains the row's place on `Track` (none for a free click), a waypoint by its number, and a stop after a row. `add_line_via_at` goes through `clicked`, so it takes over its hover's work.
4. `put_line_via` and `add_exact_stop_after` record the reversal (`click_snapshot` before, `record_click_tier` after), as `record_stop_click` does. The four `*_path` functions read `last_click_tier`; the two that take something out give none.
5. `refusal_tier` gets code 13 for `ViaFull`.
6. `pack_path`'s third number, -1 today on a click that goes through, is 1 when the line has no route after it **and** no track joins what was added to the stop before or after it (`Network::joined_by`; for a waypoint, an end of its piece). Two walks at most, only on a line left without a route.

**App: one question**
7. `editPath`, `{ what: "editPath", op }`, where `op` is the very `EditOp` the click sends. `clickPath`, `viaPath` and `platformReach`'s `drop` go. One function in `clockQueries.ts` picks the sim call by `op.op`: `toggleStop`, `lineVia` (at a row where it has `after`, as `applyInner`), `dropVia`, `addExactStopAfter`, `dropExactStop`. `platformReach` stays for a platform click: its answer has more in it. `editPath` takes their place in every list that names them (table below).
8. `sameOp(a, b)`, next to `EditOp`: all fields but `autoFast`. `stopSign.ts` `clickOf` uses it for `editPath`. `readFor` uses it without `lineVia`'s `at`, so moving along one track still costs one read. `pointerAt` names the op the same way.
9. `lineToolAhead.ts`: `hoverStop`, `hoverVia`, `hoverTier`, `currentVia` become `hoverEdit(op)` and `hoverAnswer(op)`. `stopPath` asks under the new name.
10. `stopMarkers.ts`: `hover`, `words`, `unreachable`, `waypointWords` and `reword` take the aim. One table from the answer's code to its reason: 3 `issues.linePath`, 9 `issues.tramTrack`, 11 `stopMarkers.wrongWay`, 13 `issues.viaFull`; a stop keeps "Unreachable stop" for 3. `noteReversal` holds its tag at the pointer for a waypoint.
    A dropped circle's answer has no platform reason in it: its landing only marks the circle as asked, since a circle in use needs none.
11. The drawn route goes when the armed row changes or goes (Escape, a click, another row): in the effect on `stopRowAdd` that is already in the constructor.
12. `withClickTier` (`clockEdits.ts`) also wraps `lineVia`, `moveVia` and `addExactStopAfter`.

About 230 lines out, 230 in, not counting what moves.

## Strings (for Anita's review)

- "Click to add a stop. Trains reverse at the end of the track" -> "Trains reverse at the end of the track" (trams: "Trams reverse at the end of the track"), under the line "Click to add a stop"
- "Click to add a stop. Trains reverse at a station" -> "Trains reverse at a station" ("Trams reverse at a stop"), the same
- "Click to add a stop. Trains reverse at {name}" goes: "Trains reverse at {name}" is there already
- New: "Unreachable waypoint" (a stop's is "Unreachable stop")
- Reused: "Add waypoint", "Click to add a stop here", "Click to remove the waypoint", "Drag to move", "One-way track runs the wrong way", "Trains can't run on tram track.", "There can be at most 4 waypoints between two stops.", "No track joins these stations in this order.", "Unreachable waypoint. The line will not run if this waypoint is added."

## Not asked for

Nothing.

## Readers (grep on master 5f539adb0)

| What | Read at |
|---|---|
| `clickPath`, `viaPath` | `lineToolAhead.ts:15,30-34,42,65,69,73,123,131`; `stopMarkers.ts:1222,1504`; `clockClient.ts:89` (`STOP_READS`); `clockQueries.ts:34,35,150` (without the last a hover never goes on after a pause); `oneRead.ts:84`; `stopSign.ts:32,33,49,50`; `protocolEdits.ts:589,591` |
| `platformReach` with `drop` | `stopMarkers.ts:568`; `lineToolAhead.ts:35`; `clockQueries.ts:43`; `stopSign.ts:51,52`; `protocolEdits.ts:600` |
| `via_path` | `runs_tests.rs:336`, `tram_tests.rs`, `turns_tests.rs`, `vias_tests.rs`, `checks/lib/edit-steps.mjs:400` |
| `reverseEnd`, `reverseAt`, `reverseSome`, `reversedAt` | `stopMarkers.ts:1101-1104,1301` |
| `Pointed` | `wasm/lines.rs:352,417`; `wasm/platforms.rs:370,379,459,950,1320`; `wasm/vias.rs:18,22` |

## Deletes

`clickPath`, `viaPath`, `platformReach`'s `drop`, `exact_drop_at`, `hoverStop`, `hoverVia`, `hoverTier`, `currentVia`, `viaRefused`, the target order inside `StopMarkers.hover`, five of the six copies of the queue wrapper, `stopMarkers.reverseAt`. Nothing old is kept beside the new.

## Edit time and worked-out state

- A click does the same work plus `click_snapshot` and `insert_tier`, as a stop click does today.
- Each new hover prices at most one place: a waypoint out is one route, a row's place is given. They pause and are called off like the others.
- State: none. The one held answer (`read`) stays, still keyed by game and edits sent.

## Production files

- trainworld/sim/src/track/wasm/click_path.rs#* (new)
- trainworld/sim/src/track/wasm/lines.rs#click_path#dry_click#DryClick#put_tail#pack_path#refusal_tier#click_snapshot#record_click_tier#insert_tier
- trainworld/sim/src/track/wasm/vias.rs#via_path#add_line_via_at#put_line_via
- trainworld/sim/src/track/wasm/platforms.rs#exact_drop_at#add_exact_stop_after
- trainworld/sim/src/track/wasm.rs#click_path (one `mod` line)
- trainworld/sim/src/track/hover.rs#Pointed
- trainworld/sim/src/track/wasm/vias_tests.rs#t6910_via_path_is_the_click
- trainworld/sim/src/track/wasm/stop_edit_tests.rs#t7163_stop_click_reports_new_reversal_tier#t6966_ghost_rows_are_the_clicks_rows
- trainworld/app/src/map/lineTool.ts#aimAt#lineClick#rowPosition#sendLineEdit#addVia#dropCrossover#dropVia#moveVia#viaRefused#addExactStopAfter#platformStop#stopEdited
- trainworld/app/src/map/lineToolAhead.ts#PathTarget#prefixOf#readFor#pointerAt#askPath#hoverStop#hoverVia#currentVia#hoverTier#leavesNoRoute#stopPath
- trainworld/app/src/map/stopMarkers.ts#constructor#hover#words#waypointWords#routeWarning#unreachable#clickWords#reword#activate#clickVia#noteReversal#platTarget#recordPlatReach#overName
- trainworld/app/src/map/tools.ts#move
- trainworld/app/src/map/xoDrop.ts#xoHover
- trainworld/app/src/map/routeMarks.ts#hit
- trainworld/app/src/workers/clockQueries.ts#QUERY_HANDLERS#handleQuery
- trainworld/app/src/workers/clockEdits.ts#applyInner
- trainworld/app/src/workers/clockClient.ts#STOP_READS
- trainworld/app/src/workers/stopSign.ts#signFor#clickOf
- trainworld/app/src/workers/oneRead.ts#pointerRead
- trainworld/app/src/workers/protocolEdits.ts#EditOp#sameOp
- trainworld/app/src/i18n/context.json
- trainworld/app/src/i18n/messages/en.json
- trainworld/docs/architecture.md
- trainworld/docs/ui-building.md
- trainworld/docs/code-map.md
- trainworld/changelog/next.json

(and the other language files, as `docs/text-style.md` says)

## Checks

- `t6910_via_path_is_the_click` grows a table on `detour_line()`: a free waypoint, one from a row, one out, a stop after a row, an exact stop out. For each: the hover's rows are the line's rows after the click, and the hover leaves the game as it was. Its refused cases (tram track, busway) also give the hover's code, and a fifth waypoint in one gap gives 13. The piece no track joins gives third number 1, the reachable one -1.
- `t7163_stop_click_reports_new_reversal_tier`, on its own scene: Z added after B from B's row, hover and click both say a reversal at B. Then a waypoint on the branch to Z: hover and click say the same, whatever it is. If it makes no new reversal there, two tries at a place for it, then report the shape you need. No new test function.
- `agent_cargo.py test --full`, `agent_cargo.py wasm`, typecheck, gates.
- `edit-work.mjs <tree> --saves typical`, then `--saves big`: no edit step does over 1% more than master's in the same run. The `*-waypoint` steps do a little more for the reversal: name the figure.
- Count each new hover once on the big save's lines 35 and 227. **Limit:** no more than master's `via_path` in the middle of the same line, in the same run. Over it: that one hover goes back to words only, the rest lands, and the report gives the counts.
- One game run on the typical save, one picture for each of 1, 2, 3 and 5 above. Also: a fast click before the hover's answer is in; the pointer moved off clears the drawn route; an armed row, then Escape, leaves nothing drawn; a proposed crossover still highlights and drops.
- Changelog, one item: `tools/changelog.py add "pointing at a waypoint, or at a station or track after a stop row's add button, draws the route you would get" --area track --task T-7781`.

**Done:** the names under Deletes give no hits, and hover and click read their target from `aimAt` alone.
**Stop** if a hover and its click disagree anywhere: that is a fault in the sim's dry run, not something to word around.

VERDICT: simplest
