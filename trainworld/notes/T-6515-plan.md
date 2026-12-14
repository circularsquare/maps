# T-6515 plan: a broken line shows where its track is missing

Landing 1 of 3 of `notes/loose-ends-design-2026-12-14.md` (option 2 picked; this is rule A and the shared mark). Read from
master 887636d6f; nothing was run. Revised 12-14 with Anita's answers (the last at 11:47: the flat junction marker's size and style, gone where stations go, click to dismiss) and `notes/T-6515-check.md`. Sim paths are under `sim/src/track/`. T-6516 and T-6517 add reasons to the list made here.

## Simplest model and invariant
**Invariant: the mark is the answer to one question, "where does this line's route fail?", asked of the track as it is now, and
it is never stored.** The sim answers with a list of places; the mark, the line panel and the Issues list
all read that one list.

- **One sim call**, `route_faults(lines, stations)`, two lists of one length, rows of 9: `[line, reason, from, to, metres, lon a, lat a, lon b, lat b]`.
  Reason 1 is a gap. `stations[k]` is the refused stop of `lines[k]`, or `u32::MAX` for the line as it stands (the sentinel `removal` already uses).
  At most one row a line now. A later reason with a single place sends a = b, so the two rings fall on each other and no new shape is needed.
- **One order of stops for both cases.** The line as it stands: its stored runs. A refused stop: the runs of the first order a
  click tries (`slot_orders(..)[0]`, filled by `autofill_in`). Both go through the same walk: the way out, then the way back,
  first neighbouring pair whose sides don't meet. So a broken line's own gap comes before the refused stop's.
- **One search of joined track.** Give each track a part number, filled in only where a stop needs it, by following joined track
  ends either way. Two stops meet when they share a part. The numbers are
  shared by every line in the query (one set for trains, one for trams), so ten broken lines cost about what one does.

Why nothing simpler works:
- Keeping `gap_between` and only changing its seeds still goes by piece, so track that is side by side at a joint counts as joined.
- Storing the gap on the line row would go stale: rows are rebuilt for lines an edit touches, and a gap moves when other track is drawn near it.

## Which of the two searches stays
- **`stop_gap` goes**, with `gap_between`, `Side` and `reach_from`'s second answer (only `gap.rs` read it).
- **`hop_reaches` stays as it is.** It answers another question: can a train get there (ways, and turning only where trains turn).
  Its `ways = false` mode can't be replaced by "joined at all": stops joined only through a reversal at a plain junction would then
  be refused as "One-way track runs the wrong way", which is false. T-6517 reads it through `first_blocked`.
- **The new owner of "is this track joined" is the part walk in `gap.rs`**, over the same joint rule as `joined_ends`.
- `reachable_from` stays by piece: it only colours the stop markers, on every stop click. A station it wrongly calls reachable is
  refused by the click itself, which now shows the mark too.

## Changes: sim
- **`net/conns.rs`**: new `joined_at(n)`, every pair of track ends node `n` joins (`node_ends` and `connector` once per node).
  `joined_ends` becomes its one-track view, same answers. The walk needs the per-node form: `joined_ends` redoes the node for each end.
- **`wasm/gap.rs`**: rewritten, for rail and tram lines.
  - **Stop's tracks**: a pinned stop with a platform at a by-track station gives `place_track`'s track, and none if that platform is
    gone (the pair is skipped: "set platform is gone" is T-6517's). Any other stop gives `one_way_station_tracks`.
  - **Walk**: skips `edge_barred` track; ignores ways; counts planned and disabled track (nothing to add: the joint rule reads every live piece).
  - **Not a gap, so no row**: the sides share a part; or a train line's sides meet once tram track is allowed; or the two sides hold
    different tracks of one piece (a missing crossover; T-6516 adds the close test that makes some of these gaps).
  - **Candidates**: each track end of either side that joins nothing. Ends of one piece at one joint are one place, at the middle
    of their drawn ends. If neither side has such an end (two separate closed loops), every track end of both sides is a candidate;
    the order of work below keeps that cheap, so master's `MAX_POINTS` thinning isn't needed. The other point is the nearest on the other side's drawn track: project onto the piece's centre line, then
    take that side's nearest track there (`Rail::point`).
  - **Score**: metres missing plus half the extra distance, which is stop to a, plus the gap, plus b to stop, minus
    stop to stop, straight lines, never below 0. **One scale per pair**: compare in plane metres divided by `k_at` at the first stop, for every
    term and for the bound below (with a scale per point the bound could skip the winner). Only the `metres` sent uses `k_at` at the gap.
    Within 1 m: less extra distance, then the lower node number.
  - **Order of work**: take ends by the least score they could have (half of: stop to end, plus end to other stop, minus stop to stop)
    and stop once that passes the best by more than 1 m. Keep today's skip of pieces too far away to win.
  - `from` and `to` are the stops' `serves`, the stations the player sees listed. Bus and ferry lines answer with no rows.
- **`wasm/lines.rs`**: `one_way_station_tracks` becomes `pub(super)`. Nothing else in that file.
- **`wasm/route_search.rs`**: `reach_from` folds into `reachable_from`.
- **`sim/src/bin/edit_fuzz.rs`**: its `stop_gap` call becomes `route_faults`.

## Changes: app
- **`workers/protocolEdits.ts`, `clockQueries.ts`, `clockClient.ts`**: query `stopGap` becomes `routeFaults { lines, stations }`, still in `STOP_READS`.
- **`game/routeFaults.ts`** (new), the one owner in the app:
  - `markedLine`: **the line whose stops are being edited, else the selected line, else none with the Select tool on; any other tool with
    no line in hand leaves it as it was.** That one rule is what keeps the mark up while track is drawn. Picking a build tool deselects the line
    (`pickTool`, `closeNetworkView`), and changing from one build tool to another passes through Select for a moment, so the rule is read once
    the switch is over (a microtask), not inside it.
  - `refusedStop`: line and station of the last refused stop click, or null; dropped when `markedLine` is another line or none, and at the next stop click.
  - `routeFaults`: the rows by line. An effect asks in one query about `markedLine` if it is broken or has a refused stop, and about every broken line while
    the Issues list is open; again on each new `world.version`. It drops an answer to an older ask. Old rows stay until the new ones come, so nothing flickers.
  - `dismissed`: the gaps the player clicked away, a set in memory keyed by the gap's two points (rounded to about 0.1 m, either order). No line in the key, so
    the place stays unmarked for every line across it. When the track there changes, its ends move and the key no longer matches. Emptied when another game loads.
    `showFault(fault)`, behind "Show where" and the Issues list's click, takes the gap out of the set and moves the map.
  - `faultText(fault)`: "No route between {from} and {to}", for the panel and the list.
- **`map/gapFlash.ts` becomes `map/routeMarks.ts`** (`RouteMarks`, made in `main.ts` beside `ReversalMarks`): draws `markedLine`'s first row unless it is
  dismissed. The 5 s timer and fade go. See "How the mark looks" and "Clicks". The text is no longer always up: it is the mark's hover tag.
- **`map/stopMarkers.ts`**: loses `gap`, `gapAsked`, `showGap` and the `twGap` debug value. `activate` clears `refusedStop`, and
  sets it for a "cut" station in place of `showGap`.
- **`map/lineTool.ts` `toggle`**: a refused add with no crossover offer sets `refusedStop` for its station. This is the case that shows
  nothing today: a line with stops on both sides of the gap. `lineClick`: see "Clicks".
- **`ui/locate.ts`**: the body of `locateNodes` becomes `locatePoints(points, closest, furthest?)`, used by `locateNodes`, `showFault` and a
  refused stop whose mark is off screen (that one never zooms in closer than the player was, as today). For a mark, `furthest` is `STATIONS_ZOOM`: fitting a gap of
  about 100 km or more would zoom out past where marks show, so there the map centers on the gap's first end at that zoom.
- **`ui/inspector/LineInspector.tsx`**: where the broken alert is made (`BROKEN_TEXT`, `brokenReason`). With a row for this line the
  alert is `faultText`, whatever `brokenReason` says, with a "Show where" button (`btn text mini`) in it. With no row, today's text and no button.
- **`ui/TroubleList.tsx`**: a broken line with a row: the hover is `faultText` and today's "Try:" line, and the click selects the line and goes to the gap
  (`showFault`). With no row, both as today. Whether the list is open moves from the component to a signal in `game/ui.ts`, so the effect can read it;
  shut, the list asks for nothing.

## How the mark looks
**The flat junction marker's badge, in red with an empty middle**, one at each end of the gap. Nothing about the badge is written twice:
| | Built flat junction (`map/gradeMarks.ts`) | Gap mark | One source |
|---|---|---|---|
| Radius | `quietBadgeRadius`: 4.5 px up to zoom 12, 7.5 at 14, 9.5 from 15 | same | `stationGeometry.ts`, as the reversal signs already do |
| Inside, ring, opacity | casing color, 1 px ring, 85% | same | `shadeColours().casing`; `QUIET_ALPHA`, now exported |
| Ring color | the Elevation color of its level | `BAD_RED` | `game/palette.ts`; the red badges for a refused crossing and unusable one-way track use it |
| Sign inside | a fork | none | |
| Shown from | zoom 11 (9 while being drawn) | zoom 9 | `renderer.stationStyle.hidden`, set from `STATIONS_ZOOM` |

- **Zoom limits differ**: built junction markers go at zoom 11, stations at 9. The marks use the stations' limit, as Anita asked; the reversal signs do the same. Stations don't fade, they go at once, and so do the marks.
- **Can it be taken for a flat junction?** In the same color, yes: at 9 px across a fork is hard to make out. The smallest difference that works at every size is the red ring. Junctions take the Elevation
  colors, whose nearest is the red-orange of level -3, so the empty middle is needed as well. The other red badges have an X or two arrows in them.
- **The dotted line stays**, thin: 1.5 px dots on a 3 px band (today 3.5 on 6). Without it two badges a few km apart don't read as one gap. It runs from ring to ring, never under a badge.
- **Short gaps**: when the two badges would overlap on screen, one badge at the middle and no dots, worked out at each draw.
- **Why not the junction markers' own drawing pass**: its marks are built in the worker with the network, it has no dotted line, and it lies under trains and demand bubbles.
  The marks keep today's small canvas, now at `z-index` 3: over the bubbles, under the stop markers and reversal signs.

## Clicks
The mark's canvas takes no pointer events, as today. The map's own click handlers ask `routeMarks.at(x, y)` (a ring, with a few px of room; the dotted line doesn't count,
since a long one would cross half the map), so it can't block a drag or anything drawn under it.
- **Select tool** (`selectAt` in `main.ts`, plain click): a station there wins, then the mark, then the rest. The click dismisses the gap and leaves the line selected.
- **Editing stops** (`lineClick`): only where a click hits no waypoint, crossover or station, in place of the "click a station" hint.
- **Every other tool, the track tool first**: never asked. A click on the loose end under a ring starts track as it does now.
- **Hover**, in the same two cases only: the text and "Click to dismiss", with the pointer cursor. The mark joins `hoverAbove.at`, so a bubble's tag doesn't show over it. Stations come first here too.
- **Not saved**: after a reload, or opening the game again, a dismissed mark is back when its line is selected. Saving it would need a save format change for something one click away.

## Readers, from a search
| What | Read at | Owner after |
|---|---|---|
| `stop_gap` (wasm) | clockQueries.ts:27; edit_fuzz.rs:374; gap_tests.rs:49, :54 | `route_faults` |
| `stopGap` query | stopMarkers.ts:1449; clockClient.ts:90; protocolEdits.ts:585 | `game/routeFaults.ts` |
| `gap_between` | gap.rs:103; gap_tests.rs:41 | gone |
| `reach_from` | gap.rs:16; route_search.rs:328 | `reachable_from` (lines.rs:839) |
| `reach_from_ends` | lines.rs:855; route_search.rs:345 | unchanged |
| `joined_ends` | spread/way.rs:105; ways.rs:312; conns_tests.rs:452, :1366-1367; oneway_tests.rs:504; trackflip_tests.rs:227 | `joined_at` underneath |
| `hop_reaches` | lines.rs:1165-1166; trackrec_tests.rs:49-53, :129 | unchanged |
| `one_way_station_tracks` | lines.rs:1272, :1283 | unchanged, plus gap.rs |
| `GapFlash` | stopMarkers.ts:40, :217, :270, :320, :1451 | `RouteMarks` |
| the Issues list's `open` | TroubleList.tsx, `Trouble` only | signal in `game/ui.ts` |
| `locateNodes` | clips.ts:47; Blueprint.tsx:442, :453, :480; SideSwitch.tsx:79, :86, :90 | unchanged outside |
| `brokenReason` | LineInspector.tsx:919; TroubleList.tsx:83; t5419-tallinn-invariants.mjs:86 | unchanged |

`stop_gap` and `stop_gaps` in `invariants.rs` are another check with the same name (I2). Leave them.

## Deletes
- `gap.rs`: `Side`, `gap_between`, `stop_gap`, `MAX_POINTS`. `route_search.rs`: `reach_from`.
- `gapFlash.ts`: `HOLD_MS`, `FADE_MS`, `tick`, `stopTimers`, the file's name. `stopMarkers.ts`: `showGap`, `gap`, `gapAsked`, `DEBUG` if nothing else reads it.
- The `stopGap` query.

## What the player will see
Select a line that has stopped because track is missing, and the map shows a dotted line with a ring at each end over the missing
stretch, each the size of a flat junction marker, in red with nothing inside. Pointing at a ring says "These tracks don't connect", or "No track here for 1.2 km" when it is over 50 m. The line panel says "No route between A and B"
with a "Show where" button that moves the map there. The Issues list names the same two stations when you point at the line, and a click there selects the
line and goes to the gap. While adding stops, a click on a station the line can't get to shows the same mark, and it now also works when the line has
stops on both sides of the gap.

**The mark stays while you draw the missing track.** Picking the track tool, or any other tool, leaves it up even though the line is no longer selected.
It goes when the gap is joined (planned track counts), when you select or edit another line, or when you are back at the Select tool with no line selected:
leave the track tool, or click away from the line. After a refused stop it also goes at your next stop click.
Undoing the new track brings it back while the line is still the marked one.

**Clicking a ring dismisses it.** That gap stays unmarked, for every line, until the track there changes. The alert and the Issues list still report it, and "Show where"
or a click in the Issues list brings the mark back. It works with the Select tool and while editing stops; with the track tool a click there starts track. A station under the ring gets the
click first. Reloading the game also brings the mark back.

**It shows wherever stations show**, and goes at the same zoom they do (flat junction markers go sooner, two zoom levels closer in). Too close together to tell apart, the two rings become one. Demand bubbles no longer cover it.

If two places are broken, fixing the first shows the next. A line stopped for another reason (one-way track, no way to turn back, tram track, a missing
crossover) looks as it does today until T-6516 and T-6517.

Strings, for her at landing:
- new: "These tracks don't connect"; "No track here for {distance}"; "Show where"; "Click to dismiss" (this one is not on the design's list)
- line panel alert and Issues list hover: "Track this line ran on is gone" or "No route between these stops" -> "No route between {from} and {to}", when a gap is found

One raw changelog item, with the strings. Keys go in `en.json` and `context.json` only.

## Not asked for
Nothing that needs a yes. Her 12-14 answers (the mark stays while drawing; the Issues list goes to the gap; the flat junction marker's look; click to dismiss) are in the build. One look for her to check at landing: red with an empty middle, so it doesn't read as a junction.

## Edit time
ok. Nothing runs inside an edit or a preview, and nothing on hover. After an edit, at most one query, in the clock worker's queue: for the marked line if it is broken or
has a refused stop, plus the other broken lines only while the Issues list is open. Each joint is read at most once per query for trains and once for trams, however many lines are asked about.
**Stop rule:** in the one game run, on the real NYC save with a piece removed from a long line and the Issues list open, time `routeFaults` and `markerTiers`
(sent at every stop click) in the worker. If `routeFaults` is the slower, stop and report both.

## Derived state
None. Part numbers live for one query. The app keeps only the last answer and asks again on each world version; `markedLine`, `refusedStop` and `dismissed` are the player's choices, not saved.

## Production files
- Sim: `sim/src/track/wasm/gap.rs#*`, `sim/src/track/wasm/gap_tests.rs#*`, `sim/src/track/net/conns.rs#joined_at#joined_ends`,
  `sim/src/track/wasm/lines.rs#one_way_station_tracks`, `sim/src/track/wasm/route_search.rs#reach_from#reachable_from`, `sim/src/bin/edit_fuzz.rs#apply`
- App: `app/src/game/routeFaults.ts#*`, `app/src/map/routeMarks.ts#*`, `app/src/map/gapFlash.ts#*` (renamed), `app/src/map/gradeMarks.ts#QUIET_ALPHA`, `app/src/map/stopMarkers.ts#StopMarkers#activate#showGap`,
  `app/src/map/lineTool.ts#toggle#lineClick`, `app/src/main.ts#RouteMarks#selectAt`, `app/src/ui/locate.ts#locateNodes#locatePoints`, `app/src/ui/inspector/LineInspector.tsx#LineInspector`,
  `app/src/ui/TroubleList.tsx#itemsOf#Trouble`, `app/src/game/ui.ts#troubleOpen`,
  `app/src/workers/protocolEdits.ts#ToClock`, `app/src/workers/clockQueries.ts#QUERY_HANDLERS`, `app/src/workers/clockClient.ts#STOP_READS`,
  `app/src/i18n/messages/en.json`, `app/src/i18n/context.json`
- Docs: `docs/ui-building.md` (the "The gap" bullet under Stops, rewritten with rule A's numbers), `docs/ui-inspectors.md` (the broken line's alert), `docs/ui-panels.md` (Trouble list: the broken line's hover and click),
  `docs/code-map.md` (`gap.rs`, `gapFlash.ts`), `changelog/next.json`. No row in `docs/track-rules.md`: nothing about what track does changes.

## Tests and done command
Rust, in `gap_tests.rs`, from its own `route` and `station` helpers unless named. Each must show:
1. **Refused stop**: the three places the present test checks (line stops 500 m short, a branch not joined, a far stub) still come out, now with names and metres.
2. **Broken line**: stops on both sides of a removed piece. The row names the two stops either side and its points are the hole's ends. Master's `stop_gap` is empty here.
3. **Two holes**: the first in stop order is marked; with it filled, the second.
4. **By track**: at a converted joint (as `t4826_a_pair_decides_the_move` in `conns_tests.rs`; `chain` and `lay` are in `trackpaths_tests.rs`), both stops set to the track whose pair was taken out: marked at the joint, though the two pieces meet there.
5. **Two separate closed loops**: a stop on each gives a row, at the place they come nearest.
6. **Two lines in one query**: the same rows as asking for each alone.
7. **No row**: one-way track against the line; a train line joined only over tram track; a missing crossover on `four_track()`; planned track joining the stops.

- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (not `--full`: no route or capacity changes)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `npm run check --prefix trainworld/app`
- One game run through `checks/play.mjs` on the real NYC save, demand bubbles on: remove a piece between two stops; click the line in the Issues list; click a ring (mark gone, line still
  selected, alert still there); "Show where" (back); pick the track tool (still up), start track at the ringed end and draw across the gap (gone); undo (back); leave the tool (gone); then in stop
  editing click a station past the gap. Three screenshots: close in with a flat junction marker in view, just above the zoom where stations disappear, just below it (no mark). The two timings.
- `node trainworld/checks/i18n.mjs`, then `node trainworld/checks/gates.mjs --change feature`

## Trees in flight (diff --stat only, against each merge base, 12-14)
| Tree | Same production files | Risk |
|---|---|---|
| t6362 | `wasm/lines.rs` (8 lines); `en.json`, `context.json`; `changelog/next.json` | small |
| t6480 | none | none |
| t6316 | `protocolEdits.ts` (6); `game/ui.ts` (13); `docs/ui-inspectors.md` (2); `en.json`, `context.json`; `docs/ui-building.md`; `changelog/next.json` | small |
| t6511 | `clockClient.ts` (15) | small |
| t6462 | `wasm/lines.rs` (140); `LineInspector.tsx` (2); `changelog/next.json` | small: this plan changes one word in `lines.rs` |

No need to wait for any. The stat doesn't show which functions they touch. t5900, an older tree, also has `lines.rs`, `main.ts`, `clockClient.ts`, `game/ui.ts`, the message files and three of the docs open.

## Builder and estimate
**Two runs in one tree, one landing**: Neon for the sim part, then Astra for the app part. The two meet only in the row of 9 numbers above,
so little is lost between them, and it keeps her 12-13 split (sim to Neon, app to Astra). Neon stops at green Rust tests and a built WASM; the app typecheck fails
until Astra's part, so it is Astra's to run. One run by Neon is the fallback if a second start costs more than it saves.

**About 80 min**: sim 45, app 35 (was 75: the dismissing click and its hover are new; the far-zoom work is gone). Finished runs in `agent-tokens.jsonl`: median 28 min for "Trip figures, sim", 15 for "App logic"; T-6305 (207 lines, app) took 15.
The sim part is above its median for the new geometry and seven tests, the app part for three places that read the rows. The design guessed 45.

## The check's fixes (`notes/T-6515-check.md`), each read against the code
- **Two closed loops with no loose end**: right (`Side::ends` falls back to nodes). Taken, without the thinning.
- **One scale in the score and its bound**: right (`k_at` changes with latitude). Taken.
- **Clear `refusedStop` on leaving stop editing**: rejected. It is right that today's mark is cleared there (`stopMarkers.ts`), but the player has to leave stop editing to
  draw the missing track, so the mark would go just when Anita wants it up. `markedLine`'s rule ends it instead.

VERDICT: simplest
