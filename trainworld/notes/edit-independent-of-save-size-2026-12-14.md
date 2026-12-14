# Edits independent of save size: final design (round 3, 2026-12-14, master efadc6b04)

Rounds 1 and 2 were Fable's. This round takes Carbon's last check (artifacts/trainworld/gemini/edit-scale-carbon2.md), each
claim read against master first, and adds the first timings. No code was changed or built. Paths are under trainworld/, and sim
paths under trainworld/sim/src/track/ where they start with net/, world/, wasm/ or service/.
Plans: landing 1 in notes/edit-speed-L1-plan.md, the guard in notes/edit-speed-guard-plan.md.

## 1. Measured (new)
The simulation build on 8800 (f2c471673) run in Node, one core, with 13 of 14 cores claimed by other jobs, so read the ratios before
the milliseconds. Medians of 7. "Open ground" is a 1.5 km blueprint double 30 km away from everything. No browser, worker or page time.

| Save | Pieces, stations, lines | Hover | Click in the simulation | Money and flags brought up to date | The 8 track tables, one read | Undo |
|---|---|---|---|---|---|---|
| NYC (converted) | 1,338 / 1,756 / 109 | 7 ms | 21 | 11 | 8 | 18 |
| boblovespi day 511 | 4,138 / 1,466 / 93 | 13 | 181 | 84 | 45 | 164 |
| Her Asia, day 568 | 7,741 / 2,698 / 242 | 18 | 222 | 133 | 71 | 207 |
| Her North America, day 640 | 7,914 / 2,810 / 221 | 21 | 407 (350 in two other runs) | 143 | 78 | 227 |

- The same click costs about 20 times more on her North America save than on NYC, and no line is noted as changed by it.
- A click reads the 8 tables twice (the map's patch, then the rows), so about 160 ms. `track_rows` is about three quarters of it and
  `platform_continues` most of the rest.
- **`lines_info()` takes under 0.1 ms on 221 lines.** Reading it by id gives a player nothing by itself.
- A branch off a built piece with 3 lines on it, North America: hover 83-106 ms, click 427-449 ms. On boblovespi 385-410 ms.
- Not measured: the worker's own rows and network work, the page, and how often she clicks on running track. The bench beside landing 1
  settles those.

## 2. The model
**One change set per edit, and two rules.**
1. After an edit is applied, every later step is given the ids the edit changed and reads those records only.
2. **Train work is done for a line only when something built that its trains read has changed.**

**How rule 2 is decided: compare whole records, name only what is planned.** No signature function listing fields.
- Every stored record is written by one setter (`net/edit.rs#set_edge`, `#set_node`, `#set_line`, `net/stations.rs#set_station`,
  `#set_station_spread`, `net/conns.rs#set_conns`), which holds the old record and the new one. The record types already derive `PartialEq`.
- The setter compares the two as trains see them: an unbuilt record is nothing, and a built one is itself with its planned parts
  blanked: planned tracks, the bundle, the build day, the off switch, `thru`, and the ids of track ends. Different: the id goes on the touch record's new
  built list. The same: it doesn't.
- What trains read at a joint is already compared before and after in `net/derive.rs#derive_with` (`ends_seen`, `same_end`), as are a piece's shape and
  run time (`refit`) and its ways (`derive_ways`). Those compares count built ends only, and the order of built ends among themselves.
- So a new field on a piece, station or line counts by itself the day it is added. **The only list is of what is ignored, and leaving something off
  it costs time, never a train in the wrong place.** The guard finds the lost time.
- **Proof in every sim test:** where an edit skipped train work, the running lines are built afresh and compared
  (`service/build.rs#laid_afresh` exists), and the capacity against one built from nothing. `same_build` gets its fields by taking the struct apart with no
  `..`, as `Touch::is_empty` does, so a new field fails to compile until someone decides.

**The built list is only the starting point.** With anything on it, what runs today runs: capacity around it, `sharing_closure`, settle,
placing, timing, and bus lines through `bus::lines_touched`. Nothing about sharing, crossings, busways or turnbacks past the last stop is worked
out in a new way. Only records with no built change are kept out of it. A crossing starts it when both its pieces are built, a joint when its built ends
changed, a busway when a built one changed.

**Case by case**
| Edit | What happens |
|---|---|
| Track in open ground, or on from a built end | no built record changed, no train work |
| Branch off built track | today it splits the built piece, so that piece and its lines are on the list: right, and slow. Landings 9 and 10 stop the split |
| Unbuilt station on or beside built track | it cuts the piece and can push built rails aside, so it is on the list: right, and slow. Landing 11 |
| Unbuilt track across built track | no train work; mark and price only |
| Planned lines rerouted, mended or broken | their own rows and length are worked out. They never ran, so nothing else is |
| A running line moved onto a drawn crossover (`Why::Bridged`), or an exact stop that opens a built track the other way (`TrackRec::opened`) | the edit really changes a built record or a running line. The compare sees it and the work runs as today |
| An old save's station on a loose end (`wasm/draw.rs#end_station_shift`) | it moves built track, so the work runs as today |

The last two rows are today's built pieces changed by unbuilt edits. The compare needs no case for them. Whether a blueprint should
move a running line at all is R56's business: T-6522's plan covers only where trains stand at a line's end, not `Why::Bridged`.

**Owed train work stays as it is.** Track drawn goes through the way stations and deletes already take (`wasm/edits.rs#run_answered`,
`world/history.rs#commit_local`): applied and checked, one undo entry. If an earlier edit still owes train work, the click joins it
(`Owed.later`), so the undo count stays right and the click doesn't wait. If nothing is owed and no built record changed, nothing becomes owed.
Every path that still uses `TrackApi::commit` finishes owed work first, as today.

**A broken line mends at the edit that repairs it, as today.** A failed route search gives the same answer until something it looked at changes. So
each broken line keeps the joints and pieces its last failed search reached (both `HopBounds` and the search itself), and its stops'
complexes. An edit that adds track retries the broken lines that reached a joint or piece it touched, in the same edit. A search
that stopped at its step limit is retried at every edit that adds track. Test twin: all broken lines retried after each edit in `edit_fuzz`, with the same
result. This isn't free: a blueprint joined to a network retries the broken lines of that network, at most the ones retried today.

**Planned cuts (landings 9 and 10).** An unbuilt branch in the middle of a built piece is stored at the piece, the distance along it, and the host
track each branch end joins. The piece stays whole for trains.
- Trains keep the parts between built cuts. Planned lines and drawing get parts between all cuts. Each has its own part numbers.
- The joint's moves, its price, the flyover switch, the unusable badge and the branch's end curve are worked out from the stored pairing, since such a
  joint has no piece ends of its own. Construct makes the real split and renumbers the planned lines that stay planned.
- **Selection stays by part.** Clicking, deleting, speed limits and added tracks already work on the part between two stations of one piece and
  cut it out in the same edit (T-4518: `wasm/rebuild.rs` and `wasm/links.rs`, the callers of `part_nodes` and `windows`). A
  planned cut is one more end of a part. So nothing changes for the player, and there is no question for her.
- Every other place that splits a built piece keeps doing so until landing 10: a crossover, a tail that merges, a flyover, the parting split in
  route.rs, `unjoin_near`. Each split is a built change, so it is right and only slow.

**Why not simpler**
- Keep the split and rename the pieces in every store: the cost grows with the lines on the trunk, and each store missed is a bug.
- Never retry broken lines until Construct: she would see a repaired line stay red.
- A faster whole pass: 20 times the work needs 20 times the speed, and the next save is bigger.

## 3. Carbon's claims
Taken after reading the code: the whole-save work in kept.rs (every faced station, every line's money and the running costs at each edit;
now measured) and `stamped_kept`; `pay_owed`; the incomplete signature (by removing the signature); the starting-point-only rule; other split sites; planned cuts
before landing 11; route_faults not an index; the guard's holes and false alarms; `edge_bundles`, `spreads`, neighbours;
T-6551 and T-6552 touching the same files; arrays in the state kept until the page stops looping them.
Changed:
- **"Complete sig.rs with these fields":** not taken. A list of about 30 fields is what must be avoided. Section 2 replaces it.
- **Five fields into `line_stamp`:** not as a list. The stamp takes the line's whole `lines_info` row, whatever is in it (landing 6).
- **`lines_info` in landing 1:** moved to landing 6, since it measures under 0.1 ms.
- **Neighbours through `touched_list`:** no. That list also decides what the click sends to the page, so it would grow every patch. The derive names the
  pieces in a set of its own (landing 1).
- **Stop D5 and `end_station_shift` from touching built track:** not needed for speed or safety, since the compare sees them.
- **Delayed mending and whole-piece selection:** neither happens (section 2).
- **At least 20 of each table in the fixture:** taken, and the 16-run floor with 10% goes for a rule with three sizes (guard plan).
Not checked: `stub_at`, `loop_reach`, the Chromium cost figures.

## 4. Landings
T-6551 (its plan takes in T-6552) goes first among track work, and T-6501 lands today. 4 waits for both, and so do 5, 7 and 9 to 11 behind it.
Beside landing 1: the bench on her North America save with clicks on and off built track (Sonnet, 40 min, no code).

| # | Landing | What she would feel | Min, builder | Files | Waits on |
|---|---|---|---|---|---|
| 1 | Track tables read by piece | North America: about 160 ms off each edit, half before the map's patch goes | 85, Astra | wasm/snapshot.rs#track_rows#loose_track_ends#own_way_pieces#set_way_tracks#platform_continues#planned_tracks, wasm/crossings.rs#edge_bundles, wasm/across.rs#spreads, wasm/touched.rs#take_track_changes, net/derive.rs#derive_with, net/store.rs#set_bundle_of, app/src/workers/stateRowsParts.ts#trackSets, stateRows.ts#edges#touchedRows | nothing |
| 2 | Money and flags updated only for what changed | about 140 ms more off each edit there | 110, Neon, Opus review | wasm/kept.rs#refresh#lines_moved#platforms_noted#meta#extras#shares_named#take_limits, wasm/snapshot.rs#stamped_kept | nothing; not beside 1 (snapshot.rs) |
| 3 | The guard: the same edit at one, two and four New Yorks | nothing; it lists what is left, worst first | 120, Neon | see its plan | nothing |
| 4 | Blueprint track clicks do no train work | most of the 350-400 ms click in open ground, across built track or off a built end | 110, Neon | net/edit.rs#set_edge#set_node#set_line, net/stations.rs#set_station#set_station_spread, net/derive.rs#derive_with, wasm/draw.rs#add_route, wasm/edits.rs#run_answered, world/history.rs#commit_local#lines_touched_with, service/build.rs#same_build | T-6501, T-6551, T-6522 |
| 5 | Undo and redo of blueprints do no train work | undo as fast as the click | 70, Neon | world/history.rs#step#restore#commit_recorded#note_run_undo, wasm/edits.rs#settle | 4 |
| 6 | Panels' rows built from the changed records | panels follow the click sooner; `lines_info` by id is here | 110, Astra | app/src/workers/stateRows.ts#begin#lines#putBusTail, clockPatchLines.ts#movedPaths, clockMain.ts#buildState, clockDemand.ts#stationsKey, clockMoney.ts#regionLines#settle, wasm/touched.rs#line_stamp, wasm/snapshot.rs#lines_info | 1, 2, T-6462, T-6201 |
| 7 | Hover and apply work only on touched track | the ghost keeps up on big saves (helps T-6479); clicks drop again | 120, Neon | net/derive.rs#derive_with#maybe_compact, stubturn.rs#compile_stub_turns, net/spread.rs#spread_all, world/impact.rs#capture#affected_lines, net/costs.rs#partial_cost, net/cycle.rs#route_cycle_search, net/store.rs#busway_key#busway_planned, bus.rs#lines_touched | 4 |
| 8 | The map and the page redraw from the change set | the built look right after the click, no hitch with lists open | 120, Astra | app/src/map/network.ts#networkSteps, networkLines.ts, ribbonSlots.ts, app/src/workers/clockPost.ts, clockSnapshot.ts#toWorld, clockClient.ts, app/src/game/world.ts | 6, T-6515's app half |
| 9 | An unbuilt branch no longer splits built track | branching off a running line is as fast as open ground | 120, Neon, after a 60 min read-only Opus plan | wasm/draw.rs#resolve, derived.rs#recut#derive_parts#part_nodes, compile.rs#compile_node, net/cycle.rs#cycle_starts, net/costs.rs#priced_ends, wasm/rebuild.rs, wasm/links.rs | 4, 7, T-6476, T-6544 |
| 10 | Crossovers, flyovers and merges the same way | the same for those tools | 110, Neon | wasm/crossovers.rs#plan_crossover_ex#plan_manual_crossover, wasm/flyover.rs#plan_flyover, wasm/route.rs#drawn_tail_merge, wasm/stations.rs#unjoin_near | 9 |
| 11 | An unbuilt station leaves built rails alone | a station on a busy trunk is as fast as on empty track | 110, Neon | derived.rs#recut, net/stations.rs#anchor_at, net/spread.rs, wasm/across.rs#spreads, Construct's ops in wasm/links.rs | her answer, 9 |
| 12 | Construct, New line, Delete line use the change set; the guard's list is empty | Construct answers at the click, trains follow | 120, Neon then Astra | wasm/lines.rs, wasm/links.rs, app/src/workers/clock.worker.ts | 8, T-6543 |

About 21 hours of one agent with the two side jobs. By relief, 4 is the biggest: 1 and 2 are first because nothing blocks them. If 12 is over 120 minutes when planned, split it by
tool. Landing 8 is two if its plan finds the page needs its own.
After landing 4, what a blueprint click still costs in the simulation is the apply itself; a profile of the North America click put about half of the 360 ms in one call
that I take to be the apply (names are stripped from that build). Landing 7 is that half.
**Order is safe at each step:** 1, 2, 6 and 8 change how things are read, with a whole read beside each as the check. 4 leaves anything it isn't sure of on today's path. 9 before 11,
because planned lines reach an unbuilt station on built track only through the piece's cuts. Until 8, the state keeps its full `edges`, `nodes` and `lines` arrays, patched by id.

**Replaces:** T-4451 (12), T-6321 (1 and 6), T-4442's and T-4153's leftover runs, T-6275's bench. **Helps:** T-6479. **Stay:** T-6462, T-6345, T-5506, T-5873, T-3550.

## 5. What stays tied to the save's size
- **Autosave** writes everything at a quiet moment after edits. A click during it waits for the copy: 3-20 ms on Asia, 74-99 now and then (T-4267).
- **Built edits on shared track**: every line that shares the track is worked out again, after the answer. About 150 of 242 on Asia's trunk.
- **Calculating trips** after a built edit. Never for a blueprint.
- **Loading, a far pan, an edit over 2,000 records, a change of periods.** Whole by nature.
- **Broken lines** of the network a blueprint joins are tried again. 20 of 221 on her North America save.
- **Open lists** (Lines, Stations) compare their rows, microseconds each.
- **Memory clean-up in the browser** can land on a click (106 ms seen on NYC, T-4139).

## 6. Unsure
1. Planned cuts: whether planned parts beside trains' parts stay contained. Landing 9's plan. If not: keep the split there and pay for the lines on that piece.
2. The size of what a failed search reached, on a big connected network. If it is too big to keep, keep the network part number instead and retry on any edit to that part.
3. `refresh_line_views` was made whole on purpose. Landing 7 checks with the views compared against a whole refresh in edit_fuzz.
4. How much of the wait she sees is outside the simulation. The bench.

VERDICT: simplest, with landing 9 unproven until its plan and landing 11 waiting for her answer.
