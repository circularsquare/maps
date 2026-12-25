# One model for stops and waypoints: plan

Asked by Anita 2026-12-24: "theres probably more we could do to make waypoints consistent with stops so that we stop having to implement things twice". Read-only study: nothing was built or run. Line counts and hours are estimates from reading.
No landing adds a refusal or makes a GOALS.md goal less true. Rule rows added, reworded or removed: 0.
**Corrected the same day (notes/T-7782-plan.md):** storing waypoints inside `RunStop` (section 3, landing 3) does not end simpler. T-7782 instead keeps the list and names each waypoint's stop in its own run: 125 out, 70 in, no save change, after T-7727 B and the next update. T-7781 and T-7783 need only T-7727 B. Whole set: about 525 out and 315 in, about 6.5 h, not the totals in section 5. Where the text below differs, T-7782-plan.md holds. Anita said yes to the last question: such waypoints come off.
**Invariant:** a line is two runs of places in order; a place is a station or a spot on a track, and one path picks, prices, previews, commits, offers, undoes and saves a place.

## Where it stands
The route search already treats both as one list (`net/cycle.rs` `append_layers`, `Layer::Stop` and `Layer::Via`; `runs.rs` `serve_walk`). What is split is everything around it.
Root of most drift: a stop is stored in its run. A waypoint is stored beside the runs, as an index into a derived row list plus a pair of neighbours (`Via.hop_idx`, `Via.hop`), so it must be found again after every change, and each place that changes stops has to remember to do that.

## 1. Where the two are separate
"Out" is production lines that could go, before counting what replaces them; the landing is in brackets.

| What | Stop code | Waypoint code | Differs for a player? | Out |
|---|---|---|---|---|
| Pick and price a place | `platforms.rs` `price_slots`, `choose_slots`; `stop_places.rs` `add_stop_with` | `wasm/vias.rs` `via_slot`, `ViaSlot`, `route_via_cand` | Yes: stops build a crossover that saves time, waypoints don't; waypoint hover up to 47 s (T-7777) | 170 (1) |
| Commit | `commit_order`, `finish_line_edit` | `put_line_via`, `drop_line_via` | Yes: the T-7727 table, rows 1-3, 14, 15 | 50 (1) |
| Offer to add crossovers | `crossovers.rs` `PendingLineEdit::Line` | `Via`, `Detour`, two copies of finding the waypoint again | Possible: the stop offer has no such step, so it may lose a waypoint on a piece it splits (read, not reproduced) | 45 (1, 3) |
| Which hop it is in | position in `runs` | `vias.rs` `hop_vias`, `fwd_span`, `rehop_vias`, `set_via_runs`, `via_in_run`, `rows_at`, `vias_now` | Yes: T-5175, T-6040, T-6488 | 180 (3) |
| Add after row X | `add_exact_stop_after` | `run_hop_cands`, `split_via_hop` | No, same result by two routes | 60 (3) |
| Which run serves a one-way station | `runs.rs` `autofill_in` split search | ignores waypoints (`plain_cycle` with an empty list) | Possible: may pick the run a waypoint makes worse | 0 (3) |
| Switch a loop to one way | return-only stops taken out | refused if the waypoint only fits the return | Yes, settled 12-24 | 10 (later) |
| Track edits, side switch | `remap.rs` `stop()` | `remap.rs` `via()`, `rekeyed_via`, `gone_ops` | No (E5 is meant) | 20 (3) |
| Save blocks | `LRS1` | `LRW1` out, `LRW2` back, each finding the hop again | No | 60 (3) |
| Hover | `stopMarkers.ts` `hover`, `lineToolAhead.ts` `hoverStop` | `hoverVia`, `placeVias`, `viaAt` | Yes: over a waypoint there are words but no route | 40 (2) |
| Armed row button | returns with no route | returns with no route | Same gap in both (T-7727 table row 16 says only waypoints) | 0 (2) |
| Why it won't go in | known before the click | after the click | Yes | 20 (2) |
| Route right at the click | `lineGuess` | none | Yes: the line waits for the sim | 10 (2) |
| Will trains newly reverse | shown on hover and click | `via_path` always answers "unknown" | Yes | 5 (2) |
| Send the edit | `lineTool.ts`: six wrappers of about 16 lines each, two for stops | four of the six | Plain stop clicks go at once, the rest queue | 50 (2) |
| Row in the line's view | `ExactStops.tsx`, `LineInspector.tsx` stop rows | `WaypointRow`, `waypointRows` | Small: no platform chip (meant) | 20 (4) |
| Protocol | `addExactStopAfter`, `dropExactStop` | `lineVia`, `dropVia`, `moveVia`, own refusal text and sound check | No | 90 (4) |
| Undo | one step, line record | one step, line record | No, already shared | 0 |

## 2. History
32 lines of ARCHIVE.md mention waypoints. About 22 are rail waypoint tasks since 11-30, and about 17 of those came from the two drifting apart (judged from titles and notes, not diagnosed again): T-4984, 5158, 5175, 5203, 5209, 5237, 5877, 6022, 6025, 6040, 6488, 6553, 7447, 7727, 7735, 7744, 7777. The five clearest:
- T-7727: a stop builds a crossover that saves time; a waypoint in the same spot doesn't.
- T-7447: a stop near a dead end went in, a waypoint there was refused.
- T-5203, T-6022: a waypoint vanished with the success sound, where a stop leaves the line visibly broken.
- T-5175, T-6040, T-6488: three fixes to how a waypoint knows its place and direction. A stop always knew.
- T-7735, T-7777: stops skip places that can't win (T-7618); waypoints priced them all.

## 3. The general fix
**Chosen: a waypoint is held by the stop it follows.** `RunStop` gains a list of track spots (piece, track key, tenth of a metre). It can pass 4 when hops merge, so a stop is no longer a plain copied value; the compiler then points at every place that copies one, which is where a waypoint could be doubled. The last stop of a run holds none. Moving, removing or reordering a stop carries its waypoints, and code that only cares about stops doesn't change.
**Not chosen: a waypoint as an ordinary entry in the stop list with "doesn't stop".** Purer, but about 890 lines in about 70 files read that list (a grep count, on the high side). Each would have to skip waypoints, and every platform, timetable and save index would shift.

One carry step, in `autofill_in`, `remove_at` and `drop_stops_where`, replaces all the finding again:
- A removed stop hands its waypoints to the stop before it. If that makes more than 4 in a hop, all stay: the limit is only checked when a waypoint is added.
- A stop put into a hop splits its waypoints: by the asked slot when added from a row (D4), else by nearest, today's distance rule.
- A run that turns around shifts its waypoints by one stop. One that then runs the wrong way for its track moves to the other run (R52).
- `share_ends`, `pin_with_twin`, `reclose_exact_loop` and the return lap copy stops: a copy never takes the waypoints.

**What stays different, as data on the place:**

| | Station | Waypoint |
|---|---|---|
| Where | station, side, platform | piece, track, metre (may be mid-piece) |
| Trains stop, riders board | yes | no |
| Runs | both, or one | always one (R25) |
| Game may reorder it | on open normal lines (R77) | no |
| Limit when adding | none | 4 between two stops |
| Track deleted | stop stays, line shows broken | goes with its track (E5) |

**Rule rows kept word for word:** D4 "A free click picks the quickest slot and platform, but adding a stop after a waypoint keeps the requested order and splits the hop's waypoints there."; R53 "A free click picks the quickest round trip (run 0 wins ties), but a waypoint added from a waypoint row goes right after it in that hop."; also R25, R36, R52, R77, R103, D1, E5. Only their code and check cells change.

## 4. Landings
0. **T-7777, then T-7744**, as planned. Speed only. T-7777's floors carry into landing 1; its edit to `via_slot` goes with that function.
1. **T-7727 B**, as planned: one `price_slots` and `commit_order` for both. Leave out the extra field on `Slots` (settled 12-24: stops do the same as waypoints). It must keep T-7447's refusal 10 to 60 m from an end. About 220 out, 90 in, 100 min, Opus.
   T-7727 C (panel edits) is separate and unchanged, and keeps its own release deadline.
2. **App: one hover and click path** (new task). One target: station, track spot, or a waypoint already there. One queue helper. Fixes the five "Yes" rows marked (2) and the armed row button for both. About 120 out, 70 in, 75 min, Sonnet. Needs landing 1.
3. **Storage: a waypoint held by its stop** (new task). `Via.hop`, `hop_idx` and `run` go. One new save block is written; `LRW1`, `LRW2` and `vias_to_passing_run` remain as readers that convert on load. The one-way split search then sees waypoints. About 300 out, 190 in, 4 to 5 h, Opus, two runs: sim, then saves.
4. **Protocol and rows: add, drop, move a place** (new task). One row position shape in `game/ui.ts`. `toggleStop` stays for plain map clicks (T-4114). About 110 out, 50 in, 60 to 75 min, Sonnet.

Each can ship alone; stopping after 2 already removes most of what a player notices. Landing 3 is the one that stops new drift.
- T-7763 (delete tool): no conflict. After 3, a lost stop and a lost waypoint can be one kind of row.
- T-7681 (shorter way): its "did the player set something" test becomes one question to the runs after 3. Its trial edit should go through landing 1's path, so build it after 1.

## Deletes
1: `ViaSlot`, `via_slot`, `route_via_cand`, `PendingLineEdit::Via`, `viaWhy`. 2: five of six queue wrappers, `hoverVia`. 3: `hop_vias`, `fwd_span`, `rehop_vias`, `rows_at`, `run_hop_cands`, `split_via_hop`, most of `set_via_runs`, `via_in_run` and `vias_now`, both `LRW` writers. 4: `lineVia`, `dropVia`, `moveVia`, `addExactStopAfter`, `dropExactStop`.

## What the player will see
- 1: a waypoint builds the same time-saving crossovers a stop would, and its hover is as quick.
- 2: hovering a waypoint draws the line without it; the row buttons draw the route; a refusal gives its reason before the click; the route shows at once on the click; it says when trains will reverse.
- 3 and 4: nothing new, apart from fewer waypoints ending up in the wrong stretch.

## Not asked for
Row buttons drawing the route for stops too: the same gap, closed by the same code. A route preview while dragging a waypoint is left out: it costs one hover per track passed.

## Edit time, derived state
Edit time: 1 follows T-7727's own stop rule (no slower than a stop's hover). 3 drops a search for each waypoint's hop at every route search. 2 adds one hover pricing over a waypoint dot.
Derived state: none added. 3 turns the stored hop index into plain storage and removes the repair after each write.

## 5. Size, risk, and what not to merge
Total about 750 out and 400 in, 8 to 10 builder hours including T-7727 B. For scale, T-7618 took about 7 h for 915 lines in.
- **Old save takes another way or stops running** (3, the worst one). Check: load the held saves before and after, every line's route identical, then save and load again.
- **Waypoint in the wrong stretch** after a reorder, on a loop, or where a line calls at a station twice (3). Check: one table test running add, move, remove, reorder, one-way, undo and save for a station and a waypoint. It could replace several of the 18 tests in `vias_tests.rs`.
- **A shared end copies its waypoints to both runs** (3). The same table test, with a balloon and an open two-way line.
- **Code comparing stops** (`old.contains(s)`, the hover memo) sees a stop as changed when only its waypoint moved (3). Read each reader first.
- **Slower stop hovers** if a floor is lost (1). T-7727's stop rule covers it.

**Would not merge:** the stop list that timetables, capacity, boarding and fares read; platform picking (`plan_click`); Shift meaning one-way on a stop and waypoint on track; reordering for speed; bus and ferry route points, which sit on roads and water.

## For Anita
**Settled (Anita, 12-24: "yes ok to take off waypoints that work in other direction"):** when a loop is switched to one way, waypoints that only fit the other
direction come off the line, as stops do, and the switch goes through. Built with T-7781. What follows is how it stood before her answer.

A loop switched to one way is refused today when a waypoint only fits the other direction, while stops there are taken out. Suggested: let the switch through and show the line broken until the waypoint is moved, matching her 12-09 rule for set stops. It changes what `t6022_runs_once_moves_or_refuses_return_via` expects, so it is its own small task after 1.

VERDICT: simplest that ends the double work. Landing 1 alone is the simplest that fixes the worst difference.
