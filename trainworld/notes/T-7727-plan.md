# T-7727 plan: waypoints build crossovers the way stops do

**At the top**
- Three landings, one worker run each: A, B, C. B alone would make waypoint hovers slower, so A comes first. C also covers what T-7618 already
  put on master, so **C lands before the next release**.
- **T-7447 lands before B.** B makes a waypoint no train can reach stop the line. Today the search wrongly finds no way at some spots trains do reach, so
  without T-7447 a good click there would stop a running line (section 3a).
- Anita's answers of 12-24 used here: a waypoint out of reach goes in and the line shows as broken, as for a stop. Any edit made in Edit stops may
  build a time-saving crossover, with its price shown once planned. An edit from a panel builds only needed ones.
- Rule rows: 0 added, 0 reworded, R111 removed. D1 says "only where", so panels building fewer doesn't break it. The panel limit is written in
  `docs/track-and-service.md`, "Crossover offers".
- Goals: one refusal goes, none is added. No goal gets further away.
- A waypoint drag asks the simulation nothing until release (`pressMove`). Only Shift held over track asks, one question at a time.
- T-7726 is on master (d661c603b). Rebase over T-7661 (`lines.rs`, `runs.rs`) if it lands first.

## 1. The model

**Invariant: an edit of a line is one or more whole candidate lines, priced by the one loop `price_slots` (existing track, or new
crossovers at D1's price) and committed by the one `commit_order`. No kind of edit chooses which crossovers may be laid.** Landing C adds one
condition for all edits alike: whether the line's stops are being edited.

- Today a waypoint has its own loop, `via_slot`. It prices crossovers only where no hop works on existing track, so a crossover
  that saves time is never seen. That is why T-7618 kept them out of its commit.
- Nothing simpler works. Changing only `UntilClosed` to `Lay` in `put_line_via` builds the crossover, but the hop is still picked
  without it: the wrong hop can win. Adding a crossover price to `via_slot` would be a second copy of `price_slots`.
- `MidRun` keeps its five values, but no line edit picks one any more: the edit path always uses `Lay`. `UntilClosed` stays for
  track edits (`relay_broken`) and loads (`mend.rs`); `LastTry`, `OwnTrack` and `Never` are for loads only. Both keep today's behaviour.

## 2. Landing A: the search's estimate counts waypoints (nothing a player sees changes)

- `build_aims` works out the least time left on a trip and passes over waypoints, so every hop a waypoint could go in gets
  the same estimate and every hop is searched. Let it count a waypoint as "the train passes one end of the waypoint's piece, turning
  free there". The new estimate is never below today's: take the larger of the two. Two shapes would make it too high, so:
  - A hop keeps today's estimate where one of its stops (or its stand-in station) stands on the waypoint's piece **or is the node at either end
    of it**. From there a train can enter the piece, pass the waypoint, reverse and come back without running to an end.
  - Waypoints next to each other in a hop on the **same piece** count once. Counting each would add a run between ends no train makes.
- `cycle_floor` then differs from hop to hop, and `price_slots` (landing B) skips the hops that can't win. It gives nothing for a loop (section 4).
- The estimate must never be above the real cost. The suite's `Bound::Check` mode already asserts this at every step of every search, so an unsound
  estimate fails it. If it does and the cause isn't found in two tries, stop and report the shape.
- `edit-steps.mjs`: three steps, each the hover (`via_path`) and click (`add_line_via`) of a waypoint on the line's own track, halfway along:
  `busy-waypoint` (the busiest line), `long-waypoint` (the line with most stops), `loop-waypoint` (the loop with most stops). Nothing counts this
  hover today. On the big save the last two are line 226 (117 stops) and line 272 (63), about 15 and 30 s a hover on master.
- Stop rule for A: `edit-work.mjs` against master in the same run. `busy-waypoint` and `long-waypoint` lower, `loop-waypoint` and every stop step no higher. Otherwise stop and report.

## 3. Landing B: one path for stops and waypoints

1. **`platforms.rs`**: `Slots` hands out whole candidate lines (runs and waypoints) instead of runs; `left_out` holds the same.
   `price_slots`, `choose_slots`, `choose_runs_in`, `choose_runs_where` and `beats_choice` follow. `one_way_slot` and `quickest_runs` pass
   the line with its runs swapped, as before.
   - Candidates with the same stops tie on their order in the list, so R53 holds: the old hop first for a move, then run 0, then run 1.
   - Two checks look at whether the edit leaves the runs' stops as they were (one helper): if so, `end_past_turn` is not asked, since it
     never was for waypoints and would be a new refusal; and a line that has a return lap keeps it (`keeps_back`, `had_back` today).
   - With equal floors, price the hop the waypoint adds least straight-line distance to first (`via_hop_added_m`). Loops have no floor, so
     this is what helps them. It changes the order of work, never the winner.
   - With Auto-build off, a stop's place that needs a crossover can win over one on existing track, and then the game asks. A waypoint today asks
     only where no hop works on existing track. It keeps that, through one field of `Slots` that only waypoints set: without it, a click that
     goes in today would become a question. The field goes if she says yes to the question already on her list ("Not asked for").
2. **`stop_places.rs`**: `add_stop_with`'s "try the next place when the best can't be built" becomes one function that takes the
   candidates and the commit. Stops and waypoints both call it. Without it a hop priced with a crossover that doesn't fit would refuse a
   click that goes in today. With no way at all both end in `finish_line_edit`, which saves the line unrouted (T-7726).
3. **`vias.rs`**: `via_slot` only lists the candidate lines (at most 4 waypoints a hop, the slot asked for, no run 1 on a one-lap loop).
   `put_line_via` commits with `commit_order`, not `commit_line_in`, so a waypoint never reorders stops. `drop_line_via` is
   `commit_order` with `Removal`: a running line's old path still passes every stop, so a route is found.
4. **`turn_end`**: `commit_order` no longer picks a `mid` for it, so D1 holds there too. It has one candidate, so there is nothing else to
   price. Its tag names the turn only, no time or price.
5. **`turns.rs`, `crossovers.rs`**: the `mid` parameter goes from `lay_edit`, `run_line_turnbacks_kind`, `run_line_turnbacks_core` and
   `commit_order_body`. `apply_offer_inner` follows.
6. **Offers, `crossovers.rs`**: `PendingLineEdit::Via` goes. `Line` carries the waypoints' map positions, as `Detour` does, and both
   use one helper to find a waypoint again after a crossover splits its piece. This also mends a fault found by reading, not seen in play: a stop's
   offer loses a waypoint whose piece it splits. `build_pending_line` splits one-way stations again only where the stops changed
   (`routing_base`'s test), so a waypoint edit moves no stop.
7. **`editTraits.ts`**: `moveVia` becomes `LINE_STOPS`, as `lineVia`, `dropVia` and `turnEnd` are, since a move can now leave planned crossovers to
   finish. `lineOneWay` gets `lineStops` too: a needed crossover it plans is left unpaid and unmentioned today.

**What becomes of the offer**
- Auto-build crossovers **on**: the edit builds what the line needs and what saves more than 20 s, without asking. One offer is left, for
  stops and waypoints alike: a crossover that makes the way at least 1.5 times shorter but saves 20 s or less. See "Not asked for".
- **Off**: still asks, as today: when the line can't reach the track without one, or when the way is 1.5 times longer or 2 minutes slower
  than with one. A waypoint click that goes in today still goes in (step 1, last point).

## 3a. A waypoint no train can reach (part of B, after T-7447)

- The waypoint goes in on the hop where it adds least distance (`via_hop_added_m`), through step 2's shared end. The line shows as broken, with the
  words a stop's broken line has. A move does the same. The hover still draws no route. One undo takes it back.
- With Auto-build off, a spot reachable over a new crossover still asks for it.
- A waypoint row's button on one-way track the wrong way stays refused, as a stop is (`docs/track-rules.md`, opening). It says the stop's words, "One-way
  track runs the wrong way between these stations."
- **"No route passes this track." goes**: `issues.viaRoute` in every language file and `context.json`, `ViaRoute` in `issues.ts`, `viaWhy` in `clockEdits.ts`,
  the fallback in `lineTool.ts#viaRefused`, and the sentence in `docs/ui-building.md`.
- That string has a second use: the stretch between two stops already holds 4 waypoints. That click must stay refused, so it needs its own words. New string
  for her review: `issues.viaFull`, "This stretch already has 4 waypoints."

**What T-7447 must do first.** I ran its scene on master's build: a dead end west of a station, one crossover beside the stop, 5 to 300 m from the end.

| Dead end's length past the crossover | Track trains leave on | The other track |
|---|---|---|
| over about 1,310 m | goes in | goes in |
| about 450 to 1,310 m | wrongly refused | goes in |
| under about 450 m | wrongly refused, up to the stretch trains already turn on | wrongly refused |

- A **stop** at such spots goes in and the line runs (dead ends of 1,500, 1,900 and 2,080 in the scene, Auto-build on and off). So trains can get there.
- **Likely cause, first column.** Running on to a track end and turning short of it in a shunt are stored as the same search state (`cycle.rs#passes_vias` says so).
  The cheaper short turn replaces the true way, and only the finished trip is checked, so nothing is left. A joint in the dead end makes the two different
  states, and then the click goes in (2 of 2). Not proven by a trace.
- **Second column under 450 m: cause unknown.** A joint does not help (4 tried). The limit is `THROAT_MAX_M`, 450 m from the crossover, where trains may run
  back against a track's direction. `stubs_use_single` is also checked only on the finished trip, so it may be the same fault.
- **The fix to try**: count a waypoint as passed at the step that reaches it, by where the shunt really turns, so the two states differ. Same for the second
  check if a trace shows it. It is a landing of its own because it changes the search for every line with waypoints.
- **Done for T-7447**: every cell above goes in and the line runs, or asks for a crossover with Auto-build off. Asserts go in
  `t7447_a_waypoint_near_a_dead_end_asks_for_a_crossover`.
- If T-7447 isn't fixed when B is ready, B lands without section 3a and the refusal stays. B alone does not remove these refusals.

**What the player will see from B.** With Auto-build on, adding, moving or removing a waypoint, or turning a line's end around a loop, builds a crossover partway
along the line when it saves more than 20 seconds on the round trip. The Shift hover draws the way the click builds. A waypoint on track the trains can't
reach goes in, and the line stops until it is moved or removed.

## 3b. Landing C: the crossover and its price are seen before it is paid for

Everything through `commit_order` builds time-saving crossovers on master since T-7618. What a player sees today with Auto-build on, from the code:
- **Before the click**: adding or removing a stop on the map, clicking a platform, and Shift hover for a waypoint draw the route over the new crossover, with
  no price. Shift click on a stop and loop or end changes show words only. Everything else shows nothing.
- **After it, in Edit stops**: the crossover is planned track, removable by a click, no price. It is paid on leaving, then "Built 1 crossover for $X".
- **From a panel, Edit stops closed** (remove, reorder or add stops, open a loop, remove a waypoint, pick a platform, make a line exact, end the line here): charged
  at once, told after. A loop's one-way switch leaves it planned, unpaid and unmentioned (B mends this).

So no edit shows a price first, and panel edits charge before the player has seen anything. C has two parts:
1. **A panel edit adds only what the line needs** (as before T-7618; her yes of 12-24). `edit` in `world.ts` already works out whether the line's stops are being edited. It sends
   that with the edit, `apply` sets it on `TrackApi`, and one function there answers "may crossovers that only save time be laid". `lay_edit` (`Lay` or
   `UntilClosed`) and the `auto_xo` of the pricing loop both ask that function, so price and build agree. It is part of `CommitKey`. Default yes, so
   existing tests stand. Needed crossovers are still built and charged as today. The plan check called this one click with two results. She was asked and chose it.
   Sentence for `docs/track-and-service.md`: "A crossover that only saves time is laid while the line's stops are being edited. An edit from a panel
   lays only one the line can't run without, since it is charged at once."
2. **In Edit stops, the price shows as soon as a crossover is planned.** `finalize_line_crossovers` already works out what is owed. That part becomes a read it shares. After
   an edit in Edit stops that changes what is owed, the notice says so. New string, shown to her with the question: `crossovers.planned`,
   "{count} crossovers planned, {price} when you finish" (one: "1 crossover planned, {price} when you finish").

## 4. Edit time

Counted on master's build (the one T-7618 landed in) with a scratch script, big save, 12 lines, waypoint on the line's own track.
About 1,000 M steps take 0.25 s.

| | steps, M |
|---|---|
| waypoint hover, middle line | about 1,300 (0.3 s) |
| waypoint hover, 117 stops (line 226, not a loop) | 74,000 (15-18 s); 39,000 on the other track |
| the same waypoint pinned to one hop | 2,900 |
| waypoint hover, loops: 51 stops / 63 / 21 / 15 | 285,000 (74 s) / 117,000 (30 s) / 2,300 / 900; on the other track 14,000 / 5,700 / 900 / 500 |
| stop hover on that 117-stop line | 10,800 |
| waypoint pinned to one hop, 6 lines | 200-930, against 900-6,070 with every hop priced |

- **What the new pricing adds**: a stop hover already does both searches. Turning Auto-build on adds 65% to it (8 lines together; 1.4 to 3.9 times
  a line). So B without A would make a waypoint hover about 1.65 times as dear: roughly 0.5 s for the middle line, 25-30 s for the
  117-stop line. This is an estimate from stops, not a count of the new code.
- **What pays for it**: most of a waypoint hover goes to hops that lose. A skips them, as stops skip places. How much is unmeasured. Pricing the
  best hop first is worth 6-57% on 6 lines (a move, which starts with its old hop on its run, against an add).
- **Loops are the slow case, today too.** (The 117-stop line is not one.) `cycle_floor` gives a loop nothing, so no hop is skipped and both searches run on every hop. With B the two big
  loops would cost about 1.65 times today: 470,000 M (about 2 minutes) and 190,000 M (50 s), before what A saves inside each search and
  what pricing the best hop first saves. Neither is measured on a loop.
- **A drag stays quick**: it only moves the dot. The release is one edit, about the cost of one hover.
- **Stop rule for B**: all three waypoint steps no higher than **master in the same run**, and no higher than master before A (A's saved run). No stop step
  higher than master in the same run. Otherwise stop and report the counts, and B does not land. If only `loop-waypoint` fails, say so: the next thing
  to design is a floor for loops.

## 5. Readers of what changes (grep, non-test; under `sim/src/track/wasm/` unless said)

| Thing | Owner after | Readers |
|---|---|---|
| `build_aims` | `net/aims.rs` | net/aims.rs:280, net/cycle.rs:824 |
| `Slots`, `choose_slots`, `choose_runs_in`, `choose_runs_where` | `platforms.rs` | platforms.rs:858,871,874,1026,1061 (and `choose_runs` at 1605,1711,1724); stop_places.rs:19,40; lines.rs:1134; order_table.rs:495,503 |
| `commit_order` | `platforms.rs` | platforms.rs:516,1226,1235; lines.rs:226,1164; new: vias.rs |
| `run_line_turnbacks_kind` (`mid`) | `crossovers.rs` | platforms.rs:1258,1424; vias.rs:87,126 |
| `lay_edit` (`mid`) | `turns.rs` | crossovers.rs:933,1538 |
| `PendingLineEdit` | `crossovers.rs` | crossovers.rs:1323,1337,1371,1427,1428; detour.rs:112; platforms.rs:1437; vias.rs:92,102 |
| `route_via_cand` | gone | crossovers.rs:1364; vias.rs:121,270 |
| `without_plats` | gone | net/cycle.rs:377; crossovers.rs:1431; vias.rs:211,328 |
| `TRAITS[..].lineStops` | `editTraits.ts` | app/src/game/world.ts:195,233; app/src/workers/clock.worker.ts:790,829; app/src/workers/clockWordLines.ts:16 |
| `ViaRoute`, `viaWhy` | gone | app/src/game/issues.ts:55; app/src/map/lineTool.ts:253; app/src/workers/clockEdits.ts:520,523,525; app/src/workers/protocolEdits.ts:254 (comment) |
| `with_detour_offer` | `crossovers.rs` | platforms.rs:1310,1424; vias.rs:87,126 |

Lines are master's on 12-24; grep again after the rebase. `MidRun::UntilClosed` stays for turns.rs:896,903 and mend.rs:249.

## Deletes

`ViaSlot`, both passes in `via_slot`, `route_via_cand`, `CycleInput::without_plats`, `PendingLineEdit::Via`, `plan_crossovers_for_edit` (its callers use
`plan_crossovers_for_edit_inner`, which takes the name), `mid` on the edit path, rule row R111, the string `issues.viaRoute` with `ViaRoute` and `viaWhy`. No old path is kept beside the new one.

## Not asked for (out of the build until she says yes)

- Ask Anita: with Auto-build crossovers on, the game can still offer a crossover that makes the way much shorter but saves 20 seconds or less.
  Should it stop asking about those?
- Already on her list (a-2026-12-24-58): with Auto-build off, should stops take a place that works without a crossover before asking for one, as waypoints do?

## 6. Where a waypoint and a stop differ today (for Anita to decide; rows 1, 2 and 3 are built here)

| | Adding a stop | Adding a waypoint | Meant? |
|---|---|---|---|
| 1. No way for trains to get there | The stop goes in. The line shows why it isn't running | The click is refused: "No route passes this track." | No: B makes it like a stop |
| 2. A crossover partway saves over 20 s | Built | Not built. An offer only if the way is 1.5 times longer or 2 minutes slower. Same for turning a line's end | No: this task |
| 3. The best place can't be built | Up to 8 places are tried | One is tried, then refused | No: goes with this task |
| 4. Pointer over one already on the line | Draws the line without it | Only the words "Click to remove the waypoint", no route | Looks unintended |
| 5. Dragging it | Stops don't drag | The dot moves, the new route shows only on release | Looks unintended; showing it costs a hover per track passed |
| 6. A click that would be refused | The marker says why before the click | The reason comes after the click | Looks unintended |
| 7. Right after the click | The hovered route is drawn at once | The old route stays until the answer comes | Looks unintended |
| 8. New line's automatic train type | Picked again as stops change | Not picked again | Looks unintended, minor |
| 9-12. Meant: order, place, ties, fast clicks | May reorder the stops for a quicker trip. Served both ways. On a tie, the end clicked last. Clicks are sent together | Never reorders. One direction, at most 4 between two stops. On a tie, the outbound way. Each click waits for the one before | Meant |
| 13. Shift click | Makes a stop one way. Its route is picked without new crossovers at a track end partway (T-7460), though a plain click may use one. The click can still add one that saves over 20 s | Shift is how a waypoint is placed, and it may use one | Meant, but she was told drawing has one rule: a detour turning at both track ends would run through any stop, for good |
| 14. Near a short dead end | The line turns there if it can | Wrongly refused on dead ends up to about 1.3 km long | No: a fault, T-7447 |
| 15. Auto-build off, one place needs a crossover and another works without | Can ask for the crossover | Takes the place that works | On her list |
| 16. Adding from a row button in the line panel | - | The hover draws no route. Shift hover does | Looks unintended |
| 17. Price, undo, removing | Free; crossovers are paid for on leaving Edit stops; one undo; removing is never refused | The same | No difference |

## Production files

Landing A:
- `trainworld/sim/src/track/net/aims.rs#build_aims#cycle_floor`
- `trainworld/checks/lib/edit-steps.mjs` (steps `busy-waypoint`, `long-waypoint`, `loop-waypoint`, new)
- `trainworld/docs/track-rules.md` (check cell of R53)

Landing B:
- `trainworld/sim/src/track/wasm/platforms.rs#Slots#choose_runs_in#choose_runs_where#choose_slots#price_slots#beats_choice#on_track_ok#commit_order#commit_order_body`
- `trainworld/sim/src/track/wasm/stop_places.rs#best_runs#add_stop_with`
- `trainworld/sim/src/track/wasm/vias.rs#via_path#put_line_via#drop_line_via#via_slot#route_via_cand`
- `trainworld/sim/src/track/wasm/crossovers.rs#run_line_turnbacks_kind#run_line_turnbacks_core#build_pending_line#plan_crossovers_for_edit#plan_crossovers_for_edit_inner#apply_offer_inner`
- `trainworld/sim/src/track/wasm/turns.rs#MidRun#lay_edit`
- `trainworld/sim/src/track/wasm/detour.rs#check_detour_offer`
- `trainworld/sim/src/track/wasm/lines.rs#one_way_slot#turn_end`
- `trainworld/sim/src/track/wasm/order_table.rs#quickest_runs`
- `trainworld/sim/src/track/net/cycle.rs#without_plats`
- `trainworld/app/src/workers/editTraits.ts#TRAITS`
- `trainworld/docs/track-rules.md` (R111 out; code and check cells of R53)
- `trainworld/docs/track-and-service.md` ("Crossover offers" and "Waypoints")
- `trainworld/docs/ui-building.md` ("Waypoints")
- `trainworld/app/src/game/issues.ts`
- `trainworld/app/src/map/lineTool.ts#viaRefused`
- `trainworld/app/src/workers/clockEdits.ts#viaWhy`
- `trainworld/app/src/workers/protocolEdits.ts` (a comment)
- `trainworld/app/src/i18n/context.json`
- `trainworld/app/src/i18n/messages/*.json` and `trainworld/app/src/i18n/sources/*.json` (`issues.viaRoute` out, `issues.viaFull` in)

Landing C:
- `trainworld/sim/src/track/wasm/platforms.rs#CommitKey#commit_order`
- `trainworld/sim/src/track/wasm/stop_places.rs#best_runs`, `trainworld/sim/src/track/wasm/lines.rs#one_way_slot`, `trainworld/sim/src/track/wasm/order_table.rs#quickest_runs`
- `trainworld/sim/src/track/wasm/turns.rs#lay_edit`
- `trainworld/sim/src/track/wasm/crossovers.rs#finalize_line_crossovers` (and a new read of what is owed)
- `trainworld/app/src/game/world.ts#edit`
- `trainworld/app/src/workers/clockEdits.ts#apply`
- `trainworld/app/src/workers/protocolEdits.ts` (the edit message), `trainworld/app/src/workers/protocolState.ts` and `trainworld/app/src/workers/clock.worker.ts` (the answer)
- `trainworld/app/src/workers/editTraits.ts#TRAITS`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/docs/track-and-service.md` ("Crossover offers")

## Tests and done

Fixtures come from tests that exist, named here. If a shape doesn't reproduce in 2 runs, stop and report the shape you need.

New tests under `sim/src/track` must be named in a rule row (`checks/track-rules.mjs`; a docs heading in a comment doesn't count there). R53 has 2 of 5 names and takes
the three below. Everything else goes into tests that exist, which needs no row.

A:
- New, `wasm/vias_tests.rs`, **named in R53**: the estimate is never above the found trip's cost, on `detour_line`, `single_bypass_line`, a stop that is the node at the end of the
  waypoint's piece, and two waypoints on one piece in one hop. A hop far from the waypoint has a higher floor than the hop it wins in. `Bound::Check` covers the rest of the suite.

B, expected results that change (this plan and her yes approve them, no others):

| Test | Old | New |
|---|---|---|
| `t7618_a_waypoint_click_builds_what_its_hover_showed` (moves from R111 to **R53**) | the long way around, no new crossover | the crossover is laid, and the hover's rows are the click's |
| `t6910_via_path_is_the_click`, waypoint on track joined to nothing | refused | 0, in `line_vias`, line broken; undo runs it again |
| `t6022_unreachable_waypoint_breaks_line`, another waypoint on a bypass out of reach | refused, waypoints and stops unchanged | 0, one more waypoint, line still broken |
| `one_way_bypass_routes_matching_direction_only_and_never_loops`, pinned the wrong way | refused (`LinePath`) | refused (`OneWayReach`) |
| `t7447_a_waypoint_counts_only_where_trains_reach_it`, waypoint 1.8 km past the turn, Auto-build off | refused, line unchanged | still refused only where the answer is `NeedCrossovers`; a variant answering `LinePath` is a spot T-7447 must settle first: stop and report it |

B, new:
- Same scene, same test: with Auto-build off, the waypoint goes in on existing track, no crossover is laid, and the offer comes up.
- New, `wasm/vias_tests.rs`, **named in R53**, with `REFUSE_PLACES`: the best hop can't be built, the click takes the next.
- In `t5055_detour_1_5x_length_offer_accept_and_decline`: a stop's offer on a line whose waypoint's piece the crossover splits keeps the waypoint.
- One game run: Shift click on track joined to nothing. The dot stays, the line shows as broken, undo runs it again.
- Must pass unchanged: `t6022_runs_once_moves_or_refuses_return_via`,
  `waypoint_row_insertion`, `a_waypoint_on_double_track_stores_a_joined_return`, the `t6040_` and `t6488_` tests, and all of `turn_tests.rs`, `balloon_tests.rs` and `mend_tests.rs`.
  A `turn_tests.rs` result that changes because a crossover saves over 20 s: stop and ask.

C, new:
- In `t7618_a_waypoint_click_builds_what_its_hover_showed` (existing, no new name): the same edit lays the
  crossover while stops are edited, and none otherwise. One that needs a crossover to run gets it both ways.
- One game run: in Edit stops, an edit that plans a crossover shows the notice with the price that leaving then charges; the same edit from the group panel charges nothing.

Done command, each landing (all allowed for a worker):
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
- `node trainworld/checks/track-rules.mjs`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/edit-work.mjs <tree>` on the big save
- B and C also: the app typecheck

Changelog: B two items (waypoints and turned ends now build crossovers that save time; a waypoint out of reach goes in and stops the line), C one (the price
shows while editing stops). In-game strings: B `issues.viaRoute` out, `issues.viaFull` in; C `crossovers.planned`.

## Estimate and builder

- A about 60 min, B about 100 min, C about 75 min, T-7447 before B not estimated (one cause is unknown). Wall time from launch to landing of similar track edits on 12-24: T-7544 53 min (182 lines added), T-7599 98 min (115), T-7671 109 min
  (143). T-7618, the change before this one, took 7 hours for 915 lines, so B stops after step 4 and hands back if it is past 100 min.
- Builder: Claude Opus for A and B, Gemini Neon for C. An estimate that is too high loses routes silently, as T-7618's plan said. Gemini Neon can check.

VERDICT: simplest
