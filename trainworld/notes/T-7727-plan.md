# T-7727 plan: waypoints build crossovers the way stops do

**At the top**
- Three landings, A, B, then C, each one worker run. B alone would make waypoint hovers slower, so A comes first. C makes the player
  see a time-saving crossover and its price before paying. It also covers what T-7618 already put on master, so **C lands before the next release**.
- Differs from her words in one place: "every edit of a line follows D1" holds while a line's stops are being edited. An edit made from a panel, with Edit
  stops closed, adds only the crossovers the line needs, because the game charges for those at once (section 3b).
- She was told adding a stop "is the only click that shows you the cost first". The code shows no price before any click. Section 3b has the list.
- Rule rows: 0 added, 0 reworded, R111 removed. (T-7726 removes R112.) D1's wording already says what is wanted.
- Goals: no refusal, rollback or undo is added. Track 8 gets one rule closer. No goal gets further away.
- The brief says waypoint drags hover often. They don't: a drag asks the simulation nothing until release (`pressMove`). Only
  Shift held over track asks, once per track of a piece, one question at a time.
- Built on T-7726 (`add_stop_with` commits without a route again) and rebased over T-7661 (`lines.rs`, `runs.rs`).

## 1. The model

**Invariant: an edit of a line is one or more whole candidate lines, priced by the one loop `price_slots` (existing track, or new
crossovers at D1's price) and committed by the one `commit_order`. No kind of edit chooses which crossovers may be laid** (C: only whether the line's stops are being edited does).

- Today a waypoint has its own loop, `via_slot`. It prices crossovers only where no hop works on existing track, so a crossover
  that saves time is never seen. That is why T-7618 kept them out of its commit.
- Nothing simpler works. Changing only `UntilClosed` to `Lay` in `put_line_via` builds the crossover, but the hop is still picked
  without it: the wrong hop can win. Adding a crossover price to `via_slot` would be a second copy of `price_slots`.
- `MidRun` keeps its five values, but no line edit picks one any more: the edit path always uses `Lay`. `UntilClosed` stays for
  track edits (`relay_broken`) and loads (`mend.rs`); `LastTry`, `OwnTrack` and `Never` are for loads only. Both keep today's behaviour.

## 2. Landing A: the search's estimate counts waypoints (nothing a player sees changes)

- `build_aims` works out the least time left on a trip and passes over waypoints, so every hop a waypoint could go in gets
  the same estimate and every hop is searched. Let it count a waypoint as "the train passes one end of the waypoint's piece, turning
  free there". A train through a waypoint must do that, unless a stop of that hop (or its stand-in station) stands on the same
  piece. Those hops keep today's estimate. The new estimate is never below today's: take the larger of the two.
- `cycle_floor` then differs from hop to hop, and `price_slots` (landing B) skips the hops that can't win. Searches of lines that already
  have waypoints use the same estimate.
- The estimate must never be above the real cost. The suite's `Bound::Check` mode already asserts this at every step of every search, so an unsound
  estimate fails it. If it does and the cause isn't found in two tries, stop and report the shape.
- `edit-steps.mjs`: a step `busy-waypoint` beside `busy-stop`: the hover (`via_path`) and click (`add_line_via`) of a waypoint on the busiest
  line's own track, halfway along. Without it nobody counts this hover.
- Stop rule for A: `edit-work.mjs` against master in the same run. `busy-waypoint` lower, no stop step higher. Otherwise stop and report.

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
     goes in today would become a question. The field goes if she says yes to the second question under "Not asked for".
2. **`stop_places.rs`**: `add_stop_with`'s "try the next place when the best can't be built" becomes one function that takes the
   candidates and the commit. Stops and waypoints both call it. Without it a hop priced with a crossover that doesn't fit would refuse a
   click that goes in today. A stop ends in `finish_line_edit` (T-7726); a waypoint with no way at all is refused as today.
3. **`vias.rs`**: `via_slot` only lists the candidate lines (at most 4 waypoints a hop, the slot asked for, no run 1 on a one-lap loop).
   `put_line_via` commits with `commit_order`, not `commit_line_in`, so a waypoint never reorders stops. `drop_line_via` is
   `commit_order` with `Removal`. A running line's
   old path still passes every stop, so a route is found.
4. **`turn_end`**: `commit_order` no longer picks a `mid` for it, so D1 holds there too. It has one candidate, so there is nothing else to
   price. Its tag names the turn only, no time or price.
5. **`turns.rs`, `crossovers.rs`**: the `mid` parameter goes from `lay_edit`, `run_line_turnbacks_kind`, `run_line_turnbacks_core` and
   `commit_order_body`. `apply_offer_inner` follows.
6. **Offers, `crossovers.rs`**: `PendingLineEdit::Via` goes. `Line` carries the waypoints' map positions, as `Detour` does, and both
   use one helper to find a waypoint again after a crossover splits its piece. This also mends a fault found by reading, not seen in play: a stop's
   offer loses a waypoint whose piece it splits. `build_pending_line` splits one-way stations again only where the stops changed
   (`routing_base`'s test), so a waypoint edit moves no stop.
7. **`editTraits.ts`**: `moveVia` becomes `LINE_STOPS`, as `lineVia`, `dropVia` and `turnEnd` are, since a move can now leave planned crossovers to
   finish. Reader: app/src/game/world.ts:195.

**What becomes of the offer**
- Auto-build crossovers **on**: the edit builds what the line needs and what saves more than 20 s, without asking. One offer is left, for
  stops and waypoints alike: a crossover that makes the way at least 1.5 times shorter but saves 20 s or less. See "Not asked for".
- **Off**: still asks, as today: when the line can't reach the track without one, or when the way is 1.5 times longer or 2 minutes slower
  than with one. A waypoint click that goes in today still goes in (step 1, last point).

**A waypoint no train can reach** (Anita is being asked). Both are one branch at the end of step 2, in `put_line_via`:
- Refuse, as live now: with no way on any hop the click is refused and nothing changes. This is what B builds until she answers.
- Accept, as a stop: the waypoint goes in on the hop that adds least distance, `commit_unrouted` saves it, and the line shows why it isn't running. It fits the
  rules' own opening ("any other edit that leaves the line with no route applies"). Two results then change, `t6022_unreachable_waypoint_breaks_line`
  and the docs' "a click is refused". A misplaced click then stops a running line until undone.

**The wrong refusal near a short dead end (T-7447): B does not fix it.** The refusal happens at 420 and 600 m past the last stop, 20 to 60 m from the
end, with one crossover beside the stop. Today's click already searches every hop with new crossovers when existing track fails, and finds none. B uses
the same search, so it should find none either (from reading, not run). The cause is unknown. A new crossover is only tried at the ends of a stretch
between two switches, which may leave none that serves the spot. The fix belongs in where the search tries crossovers (`build_cands`, `far_cand`), so it stays T-7447's.
B runs T-7447's two short scenes once and reports the answer. If she picks "accept", these spots would stop the line, so T-7447 should land first.

**What the player will see.** With Auto-build crossovers on, adding, moving or removing a waypoint, or turning a line's end around a loop, now
builds a crossover partway along the line when it saves more than 20 seconds on the round trip. Before, the line took the long way and at
most asked. The Shift hover draws the way the click builds. The crossovers show as planned track and are paid for on leaving Edit stops.

## 3b. Landing C: the crossover and its price are seen before it is paid for

Everything through `commit_order` builds time-saving crossovers on master since T-7618. What a player sees today with Auto-build on, from the code:

| Edit | Before the click | After it, in Edit stops | From a panel, Edit stops closed |
|---|---|---|---|
| Add or remove a stop on the map, or click a platform | The new route, over the new crossover. No price | Planned crossover on the map, removable by a click. No price. Paid on leaving, then "Built 1 crossover for $X" | - |
| Add a waypoint (Shift hover) | The same, once B is in | The same | - |
| Shift click a stop | Words only | The same | - |
| Make a loop, open it, turn an end (right click) | Words only | The same | Opening a loop from the line panel: charged at once |
| Move or remove a waypoint, remove a planned crossover | Nothing | The same | Removing one from the line panel: charged at once |
| Remove or reorder stops, add passed stations in the line panel | Nothing | The same | Charged at once, told after |
| Add or remove a stop, or end the line here, in the group panel | Nothing | - | Charged at once, told after |
| A loop's one-way switch in the line panel | Nothing | The same | Left planned and unpaid, and nothing is said |

So no edit shows a price first, and panel edits charge before the player has seen anything. C has two parts:
1. **A panel edit adds only what the line needs** (as before T-7618). `edit` in `world.ts` already works out whether the line's stops are being edited. It sends
   that with the edit, `apply` sets it on `TrackApi`, and one function there answers "may crossovers that only save time be laid". `lay_edit` (`Lay` or
   `UntilClosed`) and the `auto_xo` of the pricing loop both ask that function, so price and build agree. It is part of `CommitKey`. Default yes, so
   existing tests stand. Needed crossovers are still built and charged as today.
2. **In Edit stops, the price shows as soon as a crossover is planned.** `finalize_line_crossovers` already works out what is owed. That part becomes a read it shares. After
   an edit in Edit stops that changes what is owed, the notice says so. New string, for her review: `crossovers.planned`,
   "{count} crossovers planned, {price} when you finish" (one: "1 crossover planned, {price} when you finish").
3. `lineOneWay` gets `lineStops`, so a needed crossover it plans is paid for and named like the others.

**What the player will see.** While editing stops, a planned crossover comes with its price before it is paid for, and a click removes it. Edits from panels never add a
crossover just to save time. No price in the hover itself: that waits for her answer under "Not asked for".

## 4. Edit time

Counted on master's build (the one T-7618 landed in) with a scratch script, big save, 12 lines, waypoint on the line's own track.
About 1,000 M steps take 0.25 s.

| | steps, M |
|---|---|
| waypoint hover, middle line | about 1,300 (0.3 s) |
| waypoint hover, worst (117 stops) | 74,000 (18 s) |
| stop hover on that 117-stop line | 10,800 |
| waypoint pinned to one hop, 6 lines | 200-930, against 900-6,070 with every hop priced |

- **What the new pricing adds**: a stop hover already does both searches. Turning Auto-build on adds 65% to it (8 lines together; 1.4 to 3.9 times
  a line). So B without A would make a waypoint hover about 1.65 times as dear: roughly 0.5 s for the middle line, 30 s for the worst. This is
  an estimate from stops, not a count of the new code.
- **What pays for it**: most of a waypoint hover goes to hops that lose. A skips them, as stops skip places. How much is unmeasured. Pricing the
  best hop first is worth 6-57% on 6 lines (a move, which starts with its old hop on its run, against an add).
- **A drag stays quick**: it only moves the dot. The release is one edit, about the cost of one hover.
- **Stop rule for B**: `busy-waypoint` in `edit-work.mjs` no higher than master before A (use A's saved run), and no stop step higher than master in the same run.
  Otherwise stop and report the counts; B does not land.

**Derived state**: none. The estimate is worked out inside each search.

## 5. Readers of what changes (grep, non-test; under `sim/src/track/wasm/` unless said)

| Thing | Owner after | Readers |
|---|---|---|
| `build_aims` | `net/aims.rs` | net/aims.rs:280, net/cycle.rs:824 |
| `Slots`, `choose_slots`, `choose_runs_in` | `platforms.rs` | platforms.rs:871,874; stop_places.rs:19,40; lines.rs:1134; order_table.rs:495,503 |
| `commit_order` | `platforms.rs` | platforms.rs:1226,1235; lines.rs:226,1164; new: vias.rs |
| `commit_line_edit` | `platforms.rs` | lines.rs:242,803,1061,1096,1151,1173,1233; stopchip.rs:76 |
| `run_line_turnbacks_kind` (`mid`) | `crossovers.rs` | platforms.rs:1258,1424; vias.rs:87,126 |
| `lay_edit` (`mid`) | `turns.rs` | crossovers.rs:933,1538 |
| `MidRun::UntilClosed` that stays | `turns.rs` | turns.rs:896,903; mend.rs:249 |
| `lay_input` with `Lay`, unchanged | `turns.rs` | crossovers.rs:1434; detour.rs:110 |
| `PendingLineEdit` | `crossovers.rs` | crossovers.rs:1323,1337,1371,1427,1428; detour.rs:112; platforms.rs:1437; vias.rs:92,102 |
| `route_via_cand` | gone | crossovers.rs:1364; vias.rs:121,270 |
| `without_plats` | gone | net/cycle.rs:377; crossovers.rs:1431; vias.rs:211,328 |
| `with_detour_offer` | `crossovers.rs` | platforms.rs:1310,1424; vias.rs:87,126 |
| `add_line_via`, `move_line_via`, `drop_line_via`, `via_path` (signatures unchanged) | `vias.rs` | app/src/workers/clockEdits.ts:517-525; app/src/workers/clockQueries.ts:33 |

Lines are master's on 12-24. The worker greps again after the rebase.

## Deletes

`ViaSlot`, both passes in `via_slot`, `route_via_cand`, `CycleInput::without_plats`, `PendingLineEdit::Via`, `plan_crossovers_for_edit` (its callers use
`plan_crossovers_for_edit_inner`, which takes the name), `mid` on the edit path, rule row R111. No old path is kept beside the new one.

## Not asked for (out of the build until she says yes)

- Ask Anita: with Auto-build crossovers on, the game can still offer a crossover that makes the way much shorter but saves 20 seconds or less.
  Should it stop asking about those?
- Ask Anita: with Auto-build crossovers off, adding a stop can ask for a crossover even when another place on the line works without one. A
  waypoint takes the place that works. Should stops do the same?
- Ask Anita: C names a crossover's price right after the click, before it is paid. Should the hover before the click name it too?

## 6. Where a waypoint and a stop differ today (for Anita to decide; only row 2 and row 3 are built here)

| | Adding a stop | Adding a waypoint | Meant? |
|---|---|---|---|
| 1. No way for trains to get there | The stop goes in. The line shows why it isn't running | The click is refused: "No route passes this track." | Looks unintended |
| 2. A crossover partway saves over 20 s | Built | Not built. An offer only if the way is 1.5 times longer or 2 minutes slower. Same for turning a line's end | No: this task |
| 3. The best place can't be built | Up to 8 places are tried | One is tried, then refused | No: goes with this task |
| 4. Pointer over one already on the line | Draws the line without it | Only the words "Click to remove the waypoint", no route | Looks unintended |
| 5. Dragging it | Stops don't drag | The dot moves, the new route shows only on release | Looks unintended; showing it costs a hover per track passed |
| 6. A click that would be refused | The marker says why before the click | The reason comes after the click | Looks unintended |
| 7. Right after the click | The hovered route is drawn at once | The old route stays until the answer comes | Looks unintended |
| 8. New line's automatic train type | Picked again as stops change | Not picked again | Looks unintended, minor |
| 9. Order of stops | A click may reorder the stops for a quicker trip | Never reorders | Meant |
| 10. Where it goes | One place, served both ways | One direction only, at most 4 between two stops | Meant |
| 11. Equal choices | The end clicked last | The outbound way | Meant |
| 12. Fast clicking | Clicks are sent together | Each waits for the one before | Meant |
| 13. Shift click | Makes a stop one way. Its route is picked without new crossovers at a track end partway (T-7460), though a plain click may use one. The click can still add one that saves over 20 s | Shift is how a waypoint is placed, and it may use one | Meant, but she was told drawing has one rule: a detour turning at both track ends would run through any stop, for good |
| 14. Near a short dead end | The line turns there if it can | Wrongly refused about 420 to 600 m past the last stop, though it works once you build a crossover by hand | No: a fault, T-7447 |
| 15. Price, undo, removing | Free; crossovers are paid for on leaving Edit stops; one undo; removing is never refused | The same | No difference |

## Production files

Landing A:
- `trainworld/sim/src/track/net/aims.rs#build_aims#cycle_floor`
- `trainworld/checks/lib/edit-steps.mjs` (step `busy-waypoint`, new)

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

Landing C:
- `trainworld/sim/src/track/wasm/platforms.rs#CommitKey#commit_order`
- `trainworld/sim/src/track/wasm/stop_places.rs#best_runs`
- `trainworld/sim/src/track/wasm/lines.rs#one_way_slot`
- `trainworld/sim/src/track/wasm/order_table.rs#quickest_runs`
- `trainworld/sim/src/track/wasm/turns.rs#lay_edit`
- `trainworld/sim/src/track/wasm/crossovers.rs#finalize_line_crossovers` (and a new read of what is owed)
- `trainworld/app/src/game/world.ts#edit`
- `trainworld/app/src/workers/clockEdits.ts#apply`
- `trainworld/app/src/workers/protocolEdits.ts` (the edit message)
- `trainworld/app/src/workers/protocolState.ts` (the answer)
- `trainworld/app/src/workers/clock.worker.ts` (the answer)
- `trainworld/app/src/workers/editTraits.ts#TRAITS`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/docs/track-and-service.md` ("Crossover offers")

## Tests and done

Fixtures come from tests that exist, named here. If a shape doesn't reproduce in 2 runs, stop and report the shape you need.

A (no new rule, so no new row):
- `Bound::Check` over the suite covers the estimate. One test in `wasm/vias_tests.rs` on `detour_line`: a hop far from the waypoint has a higher floor than
  the hop it wins in, and no floor is above that hop's price. Its comment cites docs/track-and-service.md "Waypoints".

B, expected results that change (this plan approves them, no others):
- `t7618_a_waypoint_click_builds_what_its_hover_showed` (scene `trunk_with_detour_loop` with `add_west_feeder_station`): today "the long way around, over no new
  crossover". New: the crossover is laid, and the hover's rows are the click's rows. It is R111's only check, so it moves to row R53, which has 2 of 5.

B, new:
- Same scene, same test: with Auto-build off, the waypoint goes in on existing track, no crossover is laid, and the offer comes up.
- `wasm/vias_tests.rs`, with `REFUSE_PLACES`: the best hop can't be built, the click takes the next. Row R53.
- `wasm/detour_tests.rs`: a stop's offer on a line whose waypoint's piece the crossover splits keeps the waypoint. Comment cites docs/track-and-service.md "Waypoints".
- Must pass unchanged: `t6910_via_path_is_the_click`, `t6022_unreachable_waypoint_breaks_line`, `t6022_runs_once_moves_or_refuses_return_via`,
  `waypoint_row_insertion`, `a_waypoint_on_double_track_stores_a_joined_return`, the `t6040_` and `t6488_` tests, and all of `turn_tests.rs`, `balloon_tests.rs` and `mend_tests.rs`.
  A `turn_tests.rs` result that changes because a crossover saves over 20 s: stop and ask.

C, new:
- On the `trunk_with_detour_loop` scene, comment citing docs/track-and-service.md "Routes beside track, crossovers and junctions": the same edit lays the
  crossover while stops are edited, and none otherwise. One that needs a crossover to run gets it both ways.
- One game run: in Edit stops, an edit that plans a crossover shows the notice with the price that leaving then charges; the same edit from the group panel charges nothing.

Done command, each landing (all allowed for a worker):
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
- `node trainworld/checks/track-rules.mjs`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/edit-work.mjs <tree>` on the big save
- B and C also: the app typecheck

Changelog: B one item (waypoints and turned ends now build crossovers that save time), C one item (the price shows while editing stops). In-game strings: C's one.

## Estimate and builder

- A about 60 min, B about 90 min, C about 75 min. Wall time from launch to landing of similar track edits on 12-24: T-7544 53 min (182 lines added), T-7599 98 min (115), T-7671 109 min
  (143). T-7618, the change before this one, took 7 hours for 915 lines, so B stops after step 4 and hands back if it is past 90 min.
- Builder: Claude Opus for A and B, Gemini Neon for C. An estimate that is too high loses routes silently, as T-7618's plan said. Gemini Neon can check.

VERDICT: simplest
