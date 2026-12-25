# T-7727 plan: waypoints build crossovers the way stops do

Rewritten 12-25 against master (nothing this plan touches changed since 53859c8c5), then changed after `T-7727-check2.md` and its two reads. Paths are under `sim/src/track/`
unless they start with `app/`, `docs/` or `checks/`. All of it is from reading; nothing was run. G = billion WASM instructions, about 8 a second on a free core.

**Anita's answers used here**
- Her words on the task: "waypoints should act almost exactly as normal stops. so i think thats correct to do".
- 12-24, "yes to all of the waypoints round of questions": a waypoint out of reach goes in and the line shows as broken, as for a stop.
- 12-24, "yea to ur next time saving crossovers q": any edit in Edit stops may add a time-saving crossover, its price shown once planned. An edit from a panel adds only needed ones.
- 12-24, "yeah of course": with Auto-build off, a stop too takes a place that works without a crossover before the game asks for one.
- The orchestrator's call, not hers: no price on the hover.

**Changed 12-25 afternoon by the track lead**, after Anita on T-7764: "stuff like newly failing heavy hovers should maybe have been caught in planning". Each landing now starts with its doubtful piece alone,
counted against master before anything else is built, with what is built instead (section 6). The search itself changed in two places so that it can't grow: C item 2 and B1 item 2.

**At the top**
- **B2, the track lead's call of 12-25** (from her 12-23 rule "if we don't need it / it doesnt save much time then we shouldn't"): with Auto-build on, the game stops offering a crossover that makes the way 1.5 times shorter but saves 20 s or less. Texts removed or changed go in the strings list. Landing C is untouched by this.
- Three landings, one worker run each, in this order: **C** (the price is seen first), then **B1** (one search for both), then **B2** (waypoints behave as stops).
- **C goes first, on today's master, before 0.5.2.** It needs nothing from B, and B throws none of it away: B keeps its gate, its notice and its pricing step.
- **T-7785 lands before B2.** It keeps a waypoint on a broken line through a save, and B2 makes such lines common.
- **No rule row changes** (0 added, 0 removed): Terminal scissors stay as D2 has them, laid whatever the edit, so `terminal_scissors` is NOT behind
  C's gate (orchestrator, 12-25: a Terminal is the player's own choice and its scissors come with it). R53 changes only its code and test cells.
- Goals: none becomes less true.
- **To start a builder on one landing**: this file has no "Production files" heading on purpose, since `brief.py` takes only one per task and would hold all three. Pass that landing's list as `--files`.

## 1. The model

**Invariant: an edit of a line is a list of whole candidate lines, priced by the one loop `price_slots` and committed by the one `commit_order`. No kind of edit
chooses which crossovers may be laid.** One condition holds for all edits alike (C): whether the line's stops are being edited.

- `via_slot` and `price_slots` do the same work twice: least possible time per place, lowest first, stop when none can win. Only `via_slot` has a rising limit. Only
  `price_slots` prices crossovers that save time, which is why a waypoint can send trains the long way around.
- Nothing simpler works. Letting only the waypoint's commit lay them would pick the place without seeing the crossover. Teaching `via_slot` to price them keeps two loops.
- Waypoints can use the stops' own `commit_line_in`: `quickest_runs` returns nothing when the stops are unchanged, so no stop is reordered.

## 2. Landing C: the price is seen before it is paid (about 95 min, first)

```
trainworld/sim/src/track/wasm/turns.rs#lay_input#turnbacks_enabled,trainworld/sim/src/track/wasm/platforms.rs#price_slots#CommitKey#commit_order#one_way_slot#plan_click#pick_best_runs,trainworld/sim/src/track/wasm/stop_places.rs#best_runs,trainworld/sim/src/track/wasm/lines.rs#one_way_stop_in,trainworld/sim/src/track/wasm/order_table.rs#quickest_runs,trainworld/sim/src/track/wasm/crossovers.rs#finalize_line_crossovers#crossovers_to_build,trainworld/sim/src/track/wasm.rs#TrackApi,trainworld/app/src/game/world.ts#edit,trainworld/app/src/workers/clockClient.ts#ClockClient,trainworld/app/src/workers/clock.worker.ts#handleEdit,trainworld/app/src/workers/clockEdits.ts#applyInner,trainworld/app/src/workers/protocolEdits.ts#ToClock,trainworld/app/src/workers/protocolState.ts#FromClock,trainworld/app/src/workers/editTraits.ts#TRAITS,trainworld/app/src/i18n/messages/en.json,trainworld/app/src/i18n/context.json,trainworld/docs/track-and-service.md,trainworld/docs/track-rules.md
```

**Can a player be charged unseen?** From the code:
- **Stops, today: yes.** In Edit stops the crossover is planned track with no price, charged on leaving and told after. From a panel with Edit stops closed it is charged at once and
  told after. T-7618 (12-24) widened this from needed and line-end crossovers to time-saving ones partway. I found no sign that T-7618 is published yet.
- **Waypoints, today: yes** for a crossover the line needs. **After B2, also** for one that saves over 20 s.
- **After C**: in Edit stops the price shows before it is charged. From a panel a **needed** crossover is still charged at once and told after, as she chose.

1. **One gate: once the line closes, a panel edit lays nothing more.** `edit` in `app/src/game/world.ts` knows whether the line's stops are being edited. It says so with every `lineStops` edit
   and with accepting an offer. The worker sets it on `TrackApi` for that one edit; unset (tests, hovers, loads, track edits, T-7681's `find_shorter_way`) means yes, lay them. One function answers "may a crossover that only saves time be laid".
   - **Who reads it**: pricing's `auto_xo`; `lay_input`, which stops as soon as a round closes on a route that isn't `past` (this covers line-end turnbacks, partway ones and
     `lay_far_end` together, whatever `mid` says); and both memo keys.
   - **Terminal scissors are a rule, not a time saver**: `terminal_scissors` does not read the gate and D2 stays word for word. Buying a Terminal lays them as before.
   - The offer still comes up, with its price, for a way 1.5 times longer or 2 minutes slower.
2. **Existing track first where the gate or Auto-build says no**: with `auto_xo` off, a place on existing track wins over one that needs a new crossover, and a slow way there brings the offer the game already makes
   ("A crossover would save {line} {time} here", with "Keep this way"). Her words, 12-25: "yeah we should do whats consistent", then "anyone whos using auto build off probably
   doesn't really want to rely on auto crossovers so we should mostly juts be looking at whats already there idk". It stays master's **one loop** over the places, lowest floor first, not a pass over all of them on existing track and then another: where no
   place works on existing track, the first of two passes would search every place with no limit (line 28 has 100, at about 4.5 G each).
   - Until a trip is found, exactly master's work. Once a trip on existing track is found, no crossover is priced any more, and its price is the limit. While only a trip over new crossovers is found, crossovers are priced
     under its price, and existing track is searched up to 2 minutes over it. So the added work is on existing track alone: the places whose floor lies within those 2 minutes, and a limit 2 minutes wider for places already searched that have no trip there.
   - **A place priced over new crossovers has no way on existing track at all**: where its search was cut by the limit, master already searches it again with no limit (`cut`), and a way found there wins, however slow. Keep that.
   - **Known edge, accepted**: that place has no way, and another one has, more than `DETOUR_TIME_S` (2 minutes) slower. The game then asks for the crossover. Finding that way would take a search with no limit of every place.
3. **In Edit stops the price shows once a crossover is planned.** What `finalize_line_crossovers` works out as owed becomes `crossovers_to_build`, a read without the clean-up before it (T-7681's landing 2 plans the same helper;
   whoever is second reuses it). When an edit in Edit stops changes what is owed, the answer carries the count and price, and the notice says so.
4. **`editTraits.ts`**: `moveVia` becomes `LINE_STOPS`, and `lineOneWay` gets `lineStops`. By reading, a crossover `lineOneWay` plans from a panel is left unpaid and unmentioned today.
5. **Docs**, "Crossover offers": "A crossover that only saves time is laid while the line's stops are being edited. An edit from a panel lays only one the line can't run without."

**What the player will see**: in Edit stops, a notice with the price as soon as a crossover is planned. From a panel, no crossover that only saves time. With Auto-build off, a stop goes in on
existing track where it can, and a slow way there brings today's offer of a crossover, with the minutes it saves.

## 3. Landing B1: one search, same waypoint answers (about 80 min)

```
trainworld/sim/src/track/wasm/platforms.rs#Slots#Placed#price_slots#choose_slots#choose_runs_where#beats_choice#routing_base,trainworld/sim/src/track/wasm/vias.rs#put_line_via#via_slot#via_places#route_via_cand,trainworld/sim/src/track/wasm/stop_places.rs#StopPlaces#best_runs,trainworld/sim/src/track/wasm/crossovers.rs#PendingLineEdit#build_pending_line#plan_crossovers_for_edit_inner#apply_offer_inner,trainworld/sim/src/track/wasm/turns.rs#lay_input,trainworld/sim/src/track/wasm/detour.rs#check_detour_offer,trainworld/sim/src/track/net/cycle.rs#CycleInput#without_plats
```

1. **`wasm/platforms.rs`**: `Slots` hands out whole lines (`LineData`) instead of runs, `left_out` too. `Placed::new`, `price_slots`, `choose_slots` and `beats_choice` follow. Only
   `choose_runs_where` turns runs into lines, so its callers stay.
2. **`price_slots` takes `via_slot`'s rising limit** (least time + 60 s, + 600 s, none), where the least time is over 0 and no `initial` is given. A round counts only if its best is
   clearly under the limit and isn't a `past` route, as `via_slot` checks. Without it waypoint hovers get far dearer (line 227: 50 G against 2.9).
   - **For waypoints only**, asked for in `Slots`. Where no trip fits, the rounds repeat work (`notes/T-7777.md`, "Not done"), so stops stay as they are.
   - **With `auto_xo` off, new crossovers are priced only in the last round**, the one with no limit, by C's loop. Rounds 1 and 2 are then master's own searches. The last round can do more than master in two cases: every trip on
     existing track is over 10 minutes above the least time, or a floor is unknown, so that the last round is the first. There a place that fails on existing track is priced over crossovers before a later place is found to work.
     Step 1 counts the first case (227 on piece 5248).
   - **With `auto_xo` on (B2)** each round prices crossovers too, so a round that finds nothing repeats them, up to three times. Step 1 of B2 counts the same spot.
3. **Ties**: candidates with the same runs tie on list order, without `stop_spread`. One helper, "this edit leaves the runs' stops as they were", comes out of `routing_base`. It also skips
   `end_past_turn` and the one-way station split in `build_pending_line`, neither of which waypoints have.
4. **`wasm/vias.rs`**: `via_slot` becomes `via_places`, which only lists candidate lines (at most 4 waypoints a hop, the slot asked for, forward run first, no return run on a one-lap
   loop). `put_line_via` calls `choose_slots` with `auto_xo` off, which after C is master's waypoint order: existing track, then crossovers (but for C's known edge). `keeps_back` and `had_back` go: by reading, a two-way loop's trip
   without its second lap is already skipped, so `keeps_back` is always true. Keep a check on the returned trip only where `route_base` or `on_track_ok` lacks it.
5. **A waypoint follows the cuts a laying makes.** `lay_input` keeps the waypoints it was given, so it can look for one on the wrong half (one load traced in `notes/T-7447.md`; the code agrees).
   - **`Laid::ops` is already the one list every split writes to**: `lay_plan` and `split_planned` both add their `Op::Split` there, and `unlay_to` takes it back. `Laid::edges` misses `split_planned`'s halves; adding
     them there would change what loads join and release, so don't.
   - One helper carries a waypoint through the `Op::Split`s laid since it was read: past the cut it goes to `new_edge`, less the cut's distance (as `TrackRemap::place`). `lay_input` asks it each round, from the
     waypoints as given. `build_pending_line` uses it in place of its two searches by map position, starting after `pre_ops`. So `xy` and `via_xys` go, and no scan of every piece is left.
6. **Offers, `wasm/crossovers.rs`**: `PendingLineEdit::Via` goes; a waypoint's offer is a `Line`. By reading, this also mends a stop's offer losing a waypoint whose piece it cuts.

**What the player will see**: pointing at track the line doesn't use should be much quicker (T-7805), not counted. Nothing else.

## 4. Landing B2: waypoints behave as stops (about 100 min)

```
trainworld/sim/src/track/wasm/vias.rs#put_line_via#via_path#drop_line_via#route_via_cand,trainworld/sim/src/track/wasm/stop_places.rs#best_runs#add_stop_with,trainworld/sim/src/track/wasm/platforms.rs#commit_order#commit_order_body,trainworld/sim/src/track/wasm/crossovers.rs#run_line_turnbacks_kind#run_line_turnbacks_core#plan_crossovers_for_edit#plan_crossovers_for_edit_inner#apply_offer_inner,trainworld/sim/src/track/wasm/turns.rs#lay_edit,trainworld/sim/src/track/wasm/order_table.rs#quickest_runs,trainworld/sim/src/track/wasm/lines.rs#toggle_stops,trainworld/sim/src/track/wasm/copy.rs#named,trainworld/sim/src/track/wasm.rs#issue_kind,trainworld/sim/src/track/net.rs#Issue,trainworld/sim/src/track/world.rs#StopMemo,trainworld/app/src/workers/clockEdits.ts#applyInner#viaWhy,trainworld/app/src/workers/protocolEdits.ts#EditOp,trainworld/app/src/game/issues.ts#TEXT,trainworld/app/src/map/lineTool.ts#viaRefused,trainworld/app/src/i18n/messages/en.json,trainworld/app/src/i18n/context.json,trainworld/docs/track-and-service.md,trainworld/docs/ui-building.md,trainworld/docs/track-rules.md
```

`issues.viaRoute` also leaves the other languages' files in `app/src/i18n/messages/` and `app/src/i18n/sources/` (15 each).

1. **`put_line_via`** prices as stops do: `turnbacks_enabled()` through C's gate. With it, in `price_slots` for stops and waypoints alike: **a place is priced over new crossovers only if its floor plus `XO_TIE_S`
   can still win**: at most the limit + 0.001 s (the tie `beats_choice` allows, as the loop's own cut-off), and under its own trip on existing track where that isn't `past`. Each laid crossover adds at least `XO_TIE_S` to a price (`laying_s`, `recount`) and the floor never
   counts that charge (`build_aims`), so what is skipped couldn't win, and `Bound::Check` compares it. Where a floor is unknown (0) nothing is skipped.
2. **Trying the next place**: `add_stop_with`'s loop (up to `STOP_PLACES_MAX`) becomes one function taking candidates, for stops and waypoints. It commits with `commit_line_in` and ends in `finish_line_edit`.
3. **The click reuses its hover's pick**: `StopMemo.pick`'s key names a stop or a waypoint (piece, track, place along it, row asked for), and it stores the line.
4. **No way at all**: the waypoint goes in on the hop with the least `via_hop_added_m` and the line shows as broken. The hover draws no route.
   - Still refused: nothing works and a hop was left out for holding 4 already (new `Issue::ViaFull`). Also a waypoint added from a row whose run can't take it while the other run can,
     because the track is one way (`OneWayReach`; `docs/track-rules.md`, opening).
   - Known edge, accepted: 10 to 60 m from a dead end's end with another crossover near, one track still finds no way (T-7447). Refused today; it will go in and stop the line.
5. **Moving** is the same path, the old hop first. **Removing** is `commit_order` with `Removal`, as for a stop, so no offer comes up after it.
6. **`mid` leaves the edit path**: `commit_order_body`, `run_line_turnbacks_kind`, `run_line_turnbacks_core`, `lay_edit`. `UntilClosed` stays for `relay_broken`, `mend.rs` and `turns_tests.rs`.
   - `turn_end` then follows D1 too. **`turn_offers` stays as it is**: it picks and allows turns on existing track only. The priced loop doesn't have its answer (a turn is another set of stops), so pricing
     crossovers there would add a search for each end every time the stop markers read their tiers. **Known limit**: an end that can only turn around a loop, or only gains by it, with a new crossover isn't offered the
     turn. An offered turn may build a crossover its tag doesn't mention; C's notice then gives the price.
7. **Docs**: "Waypoints" and "Crossover offers" in `docs/track-and-service.md`, "Waypoints" in `docs/ui-building.md`, R53's cells.

**What the player will see** (Auto-build on)
1. In Edit stops, hold Shift over a track: the line is drawn through that point as the click will build it, over a new crossover where that saves more than 20 s.
2. Click: the waypoint goes in, the crossover appears as planned track, and the notice gives its price (C). Moving or removing one, or turning an end around a loop, builds the same way.
3. On track no train can reach, the waypoint goes in and the line stops, with a stop's words. Undo, move or remove it.
4. On leaving Edit stops the crossover is paid for, then "Built 1 crossover for $X".

Auto-build off: the game asks, with the price, only where no place works on existing track, or the way there is 1.5 times longer or 2 minutes slower.

## 5. Player text (the same for trains and trams)

| Landing | Key | Old -> new |
|---|---|---|
| C | `crossovers.planned` | new: "1 crossover planned, {price} when you finish" / "{count} crossovers planned, {price} when you finish" |
| B2 | `issues.viaRoute` | "No route passes this track." -> gone |
| B2 | `issues.viaFull` | new: "This stretch already has 4 waypoints." |
| B2 | `issues.oneWayReach` | reused: "One-way track runs the wrong way between these stations." |

Changelog: C one (the price shows while editing stops), B2 two (waypoints and turned ends build crossovers that save time; a waypoint out of reach goes in and stops the line).

## 6. Edit time

Big save, waypoint on the line's own track, hover / click now, in G: line 35 (166 stops) 8.0 / 7.5; 227 2.9 / 2.7; 89 4.8 / 4.2; 226 5.6 / 5.3; loops 272 and 28 0.93 and 0.88 (clicks not counted).
Typical save, longest loop: 0.42 / 0.48. From `notes/T-7777.md` and `notes/T-7744.md`.

**Bounds from the code, on the worst lines of the big save**
- **A search is made only for a place whose floor is under the best trip.** For a waypoint on the line's own track that is 3 of 330 places on line 35, 2 of 218 on 227, 4 of 208 on 89 and 2 of 232 on 226 (`notes/T-7777-plan.md`
  section 2).
- **B2 adds at most one search over new crossovers for each of those**, each under the best price so far, fewer with item 1's skip. At about 0.5 G each (T-7777's estimate, not counted) the hovers come to at most 9.5 G on
  line 35, 3.9 on 227, 6.8 on 89 and 6.6 on 226, against 8.0, 2.9, 4.8 and 5.6. The click takes its hover's pick, so master's second search goes: 7.5, 2.7, 4.2 and 5.3 G is what the click has to stay under.
- **Three things have no bound from the code**, so B2's step 1 counts them: what one such search costs; rounds repeated where no trip fits; and on a line not running yet `propose_cycle_under`'s first search, over built track only, which takes no limit.
- **Laying at the click**: one round for each crossover laid, each asking for the whole line's trip (8 to 10 G on the big save), only where one is laid. That is what a stop click pays for the same crossover today.
- **Trying the next place**: up to `STOP_PLACES_MAX` (8), only after a place couldn't be built, as for stops.
- **C** adds, in Edit stops, one read of what is owed over the line's own crossovers. Its loop's added work is bounded above by floors within 2 minutes, and how many places that is only a count can tell.
- **B1**: master's searches in rounds 1 and 2; the last round's two cases are in its item 2. Loops do no lap search: `routing_base` leaves a loop alone whose stops are the ones it had.

**Step 1 of each landing: this piece alone, then its count against master, before anything else is built.** Same script, same run, both builds; write the table in `notes/T-7727.md`. No hover or click in the table may do more
work than master's, except where a line below says so.

| Landing | Step 1 | Counted | If any is worse, built instead |
|---|---|---|---|
| C | item 2's loop | stop hovers with Auto-build off, by a copy of `artifacts/trainworld/scratch/t7724/many.mjs` with `set_auto_crossovers(false)`: big 15:117 and 226:2232 (need a crossover), 35:4244 and 28:621 (no place works); connor 52:12481, 245:4961 | item 2 is left out and the places are picked as on master. The rest of C is built and lands, and the counts come to the track lead, since her "yeah of course" is then still to do |
| B1 | items 1 to 4, with the old commit | the waypoint hovers and clicks of 35, 227, 89, 226, 272 and 28, the hover alone of 227 on piece 5248 (459 G on master, about a minute a build), and `edit-work.mjs <tree> --saves typical` | `via_slot` stays, B1 lands as items 5 and 6, and B2's step 1 puts the search over new crossovers into `via_slot` |
| B2 | item 1 (`auto_xo` and the skip) | the same waypoint hovers, 227 on piece 5248 included, one on a line not running yet if the big save has one of 20 stops or more, and all of `edit-work.mjs --saves typical`. A waypoint hover may be up to 1.65 times master's, what Auto-build adds to a stop's hover, as long as hover and click together stay under master's | one search over new crossovers a hover, for the place that won on existing track alone (every place only where none works there). The hover and the click both price this way, so they agree. That adds at most one search. A crossover that would only pay at another place isn't found, and the offer for long ways still covers it |

- **Third check, 12-25 (`T-7727-check3.md`, Neon): pass with fixes**, all taken in above.
- If the replacement is worse than master too: stop and report the counts.
- **After all of a landing is built**: `node trainworld/checks/edit-work.mjs <tree>` on the typical save, then the big one. C and B1: no waypoint or stop step does more work than master in the same run. B2: for each waypoint step,
  hover plus click together do no more than master's, and no stop step does more. This is to catch a slip, since step 1 has settled the design.
- The waypoint counts use copies of `artifacts/trainworld/scratch/t7777/hover2.mjs` (its tree path is hard-coded) and `artifacts/trainworld/scratch/t7744/loop-hover.mjs`. **Never run line 35 on piece 4075**: no answer in an hour.
- No timed runs. Dragging a waypoint asks nothing until release. Derived state: none new (`StopMemo.pick` exists and is dropped at the same places).

## 7. Readers (grep, non-test, under `wasm/` unless said; grep again after the rebase)

| Thing | Owner after | Readers |
|---|---|---|
| `choose_slots`, `choose_runs_where`, `choose_runs_in`, `choose_runs` (all take `auto_xo`) | platforms.rs | platforms.rs:898,911,1064,1099,1742,1755; stop_places.rs:61; lines.rs:1137; order_table.rs:495,503; new: vias.rs |
| `lay_far_end`, `terminal_scissors` | turns.rs | turns.rs:750; turns.rs:868,876,904 |
| `commit_line_in`, `commit_order` | platforms.rs | platforms.rs:516,1195,1253,1264,1273; stop_places.rs:174; lines.rs:226,1167; new: vias.rs |
| `run_line_turnbacks_kind`, `_core`, `lay_edit` | crossovers.rs, turns.rs | platforms.rs:1296,1462; vias.rs:87,126; crossovers.rs:855,933,1538 |
| `PendingLineEdit`, `via_xys` | crossovers.rs | crossovers.rs:1323,1337,1371,1427,1428; detour.rs:106,112; platforms.rs:1475; vias.rs:92,102 |
| `plan_crossovers_for_edit`, `_inner` | crossovers.rs | vias.rs:92,102; crossovers.rs:1416; platforms.rs:1476 |
| `route_via_cand`, `without_plats` | gone | vias.rs:121,211,306,360; crossovers.rs:1364,1431; net/cycle.rs:377 |
| `turn_offers` (unchanged) | route_search.rs | lines.rs:85,800 |
| `StopMemo.pick` | world.rs | stop_places.rs:115,129,179,191; lines.rs:368,379,389; order_table.rs:486; platforms.rs:1388; kept.rs:509; world/load.rs:91; tests in buildings.rs, stop_edit_tests.rs |
| `lineStops` | editTraits.ts | world.ts:195,233; clock.worker.ts:790,829; clockWordLines.ts:16 |
| `viaRoute`, `ViaRoute`, `viaWhy` | gone | issues.ts:54; lineTool.ts `viaRefused`; clockEdits.ts:518,521,523,756; protocolEdits.ts:251 (comment); the i18n files |

## Deletes

- B1: `ViaSlot`, both passes of `via_slot`, `without_plats`, `PendingLineEdit::Via`, `via_xys`, both searches by map position.
- B2: `route_via_cand`, `mid` on the edit path, `issues.viaRoute` with `ViaRoute` and `viaWhy`, `plan_crossovers_for_edit` (its inner function takes the name).

## 8. Tests and done

- **Item 2 of C** in `t7618_a_bound_drops_no_winner`'s scenes: with Auto-build off, the slower place on existing track wins, one over 2 minutes slower at the place itself goes in and brings the offer, and `Bound::Check` must agree.
- C, in tests that exist: a stop edit lays its crossover in Edit stops and none from a panel, and one the line needs is laid both ways (scene of `t7618_a_waypoint_click_builds_what_its_hover_showed`); the same for a far end
  (`t7639_the_nearest_spot_on_each_side_decides`) and Terminal scissors (`t5462_terminal_overlapping_x_scissors`, named in D2).
- B1, in `t7447_a_waypoint_near_a_dead_end_asks_for_a_crossover`: a crossover cuts the waypoint's own piece, once by `split_planned` (a blueprint node on built track). In `t5055_detour_1_5x_length_offer_accept_and_decline`:
  a stop's offer keeps a waypoint whose piece it cuts. If a shape doesn't reproduce in 2 runs, stop and report the shape you need. `Bound::Check` must compare the rising limit too: keep it inside what `choose_slots` compares.
- B2 fills R53 (3 of 5): `t7618_a_waypoint_click_builds_what_its_hover_showed` (existing), and one new test with `REFUSE_PLACES`, copied from `t7618_a_click_takes_a_place_it_can_build` (D4, full): a waypoint takes its next place, or goes in broken where none can be built.

**Expected results that change** (this plan approves these; anything else, stop and ask)

| Test | Old -> new | Landing |
|---|---|---|
| Stop tests with Auto-build off | asks for a crossover -> goes in on existing track. I looked none up: report each with old and new, don't change it unasked | C |
| `t7618_a_waypoint_click_builds_what_its_hover_showed` | the long way around, no crossover -> crossover laid, hover and click agree | B2 |
| `t6910_via_path_is_the_click` | waypoint on unjoined track refused -> goes in, line broken | B2 |
| `t6022_unreachable_waypoint_breaks_line` | another waypoint refused -> goes in, line still broken | B2 |
| `one_way_bypass_routes_matching_direction_only_and_never_loops` | still refused, `LinePath` -> `OneWayReach` | B2 |
| `t7447_a_waypoint_counts_only_where_trains_reach_it` | `NeedCrossovers` scenes stay; a `LinePath` scene goes in, line broken | B2 |

**Done**: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, `node trainworld/checks/track-rules.mjs`, `agent_cargo.py wasm`, section 6's step 1 first and its counts at the end; C and B2 also the typecheck and one game run.
C: in Edit stops the notice shows the price that leaving then charges; the same edit from the panel charges nothing. B2: Shift click on track joined to nothing, the dot stays, the line shows as broken, undo mends it.

## Not asked for

Nothing. (The offer for a way 1.5 times shorter that saves 20 s or less goes in B2, by the call at the top.)

## 9. Trees in flight

- **t7681** (detour.rs, crossovers.rs, aims.rs). C: `finalize_line_crossovers`, `world.ts#edit`, `TRAITS`. B1: `check_detour_offer`. B2: `StopMemo`, `clockEdits.ts`. C and its landing 2 can't be built at once: C first, since 0.5.2 needs it.
- **No shared function**: t7764 (same file `stop_places.rs`), t7785 (same file `wasm/vias.rs`), t7736 (`without_plats` leaves its cycle.rs), t7738 (its kept.rs only clears `StopMemo`), t7802 (`docs/track-rules.md`, `docs/track-and-service.md`).
- T-7781, T-7782, T-7783 and T-7811 come after B2.

## Estimate and builder

- C 95 min, B1 80, B2 100, of coding, step 1's counts and tests. Launch to landing takes longer: T-7735 2 hours for 44 added lines, T-7618 7 hours for 915.
- Builder: Claude Opus for all three. A wrong tie, limit or gate picks a slower route or charges the player without any error.
- B2 past its 100 min: stop after step 5 with waypoints passing `Lay` as their `mid`. Step 6 is then the next run.

VERDICT: simplest
