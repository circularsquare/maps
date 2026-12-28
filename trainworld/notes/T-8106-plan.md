# T-8106 plan

**Track lead, 12-28 (wins over the text below).** Accepted, both landings, once the check's findings are in. One change to landing A, and the reason for the turned order.

- **Where the player set One way, the way back's waypoints on one-way track come off, at every edit that then closes the loop, not only at the button.** Anita's answer of 12-24, "yes ok to take off waypoints that work in other direction", was about switching a loop to One way. Closing a line that was set to One way earlier is the same event. In the text below only the button takes them off (section 4, step 4), and closing the line would stop it.
  - One small function, called before the way back is emptied: in `set_line_one_way`, and in `set_stops_data` and `turn_data` when they close a line whose `one_way` was already set. The two-way ones move to the way out, turned (step 4).
  - `set_line_one_way` keeps its second try, without any waypoint from the way back.
  - One more case in the One way test: a line set to One way, with a waypoint on one-way track on its way back, then closed. It runs, and the waypoint is off.
- **Where the game itself picks one way because of the track, no waypoint comes off** (`close_way`, `turn_data` with no way back, the load's `one_way_old_loops`, the balloon in net/derive.rs). Nothing automatic drops what the player set, and the One way test already says so for a track change ("instead of running one-way past it"). `close_way` and the load only take the one-way loop if it has a route, so with the waypoint against it they leave the line as today. Check that `turn_data`'s offers do the same.
- **A one-way loop's order turned round applies, and the line stops and says why.** Same view as the plan, for this reason: the rules page refuses an edit only where the track can't do what the click asks. The click asks for an order, which the track may allow. The waypoint is something the player set earlier, and that "stays at any cost". A stop in its place would do the same. With the point above, only a list sent in reverse gets here, and the app never sends one.
- **Section 6 changes with it:** closing a line set to One way earlier no longer stops it.
- The two rare differences (opening a loop, a quickest order that parts P and Q) are fine.
- The button that turns a loop round: no question to Anita from this plan.

Read at `tw/t8050` 19f6a5a70 (master has changed none of these sim files since they split). Nothing was built or run: line counts, "same as today" and "no click does this" are all from reading. Paths are under `trainworld/sim/src/track/` unless given whole.

**From the check (12-28, notes/T-8106-check.md, passed with these fixes; they win over the text below):**
- **Step 3 must not catch a closed loop that was turned round.** There P (the first stop) stands at both ends, so "P with Q later" is always true and step 4 is never reached (rows 7, 8 and 9 of `waypoints_keep_their_place`, and One way with a waypoint in the first or last hop). Keep today's guard from `Hops::between`: on a closed list, when P is not directly before Q but Q is directly before P, go to step 4.
- **Step 2 only where the end of the list is unchanged too** (`end > 0`, today's `one_gap`). Else opening a loop A-B-C-v-A keeps v on the way out in the wrong direction; step 3 should move it to the way back.
- **Step 5:** "before Q" looks from place 1 on before place 0 (row 12); "after P" goes no further than the last hop (row 5).
- **Old saves:** `hop_of_stops` has no old list and compares `node`, not `serves`. When neither stop is left, today it takes the nearest hop, the new rule always the first. Count such waypoints in the held saves with the probe; if there is one, keep the nearest hop for old saves.
- **`settle_edit` is also asserted in `wasm/tests/reach_tests.rs`** (about lines 567 and 650): part of the build. The comment at wasm/platforms.rs about 1081 goes stale.
- **Section 9:** a one-way waypoint facing the wrong way only affects the turned orders of a one-way loop (`slot_orders`), at most stops minus one of them, already bounded by `floors`. If edit-work still shows more than 2%, drop such an order before its route search.
- **A two-way balloon** with a one-way waypoint on its stem: One way must move it to the way out where it fits, as today, and only then take off what doesn't.
- **`turn_data`** offers nothing today when a waypoint is against the turn: keep that answer, with a case in an existing test.
- Get master's own result of `held-saves.mjs` in the same run.

**Said first**
- **Worth building.** One rule finds a waypoint's place. The sim gets about 110 lines shorter (about 185 out, 75 in). Of `place`, `Hops` and `hop_between` alone, 149 lines become about 55.
- **T-8054-check's point 5 is right with one correction.** `place()` is what is left, called from `set_runs` and `vias_along`. On an open exact line, adding or removing a stop goes through `recut` and never reaches it. But the shift-click edit `stand_in_to_stop` (wasm/lines.rs) does reach it, and so does every edit on an exact loop.
- **The track lead's rule needs three small additions** (section 1). Without them it puts waypoints somewhere worse than today.
- **Two landings.** A is this task: the rule, and no refusal when a waypoint faces the wrong way (75 min). B is a new task: no limit of 4 waypoints (25 min). Together they pass 90.
- **T-8054's landings 2 and 3 aren't needed.** `Ring` and `cut` stay.
- Track rules: 0 rows added, 0 removed, no wording changed. **Nothing waits for Anita.** No goal gets less true. Track goal 6 ("Anything you pick ... a waypoint ... stays as you picked it through later edits") is kept: the waypoint stays and the edit is no longer refused.

## 1. The model

**Invariant: a waypoint is an entry in the line's one list and stays after the stop before it. Only an edit that hands over a bare list of stops looks for its place, by one rule.**

A normal line's edits hand over bare lists, because `autofill` decides which way serves each station. So one lookup has to stay. For all the waypoints between stops P and Q of a run, first match wins:
1. **P and Q are both in the part of the list that didn't change** (common start or common end): they stay between them. If stops were put in between, `passed_before` picks the side, as today.
2. **Stops were only taken out, and P is in the unchanged part:** right after P.
3. **P with Q later, nearest to where it was**, in its own run, then in the other (R52). With stops between them, `passed_before` picks the first or the last hop.
4. **Q right before P**, the list having been turned round: there, with the waypoints in reverse order.
5. **P is left:** after P. **Only Q is left:** before Q, behind that hop's others. **Neither:** after the nearest earlier stop still there, else at the start.

If neither run has two stops, a waypoint waits at the start of its run, as today (saves being loaded need it).

**What this adds to the lead's rule, and what breaks without it**
- **Common start and end (step 1, about 6 lines).** Section 7 of T-8050-plan drops them only once every edit gives a place, and normal lines don't. Without them, A-v-B-C-D-E-A-B with X put after the first A moves v to the second A-B.
- **"Before Q" (step 5, 2 lines).** Without it, a shift-click on a station that stands in for another moves the waypoint after it to in front of it: A-S-w-B becomes A-w-S-B. Trains would pass the stop, reach w and come back. This is the edit that gets worse on an exact line.
- **Turned round (step 4, about 4 lines).** The One way button needs it (section 2).

## 2. Every edit that turns a loop, or moves its way back onto its way out

| Edit | Code | What it does |
|---|---|---|
| One way button | wasm/lines.rs `set_line_one_way` | way-back waypoints move to the way out, turned |
| Closing a loop that track allows only one way | wasm/lines.rs `single_lap`, called by `close_way`, `turn_data`, `mend.rs` | same |
| Tidying a line that runs once round | `settle_edit`; net/edit.rs `write_line_with_service`; net/derive.rs, about 343 | same |
| Turning a line's end round a loop | wasm/route_search.rs `turn_data` | the lap can go either way |
| A list sent in reverse order | wasm/lines.rs `set_stops_data` | a full turn. **The app never sends one**: its `setStops` calls only take stops out, add passed ones, close, or cut the ring open going the same way. Only tests and `edit_fuzz` can |

Not turns: a balloon's new first stop (net/cycle.rs `settle_runs`) goes the same way round, and `quickest_runs` is for open lines only (R77). Most of these are one lap emptied, not a list reversed, so "reverse the list in the edit" can't replace step 4. One step serves them all.

## 3. Exact lines, with Ring and cut staying

- **Open line, stop added or removed:** no change. `recut` carries each waypoint by place and calls `passed_before` itself.
- **Open line, another platform clicked:** none move. The stations are the same.
- **Open line, shift-click on a stand-in:** same as today, thanks to "before Q".
- **Loop, stop added or removed:** steps 1, 2 and 5 give today's answer, also when the first stop goes.
- **Opening a loop with a waypoint on its closing stretch** is the one possible difference. Today it goes between whichever two stops it lies nearest. After, it goes right after the last stop or right before the first. These differ only if the closing stretch passes close to a stop in the middle of the line.

## 4. Landing A, by function

1. **circuit.rs**: `place` rewritten to the rule, working on one hop's waypoints at a time. A new `find_hop` holds steps 3 to 5 and also serves old saves. `Hops`, `hop_between` and `Ground::two_way` go. So do `against` (field and function), `relaid` and `stored`; their callers use `Circuit::of` or the circuit as it is.
2. **vias.rs**: `vias_fit` goes.
3. **`settle_edit` and `single_lap` return nothing.** Their callers lose the "waypoint is against it" branch: `nearest_runs`, `finish_line_edit`, `commit_order_with`, `Placed::new`, `edited_stops_in`, `close_way`, `turn_data`, and `mend.rs`'s one-lap repair. Each already handles a line without a route.
4. **`set_line_one_way`** takes off way-back waypoints on one-way track before it empties the lap. `place` did that by leaving them behind. Without this line, one such waypoint would take the two-way ones off too.
5. **save/migrate_runs.rs** `hop_of_stops` asks `find_hop`, then the side by `passed_before`.

**Temporary probe, removed before the report:** keep the old `place` beside the new one. Over the held saves (decode only the biggest), on every line with waypoints: load it, take each stop off, put one in each hop, open and close loops, and set One way. List every waypoint that lands elsewhere. **Stop rule: any difference not named in sections 3 or 6 is reported before going on.** Also stop if the sim code without tests isn't shorter.

## 5. Landing B (new task: "Any number of waypoints between two stops")

`MAX_HOP_VIAS`, `ViaSlot::Full`, `Issue::ViaFull`, the `full` flag in `via_places`, code 13 in `click_path.rs`, and the text `issues.viaFull` go. Nothing found needs the limit: the router takes a list of any length and saves store a plain count. {after:T-7805}, which edits `via_slot` right after the `Full` test.

## 6. What the player will see

**Landing A.** Of the 13 cases in `waypoints_keep_their_place`, 11 stay and 2 change. Both are a loop A-B-C run one way, its order turned round, with a waypoint on one-way track:

| Waypoint | Before | After |
|---|---|---|
| between A and B | the edit is refused: "One-way track runs the wrong way between these stations." | the order changes, and the waypoint is between B and A |
| between C and A | refused, same text | the order changes, and the waypoint is between A and C |

If trains can't pass it that way, the line stops running and says why, until the waypoint or the track is changed. No button turns a loop round, so hardly anyone will meet this. The likeliest way is closing a line that was set to One way earlier, with a one-way waypoint on its way back.

Two rare differences:
- Opening a loop, as in section 3.
- When a normal line's quickest order puts P and Q apart with several stops between, the waypoint goes next to P or next to Q, never in the middle. Orders are priced with the waypoint in place, so at worst the line keeps the order it had.

**Landing B.** Before, a fifth waypoint between two stops is refused: "There can be at most 4 waypoints between two stops." After, it goes in like any other, and that text is gone.

**Not asked for:** a button that turns a one-way loop round. Today a player has to redraw the line. Would she like one?

**Rule rows:** R52 ("When a reorder reverses stops around a one-way waypoint, it moves to the run passing it the right way.") stays true word for word; only its code cell loses `vias_fit` and `settle_edit`. R25, R53, R77 and D4 don't change. The page's opening already says an edit that leaves a line without a route applies, so landing A removes an exception to it.

## 7. Readers (grep at 19f6a5a70, tests left out)

- **`place`**: circuit.rs:200, 218. **`hop_between`**: save/migrate_runs.rs:36. **`Ground::two_way`**: circuit.rs:432, 491. New owner of all three: circuit.rs.
- **`vias_along`** (stays): vias.rs:155, 176. **`passed_before`** (stays): circuit.rs:458, ring.rs:241.
- **`against()`**: vias.rs:161. **`vias_fit`**: wasm/lines.rs:57, wasm/platforms.rs:841.
- **`relaid`**: circuit.rs:252, 292, 340; ring.rs:247. **`stored`**: net/edit.rs:624. (`relaid` in spread.rs, stations.rs and edits.rs is something else.)
- **`settle_edit`**: wasm/lines.rs:1263; wasm/platforms.rs:979, 1007, 1081; wasm/slot_price.rs:114. **`single_lap`**: wasm/lines.rs:48, wasm/mend.rs:99, wasm/route_search.rs:125.
- **Way back emptied**: wasm/lines.rs:55, 879; wasm/platforms.rs:839; net/derive.rs:343; net/edit.rs:593.
- **Limit of 4**: vias.rs:14; wasm/vias.rs:9, 85, 268-270, 281, 302-310; net.rs:1022; wasm/click_path.rs:130; wasm/copy.rs:97; app/src/game/issues.ts:79; app/src/map/stopMarkers.ts:1223; en.json:1273; context.json:1281.

## Deletes

- **A:** `Hops` with `between`, `turned`, `near` and `least`; `hop_between`; the old `place`; `Ground::two_way`; `against`, `relaid`, `stored`, `vias_fit`; the refusal branches in section 4, step 3. No save changes, so nothing to convert.
- **B:** everything in section 5.

## 8. Overlap with tasks that land first

- **T-8054 landing 1:** same files, different functions (`plan_click`, `move_visit`, `click_visit`, `OpenEnd`, `add_stop_in`; `with` in ring.rs). Start after it.
- **T-7805:** only `via_slot`, in B, and vias_tests.rs. **T-8125:** only vias_tests.rs.
- **T-7783** comes after this one and builds on `insert_via`, `insert_stop` and `remove_via`, which don't change.

## 9. Edit time and worked-out state

- No whole-world scan, no skipped cache, no whole-save work. `place` does less per call than today.
- A trial order that puts a one-way waypoint the wrong way was dropped at once and now costs one failed route search. Only lines with a waypoint on one-way track have these. `edit-work.mjs` decides.
- B: each waypoint already in a hop is one more place to price. Hovers can pause. A click can't, so the report gives its work at 4 and at 8 waypoints.
- Worked-out state: none added, one stored flag (`against`) gone.

## Production files

**Landing A**
- `trainworld/sim/src/track/circuit.rs#place#find_hop#hop_between#Hops#Ground#vias_along#set_runs#stood#insert_stop#grow_stem#relaid#stored#against#circuit` (`find_hop` is new)
- `trainworld/sim/src/track/ring.rs#recut`
- `trainworld/sim/src/track/vias.rs#vias_fit`
- `trainworld/sim/src/track/net/edit.rs#write_line_with_service`
- `trainworld/sim/src/track/save/migrate_runs.rs#hop_of_stops`
- `trainworld/sim/src/track/wasm/lines.rs#single_lap#close_way#set_line_one_way#edited_stops_in`
- `trainworld/sim/src/track/wasm/platforms.rs#settle_edit#nearest_runs#finish_line_edit#commit_order_with`
- `trainworld/sim/src/track/wasm/slot_price.rs#new`
- `trainworld/sim/src/track/wasm/route_search.rs#turn_data`
- `trainworld/sim/src/track/wasm/mend.rs` (the one-lap repair, about line 99)
- `trainworld/sim/src/track/wasm/vias_tests.rs#waypoints_keep_their_place#t6040_one_way_waypoint_moves_on_reverse_or_refuses`
- `trainworld/docs/track-and-service.md` ("Waypoints"), `trainworld/docs/track-rules.md` (R52's code cell)

**Landing B**
- `trainworld/sim/src/track/vias.rs#MAX_HOP_VIAS`, `trainworld/sim/src/track/net.rs#Issue`
- `trainworld/sim/src/track/wasm/vias.rs#put_line_via#ViaSlot#via_slot#via_places`
- `trainworld/sim/src/track/wasm/click_path.rs`, `trainworld/sim/src/track/wasm/copy.rs` (the `ViaFull` arms), `trainworld/sim/src/track/wasm/vias_tests.rs` (the test ending in `ViaFull`)
- `trainworld/app/src/game/issues.ts`, `trainworld/app/src/map/stopMarkers.ts#addWords`, `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`
- `trainworld/docs/track-and-service.md`, `trainworld/changelog/next.json` (one item)

## 10. Done when

- **A, no new test function:**
  - `waypoints_keep_their_place`: the two rows change, and three cases are added: a stand-in that becomes its own stop, two waypoints turned round together keeping trip order, and a repeated A-B pair with a stop taken out.
  - `t6040_...`: the one-way loop's turn applies and the waypoint stays on the line. If trains find a way through by reversing instead of the line breaking, say so in the report.
  - The One way test (vias_tests.rs, about 699-737) passes unchanged.
- **B:** the `ViaFull` test instead puts a fifth waypoint in, and its hover and click agree.
- **Both:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, no other expected value changed. `node trainworld/checks/edit-work.mjs <tree> --saves typical`, then `--saves big`, against master in the same run. Typecheck and gates.
- **A also:** `held-saves.mjs` against master, since loading old saves uses the new lookup.
- **One game run each.** A: a loop with a waypoint each way, set One way, undo, open it, undo. B: five waypoints between two stops, one picture. If it can't be played in 2 runs, stop and report the shape you need.

## 11. Estimate and builder

A 75 min, B 25 min. T-8031, a plain clean-up (+90 -148), took 23 min; T-7993, a waypoint fix (+99 -96), took 203. A sits between them: a short rule, but a mistake is quiet, so the probe matters most. Opus for A, as for T-8050 and T-8054; the brief's usual track builder is fine for B.

VERDICT: simplest

### Critical Files for Implementation
- C:/Users/anita/projects/maps/trainworld/sim/src/track/circuit.rs
- C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs
- C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs
- C:/Users/anita/projects/maps/trainworld/sim/src/track/save/migrate_runs.rs
- C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias_tests.rs
