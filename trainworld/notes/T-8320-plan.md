# Laying bus stops (T-8320, with T-8727), planned 2027-01-01 against master 5b4069e1d, places checked again on e712a47eb (one line moved)

**Call made mid-build, 01-02 01:39 (orchestrator, answering busstops's question 1):** A, and good that you asked: both lines test bringing the old list back, which the approved plan ends. Make them say the new rule, don't only drop them. (1) bus_tests: copy_line is checked on the Manual stops as you say, before any Auto; then a new step: set_bus_spacing(b, 0.0), read stations_of(b) on Auto, keep_bus_stops(b), and stations_of(b) is the same list: a station's stop stays at that station. (2) loop_tests: set_bus_spacing, then keep_bus_stops moves no stop (places before and after are equal), then set_bus_hand leaves the ends and the half way stop, and one undo brings the kept ones back. List both as changed expectations, old and new, in the report. Any further one comes to me. Question: "Deleting hand_kept breaks two more test expectations beyond the two named in the plan: (1) bus_tests.rs:2124 in a_bus_stop_stays_at_the_station_it_was_placed_at runs set_bus_spacing(b, 0.0) then set_bus_hand(b) and expects stations_of(b) and copy to still be [st[1], near[1]]; (2) loop_tests.rs:131-134 in stops_by_hand_on_a_ring_add_and_go runs set_bus_spacing(b, 0.0) then set_bus_hand(b) and expects (1000, 3000) to come back. Options: (A) update both to the new rule (in 2124 drop the Auto-and-back line so it tests copy_line on the Manual stops, and in loop_tests:131-134 assert set_bus_hand cle"

**Call made mid-build, 01-02 01:55 (orchestrator, to busstops):** Opus reviewed landing A: artifacts/trainworld/review/busstops-T-8320-code-written-20270102015256168546-opus.md, read it whole. All five are settled like this. The rule stays: choosing Manual moves no stop you see. (1) Store Near only where it stays on the street, else Exact, through the rule try_put_bus_stop and store_hand_stations already follow, shared and not copied; test with a kept stop 80 m from a station. (2) On road the route runs over twice, keep the way-out stops only, which then serve both passes, as a stop placed by hand there does (T-3123). The return stops may move a little: that is the one exception, write it in track-and-service.md and the plan; test with the review's asymmetric case (a station on the loop): no stop visit more than Auto has, none doubled. (3) Both ends are stored as Auto shows them: at the station it shows, else on the street (Exact), so Manual can't work them out again; test with a route that starts 100 m from a station and passes it closer later. (4) The button also drops the boarding only and disembarking only marks of the stops it deletes, and keeps those of the stops that stay; one helper for it and remove_bus_stop; test. (5) Accepted as it is: one sentence in track-and-service.md that on Manual a stop draws riders from up to 400 m, also beside a station, so riders can change a little without a stop moving. Write each new test first and see it fail. If one of them needs more than about 40 lines in bus.rs, stop and tell me. Then the whole list: check, the bus and loop tests, held-saves, edit-work typical, typecheck, gates, and one game look with a picture of the button in the bus panel (put it in artifacts/trainworld/scratch/busstops/ in the main checkout if you may, else in the tree). No test --full.

**Call made mid-build, 01-02 02:42 (orchestrator, to busstops):** The second Opus review (artifacts/trainworld/review/busstops-T-8320-final-20270102023242626588-opus.md) showed that the plan itself was not exact enough, so it was settled anew: read the section 'Landing A, after two reviews' in C:/Users/anita/projects/maps/trainworld/notes/T-8320-plan.md (the main checkout's copy; your tree has an older one, copy this one over it). It wins over everything earlier, also over points 2 and 3 of the 01:55 call at the top. Build exactly that: a kept stop holds its road metre only where the stops would otherwise differ from Auto's; an end stays as stored and changes only where Manual would put it elsewhere; one shared function switches to Manual for the button and for keep, and drops the marks of stops that go; the save blocks and both level names as written there. About three quarters of your code stays. Its test table first, each case seen to fail where it should. Then the same checks as last time, with held-saves and edit-work typical, and one more: on the Belgrade and the Sao Paulo bus saves, turn every bus line from Auto to Manual by script and count the lines whose stops differ (visits, places and order): 0, or name them. No test --full. An Opus review follows.

From `T-8320-design.md` (played; Anita 01-01: yes to all six, "though we should prob have a way to quick delete all stops except the endpoints"). Change numbers are the design's. Planned by reading; nothing was built. Fixes from `T-8320-check.md` are in.

**To know first**
- **Going to Auto and back no longer brings your last Manual stops back** (T-2939 did). Manual now starts from the stops you see, and undo still brings back the old ones. Keeping both would make stops jump on the click.
- **Taking out a stop never moves the road.** In Edit route a click on a stop leaves a bend there, and a click on the bend deletes it as today. The design didn't say which.
- No new refusal and no goal changed. Old lines don't move: their points have no stop mark.

## 1. The rule
**A bus stop is where you put it. A line's own stops are stored in one place: on Auto as marks on the route's points, on Manual as the list of placed stops. Changing a stop the game placed turns the line to Manual, with every other stop where it was.**

- On Auto and with a set spacing, a marked point is always a stop, and the game fills only between marks: a gap of 800 m or more gets a stop about every 400 m (rounded down beside a mark, so 1.4 km has 4 stops in all), or the player's spacing.
- On Manual no point has a mark. Choosing Manual moves the marks and the game's stops into the list; a redraw of a Manual line moves the marks of newly clicked points into it.
- Two marks within 50 m (`HAND_GAP_M`) are one stop. A mark within reach of a station is that station's stop, as a placed stop is.

Why nothing simpler works: without a mark on the point, Auto can't know a click from a bend, and old lines would all move. Storing clicks as placed stops on Auto too would give Auto two lists to agree on.

Derived state: none new. Edit time: the same one plan of the line for each edit; no new pass over lines.

## 2. Landings

| # | Change | What | Minutes | Builder |
|---|---|---|---|---|
| A | 5 and T-8727 | Manual keeps the stops. A button deletes all but the ends | 45, and 60 for "Landing A, after two reviews" | Neon |
| B | 1 | A click is a stop | 90 | Astra |
| C | 2 | A drag moves a stop | 90 | Astra |
| D | 3 | In Edit route a click adds or takes out a stop | 45 | Neon |
| E | 4 | Delete takes out a stop | 30 | Neon |
| F | 6 | Roads with separate sides | own plan, 60 to plan and 90 or more to build | Opus plans it, the builder is settled there |

One after another, since B, C and D share `busDraw.ts`. A to E can go out in any round. A starts once T-8318, T-8607 (`clockEdits.ts`, `net.rs`, texts) and T-8769 (`protocolEdits.ts`) are on master, C after the speed rule (T-8317 changes `bus_quote` too).

**A.** (How a kept stop and the ends are stored: "Landing A, after two reviews" below, which wins.) Two actions in the simulation. `set_bus_hand` keeps its name and starts with none, which the button sends (today's behaviour, so its 36 test calls stand). A new `keep_bus_stops` starts from the stops shown, which choosing Manual sends. There, each stop of the line's plan between its ends becomes a placed stop at its own place: a station's at that station, any other as `Near`; the one direction a stop serves is kept. `hand_kept` goes. The button works on a line already on Manual too, where the start comes back if it had been taken out. One undo step, free, no question asked first. A loop keeps the one stop it needs between its ends (T-3123).
Where: bus line panel, Stops, under Auto / Manual, in both modes, only while there is a stop between the ends. Same look as Edit stops.
Tests, as cases in `bus_tests.rs` `stops_by_hand_clear_the_automatic_ones_and_keep_through_undo_a_redraw_and_a_save` and `loop_tests.rs` `stops_by_hand_on_a_ring_add_and_go` and `stops_by_hand_on_a_route_that_loops_back_serve_the_way_out_both_ways`: Auto to Manual moves no stop; the button leaves two stops and undo brings back every one. The parts of `stops_by_hand_clear...` and `first_off_clears_when_start_is_a_stop_again_or_leaving_manual` that expect the old list back (`hand_kept`) change to the new rule.
**B.** A new bit, `K_STOP` = 16 (1, 2, 4 and 8 are taken), on the points the tool sends for a click. `plan_by` puts marked points in `fixed` before the gaps are filled. Shift click sends a point with no mark. `set_bus_hand` and `set_bus_route` move marks to the list as in the rule. In the tool, a stop has the big dot and a bend a small one; the bar and the tag both count stops.
Save: the bit sits in the route's existing point bytes. A build without it would open the save and lose the clicked stops without saying so, so it needs `sim/save-levels/T-8320-clicks.level` (A has `T-8320.level`), no new block. A mark goes into the list by A's step, with its metre where it needs one.
Tests, in `stop_spacing_is_one_undoable_edit_kept_through_a_redraw_and_a_save`: five uneven clicks give five stops there; 700 m and 1.4 km gaps; a set spacing; two clicks 30 m apart; the bit survives a save. In `a_feeder_bus_stops_at_the_station_it_reaches_and_runs_at_its_speed`: a click by a station. In `stops_by_hand_clear...`: a Manual line extended by two clicks gains two stops.
Real saves, once, by a scratch script on the built WASM (`artifacts/trainworld/scratch/busdesign/extract.mjs` opens a save and lists every stop): every stop where master has it on `artifacts/trainworld/perfbench/saves/belgrade-df9whrkk-r1-converted.save` and `artifacts/trainworld/perfbench/saves/sao-paulo-buses-day207.save`.
**C.** The redraw edit gets a list of stops to take out (`off`), so moving is one edit: a marked point where the stop was dropped, and its old place in `off`. The quote takes the same list, so the preview is the sim's answer. If `off` names a stop the game placed, the line turns to Manual first. A moved stop keeps its one direction where the road still runs that way.
With no tool on, the press and drag open Edit route as they do today, now carrying the stop. In stop editing the same drag does the same, and saving or Esc returns to stop editing. Dropped on the same street the road doesn't change; on another street the route follows. Dragging the road between stops still bends it.
`set_bus_route` and `bus_quote` each get the list as one more argument. Callers to change: about 40 in the Rust tests (an empty list), `checks/incremental-state-rows.mjs:267`, `clockEdits.ts:383`, and for the quote `clockDemand.ts` `busQuoteLL`, `clockQueries.ts:134`, `protocolEdits.ts:690`, `busDraw.ts:454,1197`.
Tests, in `undoing_a_redraw_puts_the_stops_back_where_they_were`: a clicked stop and a game-placed one moved 150 m, the others stay, one undo step. In `an_exact_stop_beside_a_station_stays_a_plain_stop_through_a_redraw_and_a_save` one at a station, and in `bus_stop_only_survives_station_build_brt_redraw_and_copy` a one direction stop.
**D.** Not extending, a click on the road puts a marked point there; on a stop, clears its mark or adds it to `off`. While extending, a click on the road still adds at the active end.
**E.** `deletePick` gives the stop under the pointer, if it is between the ends; an end and the road give the line, as today. `remove_bus_stop` on a line not on Manual turns it to Manual first. The Delete key on a selected bus stop does the same (`main.ts`, beside a selected station's).
Test, in `stops_by_hand_clear...`: a stop taken out of an Auto line leaves the rest where they were.

No landing adds a `#[test]` function: bus tests count as track tests that no rule names, and that count may only go down. The cases above go into the tests named. The fixtures are theirs (`api`, `rail`, `by_hand`). If a game run doesn't show the case in two tries, stop and report the shape it needs.

Checks: Rust tests in A, B, C and E (`agent_cargo.py test --full` in B and C, as stops and riders change); typecheck in all five; one game run each in B, C and D; one screenshot in A and E. The landing's figure diff must be empty for A, and for B on saves with no newly drawn line.

## Landing A, after two reviews
Settled 2027-01-02 from both Opus reviews and the code in tree `busstops`. It replaces points 2 and 3 of the 01:55 call (way-out stops only; both ends stored).

**Rule: choosing Manual gives the same stops at the same road metres as Auto. Where a point alone can't say that, the stored stop also holds its road metre.**

1. **Metre.** `HandStop` gets `metre: Option<f64>`, rounded as an f32 as `way` is. None: every pass over its point, as a stop placed by hand today (T-3123) and as in every old save. Some: the one visit at that road metre.
   - Read in one place, `HandRoute::passes_of`: its `points` are the metre alone where there is one, else `on_route_at`. `places`, `hand_stops`, turning and removing follow from it.
   - `keep_bus_stops`: take the plan's stops between the ends, station stops too, by dot (same `at`, within `SAME_POINT_M`). Try the dot with no metre; if `places` gives exactly the dot's visits (within 1 m), store that. Else store one stop per visit with its metre. `street_at` runs on what is stored. The skip at `wasm/bus.rs:273` goes. So an ordinary line stores no metre.
   - `placed_as`: a stop with a metre counts as having made every stop at its dot, so one click takes out the dot, both ways.
   - A redraw (`set_bus_route`, and `bus_quote` so the preview agrees) moves the metre through one helper in `bus.rs`: of s, s + d, len - s and len - s + d (len the old length, d how much longer the new one is), the first whose point on the new route is within 1 m of the old. None fits: no metre, so it serves every pass as if placed by hand. Accepted.
   - Why not a pass number: `on_route_at` counts a straight street driven out and back with few points as one pass, and changing that would add visits in old saves. Why not "drop a way-back stop where a way-out stop serves it": where the gaps differ each way it still loses or adds a visit, and B, C and E turn lines to Manual too. B's marks go into the list by the same step. F is unharmed: None serves both sides of the road.
2. **Ends.** An end stays as it is stored; it changes only where Manual would put it somewhere else. `end_stations` of the line before and after the switch: an end that differs is stored as it was before, its station or `Exact` for the street. So `Near` stays `Near` and a blueprint station stays stored, with no case of their own. `set_bus_spacing` turns `Exact` ends back to `Near`. The button goes through the same step (today it can move such a start to a station).
3. **A crossing stop under 50 m along the road from a station's stop** goes on Manual: accepted, one sentence in `track-and-service.md`. The metre doesn't remove it. It is the only stop that can go.
4. **Save.** New block `LBV1` right after `LBW1` and shaped like it (line, count, then the stop's place in `LBH1` and the metre's f32 bits), written only when a stop has a metre. `sim/save-levels/T-8320.level`: first line says `LBV1` gives the road metre of a placed bus stop that is for one visit and `LBY1` can hold 4294967295, an end kept on the street; second line `blocks: LBV1`. Update the comment at `save.rs:142-145`. B's file is `T-8320-clicks.level`.
5. **Marks.** One private function in `wasm/bus.rs` makes the switch for `set_bus_hand` and `keep_bus_stops`: plan before, the new list, `spacing` 0, `first_off` false, ends as in 2, plan after, `drop_gone_only`. `remove_bus_stop` keeps its call to `drop_gone_only`. A redraw keeps `redrawn_only`. A spacing change leaves marks alone as today, or stepping through spacings would lose them.

**Tests**, as cases in the tests named; compare stops by road metre (within 1 m) and station. Kind 3 is a clicked point on a road, so road metres are drawn metres.

| In | Route | Auto | Manual |
|---|---|---|---|
| `loop_tests` `..._loops_back_serve_the_way_out_both_ways` | side street, kind 3: (0,0) (1000,0) (1000,150) (1000,0) (3000,0) | 9 stops, every 412.5 m from 0 to 3300 | the same 9, also after save and load, and drawn again with the points reversed. Last point moved to (3400,0): 0 to 2887.5 as before, then 3700. First point moved to (-200,0): 0, then each of the 7 at 200 more, then 3500 |
| same | crosses itself, kind 3: (0,0) (2000,0) (2000,900) (1000,900) (1000,-400) | 14 stops, every 400 m from 0 to 5200; the one at 4800 is on the crossing | the same 14, none at 1000 |
| same | straight out and back, kind 3: (0,0) (2000,0) (0,0) | 11 stops, every 400 m from 0 to 4000 | the same 11; taking out the dot at (400,0) leaves 9 |
| same | its lopsided loop (`asym`) | 31 stops | the same 31 (was: no more than Auto, 200 m apart). A way-back stop set to boarding only on Auto keeps its mark |
| same | its first route, 2 km out and a 1 km square | 25 stops | the same 25; taking out the dot at (1000,0) leaves 23 |
| `bus_tests` `a_bus_stop_stays_at_the_station_it_was_placed_at` | its `hook` | starts on the street | the same after `keep_bus_stops`, and after the button alone. Back on Auto, a station built at (4000,130): one stop at the start, that station's |
| same | straight, kind 3, ending on the street at (3000,0); after Manual a station is built at (3000,60) | back on Auto: one stop at the end, the station's | one stop at the end, the station's |
| `bus_tests` `a_redrawn_bus_route_keeps_the_ends_left_in_place` | its constructed line redrawn to a blueprint station, Manual chosen before `drawn` is constructed | | ends at `drawn` once it is constructed |
| `stops_by_hand_clear_...` | (0,0) (3000,0), kind 3; a station at (1000,150); a Manual line crossing at x = 1020 | stops at 1000 (station) and 1020, the second boarding only | 1000 stays, 1020 and its mark go |

Write each first and see it fail. If a route doesn't give the Auto stops listed, stop and report. Also `held-saves` once, since the save changes.
**Files beyond the first list:** `save.rs`, `save/blocks/mid.rs`, `save/blocks/early.rs` and `bus/tests.rs` (one `metre: None` each), `net/append.rs`. About 60 minutes.

## 3. What the player sees (drafts)
- A: **Delete all stops except the ends**
- B: bar "New bus line: 3 stops"; on a phone "Add a stop here" for "Add this point"; tag on the road while drawing "Shift click for a bend with no stop"
- C, D: over a stop "Drag to move" and "Click to remove stop"; over the road in Edit route "Click to add a stop" and "Drag to bend the route" (for "Drag to add a point")
- E: "Remove stop"
- Changelog: "clicks while drawing a bus line are stops", "drag bus stops to move them, or delete them one by one", "switching a bus line to Manual keeps its stops", "delete all of a bus line's stops except the ends with one button"

## 4. Roads with separate sides (F)
Its own plan, after E has been played. To settle there: how the tool finds the other side (`roadGraph.ts`, 4 to 40 m away and parallel); that the line then is a loop in the sim while the panel must not say "Lap" or "One way"; Edit route showing each point once; one click for both sides; a street with no separate sides still gets one stop for both ways.

## 5. Readers (grep on master)
- Point bits: `bus.rs:33-39` owns them. Masked reads, so a new bit changes nothing: `bus.rs:83,1554,1583`, `net/paths.rs:273`, `busDraw.ts:254-260,544`. Written whole: `busDraw.ts:125,366-383`, `wasm/bus.rs:513`, `save/blocks/early.rs:135`. `busDraw.ts:260` keeps only the road bits when a route is opened again, so `begin` reads the mark at each corner.
- `hand_kept`: `bus.rs:324,349,375,379,383,1046,1054`, `net/append.rs:104`, `net.rs:686`, `wasm/bus.rs:119,149,169,243`. Never saved.
- `set_bus_hand`: `clockEdits.ts:391`, and tests. `set_bus_route`: `clockEdits.ts:383`, `checks/incremental-state-rows.mjs:267`, and tests. `bus_quote`: `clockDemand.ts:781`, through `clockQueries.ts:134`. `remove_bus_stop`: `wasm/bus.rs:435`, called for `busHandStop` in `clockEdits.ts`.
- What the page shows ahead of the sim: `busAhead.ts:60-61`. On `busHand` the stops now stay, so it is right as it is; the button needs its stops cleared there.

## Deletes
`hand_kept` and everything that carries it (A). The even spread over clicked points and the second kind of dot (B). Track rules: none added, none removed.

## Not asked for (out of the build until yes)
- Should a right click on a stop let you choose the side it serves, as shift click does in stop editing?

## Production files
- `trainworld/sim/src/track/bus.rs#BusRoute#HandStop#HandRoute#passes_of#placed_as#store_hand_stations#plan_by#spaced_stops#K_CORNER#K_STOP` (`K_STOP`, and `keep_bus_stops` below, new), `trainworld/sim/src/track/net.rs#*`, `trainworld/sim/src/track/net/append.rs#*`
- `trainworld/sim/src/track/wasm/bus.rs#set_bus_hand#keep_bus_stops#set_bus_spacing#set_bus_route#bus_quote#remove_bus_stop#put_bus_stop#try_put_bus_stop#drop_gone_only`, `trainworld/sim/save-levels/T-8320.level` (new), `trainworld/sim/save-levels/T-8320-clicks.level` (new)
- `trainworld/sim/src/track/save.rs#*`, `trainworld/sim/src/track/save/blocks/mid.rs#*`, `trainworld/sim/src/track/save/blocks/early.rs#*`
- `trainworld/app/src/map/busDraw.ts#*`, `trainworld/app/src/map/busStops.ts#*`, `trainworld/app/src/map/busStopPick.ts#*`, `trainworld/app/src/map/busAhead.ts#*`, `trainworld/app/src/map/tools.ts#*`, `trainworld/app/src/map/toolDelete.ts#deletePick#deleteTag`, `trainworld/app/src/game/remove.ts#*`
- `trainworld/app/src/workers/protocolEdits.ts#*`, `trainworld/app/src/workers/clockEdits.ts#*`, `trainworld/app/src/workers/editTraits.ts#*`, `trainworld/app/src/workers/clockDemand.ts#busQuoteLL`, `trainworld/app/src/workers/clockQueries.ts#*`, `trainworld/app/src/main.ts#*`, `trainworld/app/src/game/world.ts#*`, `trainworld/app/src/map/buildSound.ts#*`, `trainworld/app/src/ui/inspector/BusInspector.tsx#*`, `trainworld/app/src/ui/ToolNotes.tsx#*`, `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-building.md` (the click table, "Drawing a bus line"), `trainworld/docs/track-and-service.md` (6.7), `trainworld/wiki/buses.md`, `trainworld/changelog/next.json` (through `tools/changelog.py`)
- Tests: `trainworld/sim/src/track/bus/tests.rs`, `trainworld/sim/src/track/wasm/bus_tests.rs`, `trainworld/sim/src/track/wasm/loop_tests.rs`, `trainworld/sim/src/track/wasm/keeps_tests.rs`, `trainworld/sim/src/track/service/inactive_tests.rs`, `trainworld/checks/incremental-state-rows.mjs`, `trainworld/app/src/map/busStops.test.ts`

VERDICT: simplest
