# Laying bus stops (T-8320, with T-8727), planned 2027-01-01 against master 5b4069e1d

From `T-8320-design.md` (played; Anita 01-01: yes to all six, "though we should prob have a way to quick delete all stops except the endpoints"). Change numbers are the design's. Planned by reading; nothing was built.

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
| A | 5 and T-8727 | Manual keeps the stops. A button deletes all but the ends | 45 | Sonnet |
| B | 1 | A click is a stop | 90 | Opus |
| C | 2 | A drag moves a stop | 90 | Opus |
| D | 3 | In Edit route a click adds or takes out a stop | 45 | Sonnet |
| E | 4 | Delete takes out a stop | 30 | Sonnet |
| F | 6 | Roads with separate sides | own plan, 60 to plan and 90 or more to build | Opus |

One after another, since B, C and D share `busDraw.ts`. A to E can go out in any round.

**A.** `set_bus_hand` takes what to start from: the stops shown, or none. "None" is what it does today. Starting from the shown ones, each stop of the line's plan between its ends becomes a placed stop at its own place: a station's at that station, any other as `Near`; the one direction a stop serves is kept. `hand_kept` goes. The button sends "none", also on a line already on Manual, where the start comes back if it had been taken out. One undo step, free, no question asked first. A loop keeps the one stop it needs between its ends (T-3123).
Where: bus line panel, Stops, under Auto / Manual, in both modes, only while there is a stop between the ends. Same look as Edit stops.
Tests: Auto to Manual moves no stop (a street line, one through stations, a loop, one that loops back); the button leaves two stops and undo brings back every one; a line on Manual with its start taken out.
**B.** A new bit, `K_STOP` = 16 (1, 2, 4 and 8 are taken), on the points the tool sends for a click. `plan_by` puts marked points in `fixed` before the gaps are filled. Shift click sends a point with no mark. `set_bus_hand` and `set_bus_route` move marks to the list as in the rule. In the tool, a stop has the big dot and a bend a small one; the bar and the tag both count stops.
Save: the bit sits in the route's existing point bytes. A build without it would open the save and lose the clicked stops without saying so, so it needs `sim/save-levels/T-8320.level`, no new block.
Tests: five uneven clicks give five stops there; 700 m and 1.4 km gaps; a click by a station; a set spacing; two clicks 30 m apart; the bit survives a save; a Manual line extended by two clicks gains two stops. On the two players' bus saves (Belgrade, Sao Paulo) every stop is where master has it.
**C.** The redraw edit gets a list of stops to take out (`off`), so moving is one edit: a marked point where the stop was dropped, and its old place in `off`. The quote takes the same list, so the preview is the sim's answer. If `off` names a stop the game placed, the line turns to Manual first. A moved stop keeps its one direction where the road still runs that way.
With no tool on, the press and drag open Edit route as they do today, now carrying the stop. In stop editing the same drag does the same, and saving or Esc returns to stop editing. Dropped on the same street the road doesn't change; on another street the route follows. Dragging the road between stops still bends it.
Tests: a clicked stop, a game-placed one, one at a station and a one direction stop, each moved 150 m; the others stay; one undo step.
**D.** Not extending, a click on the road puts a marked point there; on a stop, clears its mark or adds it to `off`. While extending, a click on the road still adds at the active end.
**E.** `deletePick` gives the stop under the pointer, if it is between the ends; an end and the road give the line, as today. `remove_bus_stop` on a line not on Manual turns it to Manual first. The Delete key on a selected bus stop does the same.

Checks: Rust tests in A, B, C and E (`agent_cargo.py test --full` in B and C, as stops and riders change); typecheck and one game run each in B, C and D; one screenshot in A and E. The landing's figure diff must be empty for A, and for B on saves with no newly drawn line.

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
- `set_bus_hand`: `clockEdits.ts:391`. `set_bus_route`: `clockEdits.ts:383`. `remove_bus_stop`: `wasm/bus.rs:435`, called for `busHandStop` in `clockEdits.ts`.
- What the page shows ahead of the sim: `busAhead.ts:60-61`. On `busHand` the stops now stay, so it is right as it is; the button needs its stops cleared there.

## Deletes
`hand_kept` and everything that carries it (A). The even spread over clicked points and the second kind of dot (B). Track rules: none added, none removed.

## Not asked for (out of the build until yes)
- Should a right click on a stop let you choose the side it serves, as shift click does in stop editing?

## Production files
- `trainworld/sim/src/track/bus.rs#BusRoute#HandStop#plan_by#spaced_stops#K_CORNER#K_STOP` (`K_STOP` new), `trainworld/sim/src/track/net.rs#*`, `trainworld/sim/src/track/net/append.rs#*`
- `trainworld/sim/src/track/wasm/bus.rs#set_bus_hand#set_bus_route#bus_quote#remove_bus_stop#put_bus_stop`, `trainworld/sim/save-levels/T-8320.level` (new)
- `trainworld/app/src/map/busDraw.ts#*`, `trainworld/app/src/map/busStops.ts#*`, `trainworld/app/src/map/busStopPick.ts#*`, `trainworld/app/src/map/busAhead.ts#*`, `trainworld/app/src/map/tools.ts#*`, `trainworld/app/src/map/toolDelete.ts#deletePick#deleteTag`, `trainworld/app/src/game/remove.ts#*`
- `trainworld/app/src/workers/protocolEdits.ts#*`, `trainworld/app/src/workers/clockEdits.ts#*`, `trainworld/app/src/workers/editTraits.ts#*`, `trainworld/app/src/ui/inspector/BusInspector.tsx#*`, `trainworld/app/src/ui/ToolNotes.tsx#*`, `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-building.md` (the click table, "Drawing a bus line"), `trainworld/docs/track-and-service.md` (6.7), `trainworld/wiki/buses.md`, `trainworld/changelog/next.json` (through `tools/changelog.py`)
- Tests: `trainworld/sim/src/track/wasm/bus_tests.rs`, `trainworld/app/src/map/busStops.test.ts`

VERDICT: simplest
