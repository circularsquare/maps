# Cable cars, after Anita's first line: default headways per mode, cabin gauge, uneven riders, rings, color, no "Hills +0.0x" (plan, 12-28)

**Call made mid-build, 12-28 22:20 (orchestrator, answering t8212's question 1):** Run both here at the end, once each, at their own default claims (3): the core ledger makes them wait until there is room, and that is all my cap of 2 was for. Forget the cap from here on. Question: "T-8212 changes cleanNewHeadways via its save keys so the brief requires agent_cargo.py wasm and held-saves.mjs --landing. agent_cargo.py WANT is 3, held-saves defaults to 3 and the brief caps at 2. Is the launcher already capping these to 2 or should the orchestrator run those at landing? I would run both here if capped."

**Call made mid-build, 12-28 22:29 (orchestrator, answering t8212's question 2):** Defer it: an empty new line takes no default until its first stop gives the mode, then takes that mode's default. It is Anita's rule for lines (the first stop decides, and a line whose stops are all gone is as good as new). Two conditions: the default is applied in one place, so withKindHeadways goes or becomes that place rather than living beside it; and counts the player typed before the first stop stay. If a mode has no default set, it takes what a new line of that mode gets today, never another mode's. If this needs a sim change or more than about 40 lines, stop, keep the plan as it is, and give me the follow-up as a line. Question: "Found a gap in the approved readers: lineActions starts New line empty as train, then adds stops. withKindHeadways switches only if BOTH defaults exist. So setting only cable then drawing another cable from Lines leaves it on zero counts, and setting only train can transfer to cable. I propose deferring default on empty addLine until the first stop gives a mode, preserving custom counts and existing edits via set_line_row_headways_with_edit. Alternative keep plan unchanged and file followup. Which?"

**Call made mid-build, 12-28 22:44 (orchestrator, to t8212):** The cable cars look right in the pictures, and the default per mode is what Anita asked for. Two reviews found points to mend; Opus's is artifacts/trainworld/review/t8212-opus.md, all six are worth doing, each is small: (1) one rule at a line's first stop: headways that are all zero, or equal to any mode's default, count as untouched and are replaced by the default of the mode the stop gives; anything else is the player's. That covers copying an empty line, an older save with an empty line, and a line emptied by deleting its last station, without touching those paths. (2) On the counts branch also require that there was no old mode with a default: picking High speed on a line the player stopped must not start it. (3) Use set_line_row_headways_with_edit again, for the zero counts too, so the crossover offer survives. (4) TrainStops.tsx works out who gets on from the true loads. (5) lineKind gives null without stops, so an empty line's schedule shows no default block. (6) Hash the departure to the whole second. Then Neon's point 1 in artifacts/trainworld/review/t8212-T-8212-final-20261228223909839965-neon.md (shownLoads near a band's edge). A case for 1, 2 and 3 in the existing tests; one game run for 1 (delete the last station, then a train station first) and no other. Typecheck, gates, the three tests, then report, Fate: done.

**Call made mid-build, 12-28 22:46 (orchestrator, answering t8212's question 1):** Neither: no sim change, and no zeros in Headway mode, since a line without a default must look like any new line of its mode (Trains, all 0). Use the _with_edit call where a default is set, which is the case Opus describes, and keep the plain counts call where there is none. The offer is then lost only when a line moves from a mode with a default to one without at the same edit that would offer a crossover: rare, accepted. One line about it in the note. Question: "T-8212 review 3: set_line_row_headways_with_edit with zeros gives zero service in Headway mode, not Counts (schedule.rs always writes auto: Some). There is no counts setter preserving offers. I would follow your explicit instruction and pass zeros to the existing headways helper for reset, keeping it app-only. Do you instead want a sim change to switch back to Counts while preserving offers?"

**Call made mid-build, 12-28 22:56 (orchestrator, to t8212):** Both second reviews pass; well done. One small thing before it lands (Opus's point 7, artifacts/trainworld/review/t8212-opus-2.md): a player who switches an empty line to Headway without typing any, where the mode has no default, is put back on Trains by the first stop; master kept Headway. At the first stop, leave all-zero headways alone when the new mode has no default (with a default they are still replaced). One row in newHeadway.test, typecheck, that test, gates; no game run. Commit nothing. Then report in five lines, Fate: done.

New modes planning session. Task T-8212. From reading master on 12-28; nothing was run. [R] read in the code, [I] inferred, check first.
App only: no Rust, no price, no trip figure moves. The round station and the wire's loop are the other plan, notes/T-8213-plan.md (T-8213).

**Anita, 12-28, having built two:** "i set the default headways to 15s/30s/1m/3m for a cable car line. i wanted it to only apply to cable car line. then i
made a train line and it adopted those default headways. it should be per mode" / "why does it look mostly full when it has 3/10 riders?" / "it looks a
little weird how every car has exactly the same number of riders. would be nice if we could add a little fake jitter" / "we say 'hills +0.0x' lets just
not show that" / "lets make the 1km reference ring aroudn the station as you place it 500m".

## 1. Default headways per mode (a bug)
- Cause [R]: defaults are kept for five kinds, `rail`, `tram`, `fast`, `bus`, `ferry` (`NEW_HEADWAY_KINDS`, `workers/saveFile.ts`), and `headwayKind`
  (`game/trainTypes.ts`) puts every mode it doesn't name into `rail`. So cable car, monorail and rubber-tired metro share the train's, and maglev shares high speed's.
- Rule: **one default per mode**, `TransitMode` (`game/transitModes.ts`). Train, Metro and Intercity stay one, since they are picks on one line. `headwayKind`
  becomes a table over `TransitMode`, checked by the typecheck, so a new mode can't fall into the train's again; it takes the mode from `LINE_TYPE_OF` and `modeOfLineType`.
- Saved keys stay for the five (`train` is `rail`, `hsr` is `fast`) and gain `monorail`, `rubberTyred`, `maglev`, `cable`. An older build opens such a game from its own
  saves (`cleanNewHeadways` drops what it doesn't know) but refuses it as a shared save (`game/sharedSave.ts` 72 takes only the keys it knows). Accepted: only a page
  not reloaded since the update is an older build. This build opens every older save, own or shared.
- Readers: `railKind` and the new line's `wanted` (`workers/clockEdits.ts` 200, 428), `withKindHeadways` and `copyLine` there, `newLineRows` (`workers/clockDemand.ts` 750),
  `lineKind` (`game/newHeadway.ts`), `KIND_TITLE` (`ui/inspector/schedule.tsx`).
- No conversion: a default already set stays the train's (or high speed's), and the four new ones start unset, as in a new game. In her own game the train
  default now holds the cable's headways; she sets it again from a train line.

## 2. The cabin's gauge
- Cause [R]: `TRAIN_VS` (`map/rendererShaders.ts`, "T-2186: half full at seats") fills to half at the seats, to the end at the rated load, then a second band to
  crush. A cabin is 10/240 of a car, so it counts as 1.8 seats and 6.7 rated, and 3 riders fill 62%.
- Rule: a cabin's riders all sit, so its gauge is riders over 10, straight. 3 of 10 fills 30%. Full keeps the red edge. `cabin` is already a variable in that shader.
- One function beside `capacity` in `game/boarding.ts` gives a line's vehicle its room, `vehicleRoom(st)`: seats, rated and crush as now, and all three 10 for a line of type `"cabin"`. The train
  panel (`ui/inspector/TrainInspector.tsx`) takes it, so 3 or 7 of 10 says "Seats free" (now "Standing" and "Crowded") and the bar has no marks in it. Its `state` asks for full first,
  or 10 of 10 would say "Seats free".
- Trains, trams, buses and boats keep theirs. The trip model's crowding stays as it is too (it starts at 1,400 riders an hour each way on a cable).

## 3. Uneven riders
- Cause [R]: riders arrive evenly, so every cabin 12 s apart takes the same share.
- **For show only: the page keeps the true loads and makes the shown ones beside them.** Where `map/rendererTrains.ts` puts an hour on screen (before `trainStands`), not in `readBoardHour`, which the clock
  worker's money calls too: `drawn = { ...board, loads: shownLoads(...) }`, the same shape, so `tripLoad` and `trainStands` read either.
  | Reads `drawn` | Keeps the true `board` |
  |---|---|
  | the gauge's texture, `trainStands`, the hover (`networkTips.ts`), the train panel's riders and bar, its next stops (`TrainStops.tsx`) | the panel's "typical" average (at a last stop it averages the stands, which are shown ones: accepted); `stationLife.ts` (faces and sounds of riders getting off, or some would get off where nobody does); money, crowds, every statistic |

  `stationLife.ts` takes one number from the stands, the riders a train leaves its last stop with when they stay on: it reads the next trip's true load there (`nextTrip`, as `trainStands` does).
- For a trip with true load L on a stretch: `L + z * a`, `a = min(1.5 * sqrt(L), L - lo, hi - L)`, `z` from -1 to 1 from a hash of line, run and departure time from the epoch. `lo` to `hi` is the
  band L is in, from `vehicleRoom`: 0 to rated, rated to just under the full mark (crush - 0.5), or full, where nothing is added. So **a shown number never turns a vehicle Crowded or Full, nor back**, and agrees with the crowding dots
  and the Traffic view. The number is the same at every reload; a trip is up or down for its whole way; the average stays. A cabin has one band: 3 of 10 becomes 1 to 5.
- **Every vehicle, with no test on the mode**: a bus of 12 becomes 7 to 17, a train of 400 becomes 370 to 430. Asked whether buses and trains should get it too, Anita, 12-28: "oh yeah i
  would do random rider numbers for vehicles."
- Work: one pass over the hour's loads when they go on screen, linear, as the texture's own upload. No timing.

## 4. No surcharge row that adds nothing
- `terrainFact` and `waterFact` (`map/trackTagRows.ts`) return null at `scale` 0, and the price breakdown (`ui/Blueprint.tsx`, `adds`) skips a surcharge of 0. For any
  kind of track; the cable is the one with 0.

## 5. Rings while placing
- `stationRings` (`map/stationTool.ts`): a cable car station gets the tram stop's pair, 0.5 and 1 km (0.5 and 1 mi), in place of 1 and 2. One small function gives the
  step from `stationTrack`'s spec, for both.

## 6. Raspberry
Anita, 12-28: "i thought we were making cable cars like raspberry colored. i did like that color. lets do that. i know its a bit similar to car but it's on the left side of
the walk color and all the ther transit modes so i think its fine. maybe just a tad bluer than what we initially did." The first mockup (`modes_sheet.py`) had #b5588a.
- `MODE_ICON_COLOURS.cable` (`game/palette.ts`): #2186a4 to **#b15994**, the mockup's color 7 degrees bluer.
- `TRANSIT_COLOURS.cable` (`game/transitModes.ts`): #32adc8 to **#c53998**, the mockup's hue 5 degrees bluer, as strong as the other bar colors. It is 16.5 or more from both
  car reds and 13.7 from the bus's purple (OKLab x100). The file's rule is 15; lighter shades that keep it look pink, and the two stand at opposite ends of the transit part. Say so in the comment.
- `TRANSIT_TYPES`: `cable` moves to the front, so in every mode split bar it stands left of the other transit modes and farthest from car. Nothing else moves: the lists' order is `modes.ts`'s, and
  `noShares`' arrays never leave the file. The comments over both tables say why cable is outside the teal to purple run.
- Lines keep their own colors. Picture: `artifacts/trainworld/scratch/t7581/cable/cable-colors-1.png` (`colors.py`).

## Strings (new, for the list): the schedule panel's heading over a line's default
"Headways for new monorail lines", "Headways for new rubber-tired metro lines", "Headways for new maglev lines", "Headways for new cable car lines" (as the tram's:
"Headways for new tram lines"). No other text. Changelog: one item, "default headways are kept separately for each mode"; the rest is new in 0.6 with cable cars.

## Tests
- `app/src/game/newHeadway.test.ts`, new: a default set on a cable car line leaves a train line's unset, and the reverse; a save with the five old keys reads back the same; every `TransitMode` has its own key.
  Its top comment cites `track-and-service.md` where the defaults for new lines are.
- `app/src/game/boarding.test.ts`, new, on `shownLoads`: average kept within 1% over 300 trips; never across rated or the full mark; the same answer twice; 0 and full unchanged; the true loads untouched. Cites
  `ui-map.md` "Cable cars", which gains the rule on shown numbers.
- `trainFollow.test.ts` calls `trainStands` and stays as it is. Any other expected value that changes: stop and ask, with the test's name.

## Done when
`npm --prefix trainworld/app run check`; `npm run test:ts --prefix trainworld/app src/game/newHeadway.test.ts`, the same for `src/game/boarding.test.ts` and `src/map/trainFollow.test.ts`;
`node trainworld/checks/gates.mjs --change feature`. No benchmarks.
One game run, on a new game with trips on: a cable car line of 3 stops and a train line, both drawn the player's way, the cable partly over hills. If trips or cabins don't show in 2 runs, stop and report the shape you need.
Pictures: cabins at zoom 17 with different fills, one hover and the train panel open on the same cabin with the same number; the cable's ghost over hills with no hills row; a cable station's ghost with its 0.5 km ring; the schedule panel
on both lines; the tool bar and a mode split bar in both themes.

Docs: `ui-building.md` (rings; the ground row), `ui-map.md` "Cable cars" and how full, `track-and-service.md` where the defaults for new lines are.

## Production files
- `trainworld/app/src/game/trainTypes.ts#*`
- `trainworld/app/src/game/newHeadway.ts#*`
- `trainworld/app/src/game/newLine.ts#headwaysFor`
- `trainworld/app/src/workers/saveFile.ts#NewHeadways#NEW_HEADWAY_KINDS#cleanNewHeadways`
- `trainworld/app/src/workers/clockEdits.ts#railKind`
- `trainworld/app/src/ui/inspector/schedule.tsx#KIND_TITLE#DefaultHeadways`
- `trainworld/app/src/i18n/messages/en.json#schedule.defaultTitle`
- `trainworld/app/src/i18n/context.json#schedule.defaultTitle`
- `trainworld/app/src/map/rendererShaders.ts#TRAIN_VS`
- `trainworld/app/src/game/boarding.ts#*`
- `trainworld/app/src/game/newHeadway.test.ts#*`
- `trainworld/app/src/game/boarding.test.ts#*`
- `trainworld/app/src/map/rendererTrains.ts#*`
- `trainworld/app/src/map/renderer.ts#*`
- `trainworld/app/src/map/networkTips.ts#*`
- `trainworld/app/src/map/stationLife.ts#*`
- `trainworld/app/src/ui/inspector/TrainInspector.tsx#*`
- `trainworld/app/src/ui/inspector/TrainStops.tsx#*`
- `trainworld/app/src/map/trackTagRows.ts#terrainFact#waterFact`
- `trainworld/app/src/ui/Blueprint.tsx#*`
- `trainworld/app/src/map/stationTool.ts#stationRings`
- `trainworld/app/src/game/palette.ts#MODE_ICON_COLOURS`
- `trainworld/app/src/game/transitModes.ts#TRANSIT_TYPES#TRANSIT_COLOURS`
- `trainworld/docs/ui-building.md`
- `trainworld/docs/ui-map.md`
- `trainworld/docs/track-and-service.md`

## The check's points (notes/T-8212-check.md), all taken
Its case against every vehicle (the average drifting, a jump to Crowded, riders seen getting off where none do) is met by the true loads kept beside the shown ones and by the bands. Every vehicle is Anita's word, given while it ran.

**Left as it is, for its own task if wanted:** the simulation rates a cabin at 6.7 of 10, as a train is rated at two thirds of crush. So the crowding dots, the Traffic view and "Average load" call a cable crowded from 7 a cabin, though everyone
sits. One figure in `params.rs`, and it moves a very busy cable's trips a little.

VERDICT: simplest
