# Cable cars, after Anita's first line: default headways per mode, cabin gauge, uneven riders, rings, color, no "Hills +0.0x" (plan, 12-28)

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
- Saved keys stay for the five (`train` is `rail`, `hsr` is `fast`) and gain `monorail`, `rubberTyred`, `maglev`, `cable`. `cleanNewHeadways` already drops
  what it doesn't know, so an older build opens the game. Check `game/sharedSave.ts`'s own test of the field.
- Readers: `railKind` and the new line's `wanted` (`workers/clockEdits.ts` 200, 428), `lineKind` (`game/newHeadway.ts`), `KIND_TITLE` (`ui/inspector/schedule.tsx`).
- No conversion: a default already set stays the train's (or high speed's), and the four new ones start unset, as in a new game. In her own game the train
  default now holds the cable's headways; she sets it again from a train line.

## 2. The cabin's gauge
- Cause [R]: `TRAIN_VS` (`map/rendererShaders.ts`, "T-2186: half full at seats") fills to half at the seats, to the end at the rated load, then a second band to
  crush. A cabin is 10/240 of a car, so it counts as 1.8 seats and 6.7 rated, and 3 riders fill 62%.
- Rule: a cabin's riders all sit, so its gauge is riders over 10, straight. 3 of 10 fills 30%. Full keeps the red edge. `cabin` is already a variable in that shader.
- Trains, trams, buses and boats keep theirs. The trip model's crowding stays as it is too (it starts at 1,400 riders an hour each way on a cable).

## 3. Uneven riders
- Cause [R]: riders arrive evenly, so every cabin 12 s apart takes the same share.
- **One number a trip, for show only**: in `readBoardHour` (`game/boarding.ts`) or right after it, where the hour's trips are known too, before `trainStands`
  and the texture are made. The gauge, the hover and the inspector all read those loads, so they agree. The account in the simulation, money, waiting riders and
  every statistic are untouched.
- For a trip with load L on a stretch and room for C: `L + z * a`, `a = min(1.5 * sqrt(L), L, C - L)`, `z` from -1 to 1, from a hash of line, run and departure
  time. So a cabin's number is the same every hour it is read and at every reload; it is up or down for its whole trip; never under 0 or over C; the average
  stays; a full one stays full. 3 of 10 becomes 1 to 5.
- **Cabins only**, by the line's own type (`"cabin"`), never by size. Anita asked about cabins ("it looks a little weird how every car has exactly the same number of riders"); every
  vehicle was this session's idea and she has not said yes to it. If she does, the test on the type goes and nothing else changes.
- C is `capacity(vehicleCars(...)).crush`. Work: one pass over the hour's loads each time they arrive; skipped when no line is a cable car.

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
- `TRANSIT_TYPES`: `cable` moves to the front, so in every bar it stands left of the other transit modes and farthest from car. The order also says the lists' order: check `noShares`' arrays
  are never saved or sent by place, and say what else moved. The comments over both tables say why cable is outside the teal to purple run.
- Lines keep their own colors. Picture: `artifacts/trainworld/scratch/t7581/cable/cable-colors-1.png` (`colors.py`).

## Strings (new, for the list): the schedule panel's heading over a line's default
"Headways for new monorail lines", "Headways for new rubber-tired metro lines", "Headways for new maglev lines", "Headways for new cable car lines" (as the tram's:
"Headways for new tram lines"). No other text. Changelog: one item, "default headways are kept separately for each mode"; the rest is new in 0.6 with cable cars.

## Tests
- A default set on a cable car line leaves a new train line without one, and the reverse; a save with the five old keys reads back the same; every `TransitMode` has its own key.
- The spread: average kept within 1% over 300 trips, 0 to C, same answer twice, L = 0 and L = C unchanged.
- An existing test that reads a drawn load exactly: stop and ask, with the test's name.

## Done when
`npm run check --prefix trainworld/app`; the two tests; `node trainworld/checks/gates.mjs --change feature`; one game run with a cable car line beside a train line: a picture of cabins at
zoom 17 with different fills whose hovers match, a cable drawn over hills with no hills row, a cable station's ghost with its 0.5 km ring, the schedule panel on both lines, and the tool bar and a mode split bar in both themes.

Docs: `ui-building.md` (rings; the ground row), `ui-map.md` "Cable cars" and how full, `track-and-service.md` where the defaults for new lines are.

## Production files
- `trainworld/app/src/game/trainTypes.ts#*`
- `trainworld/app/src/game/newHeadway.ts#*`
- `trainworld/app/src/game/newLine.ts#headwaysFor`
- `trainworld/app/src/workers/saveFile.ts#NewHeadways#NEW_HEADWAY_KINDS#cleanNewHeadways`
- `trainworld/app/src/workers/clockEdits.ts#railKind`
- `trainworld/app/src/ui/inspector/schedule.tsx#KIND_TITLE#DefaultHeadways`
- `trainworld/app/src/i18n/messages/en.json#schedule.defaultTitle`
- `trainworld/app/src/map/rendererShaders.ts#TRAIN_VS`
- `trainworld/app/src/game/boarding.ts#*`
- `trainworld/app/src/map/rendererTrains.ts#*`
- `trainworld/app/src/map/trackTagRows.ts#terrainFact#waterFact`
- `trainworld/app/src/ui/Blueprint.tsx#*`
- `trainworld/app/src/map/stationTool.ts#stationRings`
- `trainworld/app/src/game/palette.ts#MODE_ICON_COLOURS`
- `trainworld/app/src/game/transitModes.ts#TRANSIT_TYPES#TRANSIT_COLOURS`
- `trainworld/docs/ui-building.md`
- `trainworld/docs/ui-map.md`
- `trainworld/docs/track-and-service.md`
