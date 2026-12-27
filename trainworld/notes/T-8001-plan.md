# T-8001: monorail is a mode of its own, with its own box in the Modes window

New modes, landing 15 part 2, first half (notes/T-7581-plan.md). Written 12-27 by reading master 00519551a; nothing was run. Not checked yet. Waits for nothing. **Before T-7998 and T-7999**, which then add their mode as one row each. The figures in the Modes window are the second half, T-8002.

Hers, 12-26: "we can have just bus and ferry enabled in new game as current", so the new modes start off, and each has its own box in the plan she said yes to ("yep that looks great").

## The rule

**Every kind of line is a row in `MODES`, and a line's mode is read from its train type in one table.** Today monorail counts as a train everywhere but in the track bar.

## What a player gets (next rules only)

- The Modes window has a Monorail row under Own track, after Tram, with a box that starts unticked. Its icon in the track bar and its station kind show while it is ticked or the game already has some.
- Where the game splits by kind of line, monorail is its own: the Show row in Settings, the Lines tab's Type, the departures and filters in a station's timetable, the trip share bars split by mode, the Money tab's color for monorail cars.
- The schematic keeps monorail with trains, as it does high speed. It uses the train's shape in Settings.

Published play: nothing changes. It has no monorail, and a mode of the next rules is never listed there.

## Steps

1. **transitModes.ts, modes.ts**: `TRANSIT_MODES` gets `monorail` between `ferry` and `tram`; `MODE_BY_ID` gets its row after tram (group `ownTrack`, `gear: false`, `next: true`, `MODE_ICON_COLOURS.monorail`). `GearMode` and `ModeIconKey` grow with it. `modeShown` answers false for a `next` mode under the published rules, before anything else.
2. **One table from train type to mode**, in trainTypes.ts: `MODE_OF_TYPE: Record<TrainType, TransitMode>` (metro and intercity are trains, the three boats ferries), so a new type without a mode doesn't compile. `modeOf` (vehicle.ts) is then: a bus is a bus, a ferry a ferry, else the table by `st.type`. The builder first confirms that `st.type` is "tram" on every tram line, a planned one too; `st.tram` stays for its other readers.
3. **The station's departure counts** come from the simulation by mode number, five of them, in a list copied by hand (`line_mode`, wasm/service.rs:1180, "matching app `modeOf`"). It returns the count by train type instead, with one place more at the end for buses and one for ferries, and StationTimetable.tsx:81 adds them up through `MODE_OF_TYPE`. A later mode then touches neither.
4. **Hiding a kind on the map** (visibility.ts): `MODE_BIT` gets `monorail: 32`. `edgeMode` and `strokeMode` are if-chains that end in "train": both become a lookup, `edgeMode` by track kind from `TRACK_TYPES`' `mode` (street tram is the tram's), `strokeMode` by the look, and the shader's own chain (rendererShaders.ts:428) is written from the same look table. `stationModes` (lineVisibility.ts:115) takes a train station's track modes from every rail mode, not just train and high speed.
5. **The Show row** (`ModeToggles`, widgets.tsx:419) lists every mode today. It lists those `modeShown` offers, plus any hidden now, so a mode hidden in an earlier game can be shown again (T-4334's rule). In published play that is the same five.
6. **`mode: "monorail"`** in the rows that say "train" for now: `TRACK_TYPES.monorail`, `STATION_KINDS.monorail` (its comment goes), and `monorailCars` in fleets.ts.
7. **Colors.** Icons keep `#2f9a8f`. In the share bars that is 5 apart from the ferry's teal by the measure in transitModes.ts, where 15 is wanted, so `TRANSIT_COLOURS.monorail` is `#5fd3bd`: 21 from ferries, 19 from walking, but 10 from trams. My pick, a guess: with teal to purple already holding five, nothing is 15 from all. The comment there says so.

Derived state: none new. Nothing saved in a game; the box is in the browser's `saved.build.modes`, which takes any id.

## Traps

- `TYPE_ICONS`, `MODE_RANK` and `typeOfLines` count by place in `MODES`. The row goes between tram and bus, so nothing may keep a place as a number: step 3 was the only list that did, as far as I found. The builder greps for `MODE_RANK` and `SHOW_MODES`.
- hiddenModes and `MODE_BIT` go to the shader as one integer uniform: 32 fits.
- A game under the next rules that already has monorail keeps it offered (`modesHeld` counts bits, so step 4 is enough).
- With monorail unticked, a browser that remembers Monorail as its track type falls back to Regular: the effect at the end of modes.ts does it.

## Strings for Anita's review

- `Monorail` (the mode's name: Modes window, Show row, Lines tab, share bars; new key, same word as the track type)
- `Hide monorails`, `Show monorails` (hover on its button in the Show row; new)

The hover is one text with a choice by mode (`widgets.modeToggle`): a language without the monorail branch falls back with no error, so all 16 message files need it. No changelog item: the new modes get theirs with 0.6.

## Files

- `trainworld/app/src/game/transitModes.ts`, `trainworld/app/src/game/modes.ts`, `trainworld/app/src/game/modes.test.ts`, `trainworld/app/src/game/trainTypes.ts`, `trainworld/app/src/game/vehicle.ts#modeOf`, `trainworld/app/src/game/fleets.ts`, `trainworld/app/src/game/trackKinds.ts#TRACK_TYPES`, `trainworld/app/src/game/lineVisibility.ts#stationModes`
- `trainworld/app/src/map/visibility.ts`, `trainworld/app/src/map/rendererShaders.ts`
- `trainworld/app/src/ui/widgets.tsx#ModeToggles`, `trainworld/app/src/ui/inspector/StationTimetable.tsx`
- `trainworld/sim/src/track/wasm/service.rs#line_mode` and its reader `station_departure_counts`
- `trainworld/app/src/i18n/messages/*.json`, `sources/*.json`, `context.json`
- `trainworld/docs/ui-building.md` "The Build tab", `trainworld/docs/ui-map.md` (hiding kinds)

About 110 lines plus one word in each language, 45 min, Sonnet. Beside T-7995 and T-7996: it shares only the text files with T-7996. Not beside T-7998.

## Test and run

- modes.test.ts, which has the boxes' cases: monorail is not shown in published play, not shown under the next rules until ticked, shown while the game has some.
- The Rust test for departure counts moves to the new layout: its expected numbers are the same counts in other places, and the report lists them.
- Rust tests and typecheck. One game run with `?channel=next`: a new game has no Monorail icon; tick it, build two stations and a line; hide Monorail in Settings (track, line and stations go, trains stay); the station's timetable counts it as Monorail; untick is refused while the game has some. Two screenshots: the Modes window, and the share bar with a monorail line beside a tram and a ferry.
- Published play on the typical save: the Show row, a station's departures and the share bars as on master.
- Budget row: App logic, plus Rust tests.

**Done when** monorail is on its own in every list of kinds under the next rules, starts unticked, and published play is as on master.
