# T-7998: rubber-tyred metro, under the next rules (landing 11)

Written 12-27 by reading master b4584634f and T-7930's tree (275b2b1b0); nothing was run. Checked 12-27 (notes/T-7998-check.md): the simplest model; its fixes are at the end.
**Order, changed 12-27:** after T-8014 (both change `NEXT_TRAIN_TYPES`). It shares no line with T-7996, but see "Size and order".

**The rule:** rubber-tyred metro is one more row in each table monorail is in: a kind of track, a type of train, a pool of cars, a track type, a station kind. No code asks "is it rubber-tyred" but the map's look. Hers (12-23): "yeah rubber tired metro is basically monorail with its own thing / own tracks."

No new track rule: R109 already says any other kind of track joins only its own kind. Published play has neither the buttons nor the rows' effects.

## What a player gets

A Rubber-tired metro track type and station kind after Monorail. Track goes at every level, underground too, at regular track's prices, on ramps down to 60 m a level (10%; train track 120 m). Trains reach 80 km/h, start faster than a metro (1.4 against 1.2), stand 25 s, hold 160 a car (240 full), up to 10 cars, and cost more to run than a metro (hers, 12-24).

## Rows

1. **Track**, `TrackKind::RubberTyred`, the next free number: 6 today (whichever of this and the cable car, T-7883, lands first takes 6, the other 7; both fit the save's 3 bits, so no save code changes). `TRACK_KINDS` and `ALL` grow; the row is the same in both tables:

   | Field | Value | |
   |---|---|---|
   | family, join_group | 4, 3 | the next free ones |
   | v_cap_kmh | 80 | |
   | min_radius | regular's (25 m) | |
   | prices, terrain, water, upkeep, stations | regular's (`..REGULAR`) | |
   | ramp_floor | 60 | hers: 10% at a 6 m level |
   | ramp_aim | 100 | 0.8 km/h a metre, so ramps the tools lay keep 80 |
   | platform | 40 to 200 | 10 cars |
   | quote_rows | 11 and 14 | 3 to 10 and 13 are taken |

   The hill surcharge is regular's too: the first guess was half, but the sheet she was shown has train track's prices.
2. **Train**, `TrainType::RubberTyred`, added at the end of `ALL` and of both tables (after T-7930's boats; the number is never saved): 80 km/h, accel 1.4, dwell 25, turnaround the default, riders 1.0, 10 cars, `new_cars: None`, $4 a train-km and $3.50 a car-km, fleet 9, and T-7930's `pull` as the trains have it. `of_line` gets `4 => RubberTyred`. Not in `PICKS`: its stations have one type, as monorail's do.
3. **Pool**: fleet 9 in `FLEET_ROWS`, $2.5M a car (`RUBBER_CAR_PRICE`); `FLEET_FIELDS` gets `fleetRubber` at the end; `FLEETS`, `RAIL_FLEETS` and `TABLE` in game/fleets.ts get `rubberCars` after `monorailCars`. An absent field reads as zero, so old saves need nothing.
4. **App lists**, one row each: `TRACK_TYPES` (`rubberTyred`, `snaps: "rail"`, `real: null`, `next: true`), `STATION_KIND_IDS`, `STATION_TRACKS` (start 120 m, saved as `rubberPlatform`), `STATION_KINDS`, `MODE_ICON_COLOURS` (`#2d7f96`, the sheet's) and `TRACK_TYPE_COLOURS`, `Icon.rubberTyred` (the sheet's tyre around a spoked wheel, below), `strokeLooks`, `LENGTH_ROW`, two rows in issues.ts (`JoinsOwnOnly:RubberTyred`, `KeepsKind:RubberTyred`), the pool's hover in MoneyTab.tsx, and `TRACK_TYPES` and `STATION_KINDS` in checks/lib/actions.mjs.
   **A mode of its own from the start** (changed 12-27: T-8001 lands first and does this for monorail): `mode: "rubberTyred"` in those rows; a row in `MODES` after monorail (group `ownTrack`, `gear: false`, `next: true`), so it has its box in the Modes window, unticked in a new game; a place in `TRANSIT_MODES`, `MODE_BIT` 64, `MODE_OF_TYPE`, and `TRANSIT_COLOURS` `#2f77c9` (a guess; the icon's own color is too near the ferry's).

Icon: `<circle cx="8" cy="8" r="5.7" stroke-width="2.5"/><circle class="solid" cx="8" cy="8" r="1.2"/><path stroke-width="1.1" d="M8 8V3.9M8 8l3.9-1.3M8 8l2.4 3.3M8 8l-2.4 3.3M8 8L4.1 6.7"/>`

## The look: regular track with a dark middle

Hers, 12-24: "maybe rubber tyred metro can look slightly different"; the sketch (map-looks.png) "looks fine to me".

- `F_RUBBER = F_HSR | F_BUSWAY`, one of the three combinations of the look bits still free. The shader compares the whole look (`strokeLook == ...`), so it is not taken for high speed or busway. Its look gets its own row in visibility.ts's table (T-8001), so it hides as its own kind. `lineAhead.ts:150` keeps only `F_TRAM` for a line, so lines over it look like any train line, as over monorail.
- Drawn as regular track at regular width, never wider. The dark middle takes the tram's wire path (rendererShaders.ts, the `tram && !casing && lm != 1` branch): one stripe down the middle while the pair is closed, one down each track once they part. Its offset is 0 and its colour is the track's own mixed half to black (`#58b04a` gives the sketch's `#2c5f27`). Not the high-speed stripe: that one is painted in the gap between parted tracks, which would read as a third track.
- Built 12-27: clear close in, only a little darker than regular track at ordinary zoom in light, hard to tell in dark, the same at zoom 15. Kept: she asked for "slightly different" and said yes to this sketch. Anita, 12-27, having seen it: "tbh it doesnt have to look that different. cuz in practice it like has most of the same properties as normal metros so its whatever." Settled.
- Width about 0.3 of the stroke, as in the sketch. strokeWidth.test.ts runs pieces of this shader: its list of names needs the new flag.

## Traps

- **The three select strings** that name a type (`lineInspector.sub`, `lineInspector.brokenSub`, `trackInspector.kind` and `.name`) fall to "train" or "single" with no error when a word is missing. All 17 languages need the new branch.
- `kind_tests` in params.rs matches every kind, so it stops compiling until the row is in it: (false, 60, 100) in both rules. Expected lists that grow by one: trackKinds.test.ts, stationKinds.test.ts, fleets.test.ts, the table in fleet_tests.rs. No other expected result may change.
- `trackSpecs.ts` is generated (app_tables.rs); write it with the ignored test, never by hand.
- `upgrades.rs:66` calls every family but 0 "tram" and prices by the kind's own level table. That is right here (the table is regular's); rename the variable to what it means.
- If T-7997 has landed, the row takes `upkeep_cut` 200 in the next rules, and the train's wear is the ordinary 0.5. If T-7997 lands after, its plan adds one more row.

## Strings for Anita's review

The game's English is American, so "tired", not "tyred". All new:
- Track type and its icon's name: `Rubber-tired metro`
- Station kind: `Rubber-tired metro station`
- Price hover: `{level}, rubber-tired metro track`
- Blueprint row: `{distance} rubber-tired metro track, {level}`
- Refusal: `Rubber-tired metro track can only join other rubber-tired metro track.`
- Vehicles list: `Rubber-tired metro cars`; its hover: `A rubber-tired metro car costs {price}. Running costs {rule}. Rubber-tired metro lines use only these.`
- The mode's name: `Rubber-tired metro`; its button's hover in the Show row: `Hide rubber-tired metros`, `Show rubber-tired metros` (`widgets.modeToggle` falls back without an error too); in a station's timetable `{station} has 12 scheduled rubber-tired metro trains today` (`stationInspector.scheduledMode`, which falls back to "ferries")
- Under a line's name: `rubber-tired metro`; a track view's title and line: `Rubber-tired metro track`, `rubber-tired metro track`

Changelog: none now; the new modes get their items with 0.6.

## Production files

- `trainworld/sim/src/track/params.rs#ramp_for#TrackKind#scaled#rules_for_test#TrainType#TrainSpec#of_line#t4484_on_sight_and_ramps_are_row_values#t4483_only_train_tram_and_high_speed_track_join_other_kinds` (the tables and constants, named as the overlap tool counts them)
- `trainworld/sim/src/track/upgrades.rs#price`
- `trainworld/sim/src/track/wasm/money.rs#FleetRow`
- `trainworld/sim/src/track/wasm/tests/fleet_tests.rs#t7691_a_lines_type_follows_its_stops_and_pick`
- `trainworld/app/src/game/trackSpecs.ts#TRACK_SPECS#TRAIN_TYPES#NEXT_CHANGES`
- `trainworld/app/src/game/trackKinds.ts#TRACK_TYPES`
- `trainworld/app/src/game/ui.ts#STATION_KIND_IDS#STATION_TRACKS`
- `trainworld/app/src/game/modes.ts#*`
- `trainworld/app/src/game/transitModes.ts#*`
- `trainworld/app/src/game/trainTypes.ts#*`
- `trainworld/app/src/game/palette.ts#*`
- `trainworld/app/src/game/fleets.ts#*`
- `trainworld/app/src/game/issues.ts#*`
- `trainworld/app/src/game/trackKinds.test.ts#*`
- `trainworld/app/src/game/stationKinds.test.ts#*`
- `trainworld/app/src/game/fleets.test.ts#*`
- `trainworld/app/src/map/visibility.ts#*`
- `trainworld/app/src/map/networkTypes.ts#*`
- `trainworld/app/src/map/trackStrokes.ts#strokeLooks`
- `trainworld/app/src/map/rendererShaders.ts#*`
- `trainworld/app/src/map/icons.tsx#*`
- `trainworld/app/src/map/strokeWidth.test.ts#*`
- `trainworld/app/src/ui/Blueprint.tsx#LENGTH_ROW`
- `trainworld/app/src/ui/MoneyTab.tsx#*`
- `trainworld/app/src/workers/saveFile.ts#FLEET_FIELDS`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/messages/ar.json`
- `trainworld/app/src/i18n/messages/ca.json`
- `trainworld/app/src/i18n/messages/de.json`
- `trainworld/app/src/i18n/messages/es.json`
- `trainworld/app/src/i18n/messages/fr.json`
- `trainworld/app/src/i18n/messages/id.json`
- `trainworld/app/src/i18n/messages/it.json`
- `trainworld/app/src/i18n/messages/ja.json`
- `trainworld/app/src/i18n/messages/ko.json`
- `trainworld/app/src/i18n/messages/pl.json`
- `trainworld/app/src/i18n/messages/pt.json`
- `trainworld/app/src/i18n/messages/ru.json`
- `trainworld/app/src/i18n/messages/tr.json`
- `trainworld/app/src/i18n/messages/zh-Hans.json`
- `trainworld/app/src/i18n/messages/zh-TW.json`
- `trainworld/app/src/i18n/sources/ar.json`
- `trainworld/app/src/i18n/sources/ca.json`
- `trainworld/app/src/i18n/sources/de.json`
- `trainworld/app/src/i18n/sources/es.json`
- `trainworld/app/src/i18n/sources/fr.json`
- `trainworld/app/src/i18n/sources/id.json`
- `trainworld/app/src/i18n/sources/it.json`
- `trainworld/app/src/i18n/sources/ja.json`
- `trainworld/app/src/i18n/sources/ko.json`
- `trainworld/app/src/i18n/sources/pl.json`
- `trainworld/app/src/i18n/sources/pt.json`
- `trainworld/app/src/i18n/sources/ru.json`
- `trainworld/app/src/i18n/sources/tr.json`
- `trainworld/app/src/i18n/sources/zh-Hans.json`
- `trainworld/app/src/i18n/sources/zh-TW.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/checks/lib/actions.mjs#*`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/ui-building.md`
- `trainworld/docs/ui-map.md`

## Size and order

About 160 lines plus translations, 60 min. Sonnet can build it, with the shader step looked at closely. After T-8014. Beside T-7985, not beside T-7997. T-7996 changes other lines of the same tables (read in its tree 12-27), but the overlap tool counts all kinds' rows as one part and refuses the start until it has landed. The row takes its station's upkeep rate from `..REGULAR`, so it doesn't matter which of this and T-7996 lands first; the second to land writes trackSpecs.ts again with the ignored test.

## Test and run

Rust tests and typecheck. One row more in the fleet table test, and one test that rubber-tyred track refuses regular and monorail track and joins its own. One game run with `?channel=next`: draw a double piece from ground to -2 on 60 m ramps, two stations, a line, construct. Read the type, the speed (80), the pool (cars owned) and the price paid; save, reload, and read them again. Two screenshots, zoomed out and close enough for the tracks to part, one of them on the dark theme.

**Done when** a rubber-tyred line can be drawn, constructed, run, saved and loaded under the next rules, its track can be told from regular track at a glance, and a page without them has the same buttons, prices and figures as master.

Whether it is ever worth building beside a metro is landing 18's measurement. Real rubber-tyred lines in the real starts are landing 16's question.

## Fixes from the check (T-7998-check.md, 12-27; they win over the text above)

1. A fifth text falls back silently: `moneyTab.fleetName` shows "Boats" for `rubberCars` in a language that misses it. There are 16 message files, not 17.
2. No new test function: extend `t4483_only_train_tram_and_high_speed_track_join_other_kinds` (params.rs) and `t7691_a_lines_type_follows_its_stops_and_pick` (fleet_tests.rs).
3. fleets.ts uses `TYPE_FLEETS`; the return type of `load()` in ui.ts needs `rubberPlatform`.
4. The shader's cap rule may cut the middle out of a loose track end: one picture of a loose end close up, and one of a planned piece zoomed out, where the dark middle may be hidden.
5. The guessed numbers are marked as guesses in one comment in params.rs. Budget: app logic plus Rust tests.
6. It starts after T-8001 and T-8014 have landed and before T-7997 (order changed 12-27, see the top).
