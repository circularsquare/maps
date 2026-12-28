# T-8070 plan: metro and intercity apart in the statistics

The second landing of notes/T-8068-plan.md, which has the model (one line type per line, its mode is that type with metro and intercity counted as
train), the readers, the order and the tests of both. After T-8068. Hers, 12-27: "would be nice to get these split for statistics too."

## What changes

1. **transitModes.ts**: `TRANSIT_MODES` becomes `TRANSIT_TYPES`, the bar order, (`LineType` is there since landing 1). `TransitMode` is that without metro and intercity. `TransitShares`, `TRANSIT_COLOURS`, `transitName` and `transitParts` go by line type. `lineMode` becomes a line type lookup; the function of the same name in lineShapeState.ts is another one and stays.
2. **widgets.tsx**: `TransitSegs` keys by type. `SHOW_MODES` is no longer exported; only `ModeToggles` reads it.
3. **StationTimetable.tsx**: counts, filter buttons and line order go by `LINE_TYPES`. The fold from landing 1 goes.
4. **`stationInspector.scheduledMode`**: metro and intercity branches in all 16 languages. Trap: without them the text falls through to "ferries", with no error.
5. The top bar, Cities tab, city, country and all cities views, far-zoom hover and both trip explorers need no edit: they draw what `transitParts` returns.

**From sim/: nothing.** Boardings already come per line, and the line's type is on the page. `station_departure_counts` already has a place per `TrainType`.

**Colors** (settled by Anita 12-27: "i do think nearly identical colors is fine. like people can just mosue over it to see the breakdown."): metro `#5b8fd6`
and intercity `#5c62c6`, their icon colors, read from `LINE_TYPE_BY_ID` instead of written again. No picked colors, no distances to compute, no picture
for her. In return every bar that splits them has a hover that names each kind with its percentage (`transitLine`, splitTip.ts); the builder
checks each bar in point 5 for one.

- Bar order: ferry, monorail, tram, rubber-tired, metro, train, high speed, intercity, bus.
- The comment in palette.ts or transitModes.ts that promises 15 apart says what holds now.

- **One exception:** the two bars inside a city's hover on the far-zoom map (intercityView.ts:432, :436) can't be hovered themselves. They split like the
  others and get no names there: the city's panel has the breakdown. The orchestrator tells Anita.

## Strings

Reused in bars, hovers and filter buttons: "Metro", "Train", "Intercity", "High speed". New branches: "{station} has 12 scheduled metro trains today"
(one: "1 scheduled metro train"); the same with "intercity trains". Changelog: none if T-7795 hasn't landed, one item if it has.

## Deletes

symbols: TRANSIT_MODES

## Production files

- `trainworld/app/src/game/transitModes.ts#*`
- `trainworld/app/src/ui/widgets.tsx#*`
- `trainworld/app/src/ui/inspector/StationTimetable.tsx#*`
- `trainworld/app/src/i18n/context.json`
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
- `trainworld/docs/ui-panels.md`
- `trainworld/docs/ui-inspectors.md`

VERDICT: simplest
