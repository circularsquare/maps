# T-8707 plan: the Navigation window explains boarding, transfers and crowding

Plan, 2027-01-01, by reading the code and drawing it in the real window (a scratch copy of its component). No game file changed, nothing tested. The first check (`T-8707-check1.md`) is worked in.
**Anita said yes to the picture on 01-01 ("navigation drawings good"), and the row "Riding a full train" goes. For 0.6.**
Anita, 01-01: "on navigation panel, maybe we also include a little module about how trains take 2 min to board, transfers are 2 min, cross platform transfers are instant, etc. and like maybe show crowding as a curve for different modes and how that works."

Pictures, in `C:\Users\anita\projects\maps\artifacts\trainworld\review\`: `navigation-boarding-crowding.png`, `navigation-boarding-crowding-phone.png` (390 px), `navigation-boarding-crowding-dark.png`.
The draft's code: `artifacts/trainworld/scratch/t8707/src/riding.txt` (components) and `extra.css`. Take the layout from it; its figures, words and sizes that follow from a figure are typed in and must not be.

## Rule
Every figure shown is the demand model's, written by the sim into `effectiveTable.ts`. The app types none and has no copy of the crowding formula.

## What it shows
One new section, the window's last, above the Modes button: two columns, stacked where narrow.
1. **Boarding and transfers**: bars in the "Other time" purple, a minute the same width in every row. Once per trip: train, metro or tram station 2 + 2, cable car 1 + 1, street tram stop, bus and ferry 0. Each transfer: 2, in a station building 1, across an island platform 0.
   A row's bar parts all use one form, the longest that fits each part: "board 2 min", "board 2", "2". Transfer bars have the number only.
2. **Crowding**: across, the load as a share of the rated load, 0 to 150%, as the crowding panel gives it; up, what a minute of riding counts as. Three curves: train, metro, tram and ferry (1 until 70%, 3 at 100%, 10.8 at 150%); bus (1.1 until 85%, 1.9 at 100%, 8.6 at 150%); cable car (1, ends at 100%: everyone sits).

Left out on purpose: the extra minute for a transfer on foot at a bus stop without a passage, ferry fans, the transfer fare.

## Where the figures come from
`effective_table.rs` is a test-only module, so no WASM build and no change to the model. Add to what it writes:
- To `COUNTS`: `cableBoarding`, `cableDisembarking` from `ends_min(LineKind::Cable)`; `stopBoarding`, `stopDisembarking` from `ends_min(LineKind::Bus)`; `fullTrain` goes, with its row; `changingInBuilding` = `transfer_min * shared::BUILDING_CHANGE`; `changingAcrossIsland` = 0. `boarding`, `disembarking`, `changing` are there.
  Two zeros are not constants in the sim: a street tram stop's (`build_graph` in `search.rs`, the `street_stop` branch) and the island's (`island_margin` takes off the whole fixed cost). A comment beside each names that place.
- The rows name modes together, so the writer asserts that they agree: `ends_min(Tram) == ends_min(Train)` and `ends_min(Ferry) == ends_min(Bus)`. The assert sits in `render_ts`, so the standing test fails too.
- `RIDING`: `step` 0.05, `max` = `CRUSH_PER_CAR / RATED_PER_CAR` (1.5 today), and a list each for `train`, `bus` and `cable`, by running the real `crowd_factors` on a one-line net from `tests::common_test_net` at each load. Set seats, rated load and crush from `SEATS_PER_CAR`, `RATED_PER_CAR`, `CRUSH_PER_CAR` (the cabin's are all 10, as in `a_cabin_every_twelve_seconds`), and the load as `crowding_starts_near_full` does. Times `BUS_RIDE_WEIGHT` for the bus. Each list runs to its own crush over rated load: `max` for the train and the bus, 1 for the cabin.
  Both starts, 70% and 85%, fall on a step. Straight lines between points are off by about 0.1 px.
- Ferries take the train's branch of `crowd_factors` with the same seats per car, so they share its list.

`effective_table_file_is_current` then fails when any of these rules changes.

## The window
- `EffectiveTimeSheet.tsx`: `Boarding`, `CrowdCurve` and a `Riding` section after `Lists`. Mode names, icons and colors from `LINE_TYPE_BY_ID`, as elsewhere in the file.
- **Sizes that follow from a figure are worked out, never typed.** The bars' full length is the most minutes any row has (4 today: train boarding plus disembarking), on a phone too. In the chart the right end is `RIDING.max`, the top is the highest value in `RIDING` plus 6%, the room at the right is the wider of the two end labels, and the mark at 100% and the two at the ends are read from the lists. The names' heights are shares of the top value. Grid lines at 1, 5 and 10 min are a choice, drawn only under the top.
- **The left column is measured per language.** Its name column is the widest row: its icons at 27 px each plus `textWidth(name, 14)`, plus a 12 px gap before the bar. Then the bars at 47 px a minute and the figure (`textWidth` of the widest, at least 46 px). If the curve would get under 400 px, first take the bar to 40 px a minute, then stack the two as on a phone. Only English has been drawn.
- On a phone a row with 0 minutes has no bar line, and a name too long for its line wraps: `.et-way` is `nowrap` in `style.css`, so the new rows set `white-space: normal` where narrow, their icons not shrinking.
- **The curves' names stay inside the chart.** "Cable car" and "Bus" stand where the picture has them, but never end past 4 px inside the right edge: a longer name moves left ("Канатная дорога" at 390 px then reaches under its own line, where there is room). If "Bus" would touch its curve there, it goes lower, where the curve leaves more room. The shared name ends left of its curve, and breaks into two lines if it is wider than the room there.
- No hovers.
- **The new styles go in a file of their own**, `app/src/ui/effective-riding.css`, imported by `EffectiveTimeSheet.tsx` as `AccountPanel.tsx` does `account.css`: about 10 short lines. `style.css` is not touched: tree hundred (T-8709) holds it, and a CSS file can't be held in parts. `.et-row`, `.et-bar` and the rest are used from `style.css` as they are.
- The row "Riding a full train" comes out of `Lists`.

## Strings
New, 14, all `effectiveTime.*`, each with a note in `context.json`:

| Key | English | Where |
|---|---|---|
| `boardHead` | Boarding and transfers add | heading |
| `oncePerTrip` | Once per trip | small heading |
| `boardStation` | Train, metro or tram station | row |
| `boardStop` | Bus stop, tram stop or ferry | row |
| `barBoard` | board | in a bar, before its minutes |
| `barDisembark` | disembark | in a bar, before its minutes |
| `eachTransfer` | Each transfer, on top of walking and waiting | small heading |
| `transferStation` | At a station or stop | row |
| `transferBuilding` | In a station building | row |
| `transferIsland` | Across an island platform | row |
| `ridingHead` | A minute riding counts as | heading |
| `howFull` | How full the vehicle is | the axis |
| `rated` | rated | under 100% |
| `noRoom` | Riders who don't fit wait, or go another way. | under the curve |

Reused: the mode names, `modesSheet.crush` "max", `inspector.min`.
**"rated" and "max"**: the Modes window has one heading, "Riders per car / max" over "160 / 240", so it has a word for the second figure only. "rated" is the crowding panel's word beside the same "max" ("960 rated / 1,440 max").
In before the 0.6 cut, the 14 go with T-8590's translations; after it they need their own pass.

Gone: `effectiveTime.fullTrain` "Riding a full train", with `l10n.mjs drop effectiveTime.fullTrain`, which also takes it out of every language's two files.

Changelog, one raw item in the closest area: "the navigation window shows what boarding, transfers and crowding add to a trip".

## Docs and wiki
- `docs/ui-panels.md`, Navigation window: one bullet for the section.
- `wiki/full-trains.md`, after the sentence giving 10.8: "On a bus it starts later, at 85%." with 85 as a marker on `BUS_CROWD_START*100|0`, and `network.rs` `BUS_CROWD_START` in the page's code line. Today the page gives 70% as if for everything. Then `tools/wiki_build.py`. `wiki/buses.md` is right already (about 40 riders). Everything else on boarding and transfers agrees with the code.

## Proof and time
- `agent_cargo.py test --demand write_effective_table --ignored`, then `test --demand effective_table_file_is_current`. In the written file: train 1 at 0.7, 3 at 1, 10.778 at 1.5; bus 1.1 at 0.85, 1.925 at 1, 8.647 at 1.5; cable 1 throughout.
- Typecheck, and one game run: the window at 1400 px and at 390 px, compared with the pictures (the row "Riding a full train" is still in those). In the same run both widths again with long words put in by hand, "Канатная дорога" and "Автобус" among them: nothing outside the chart, a gap before every bar, long names wrapped on the phone. Real translations are looked at in the translation pass.
- No benchmarks: nothing the game calculates changes.

About 15-25 minutes for an agent [a guess], mostly the Rust test build and the game run. Translations are on top.

Budget: logic

## Production files
trainworld/sim/src/demand/kernel/effective_table.rs
trainworld/app/src/game/effectiveTable.ts
trainworld/app/src/ui/EffectiveTimeSheet.tsx
trainworld/app/src/ui/effective-riding.css
trainworld/app/src/i18n/messages/en.json
trainworld/app/src/i18n/context.json
trainworld/app/src/i18n/messages/ar.json#effectiveTime.fullTrain
trainworld/app/src/i18n/sources/ar.json#effectiveTime.fullTrain
trainworld/app/src/i18n/messages/ca.json#effectiveTime.fullTrain
trainworld/app/src/i18n/sources/ca.json#effectiveTime.fullTrain
trainworld/app/src/i18n/messages/de.json#effectiveTime.fullTrain
trainworld/app/src/i18n/sources/de.json#effectiveTime.fullTrain
trainworld/app/src/i18n/messages/es.json#effectiveTime.fullTrain
trainworld/app/src/i18n/sources/es.json#effectiveTime.fullTrain
trainworld/app/src/i18n/messages/fr.json#effectiveTime.fullTrain
trainworld/app/src/i18n/sources/fr.json#effectiveTime.fullTrain
trainworld/app/src/i18n/messages/id.json#effectiveTime.fullTrain
trainworld/app/src/i18n/sources/id.json#effectiveTime.fullTrain
trainworld/app/src/i18n/messages/it.json#effectiveTime.fullTrain
trainworld/app/src/i18n/sources/it.json#effectiveTime.fullTrain
trainworld/app/src/i18n/messages/ja.json#effectiveTime.fullTrain
trainworld/app/src/i18n/sources/ja.json#effectiveTime.fullTrain
trainworld/app/src/i18n/messages/ko.json#effectiveTime.fullTrain
trainworld/app/src/i18n/sources/ko.json#effectiveTime.fullTrain
trainworld/app/src/i18n/messages/pl.json#effectiveTime.fullTrain
trainworld/app/src/i18n/sources/pl.json#effectiveTime.fullTrain
trainworld/app/src/i18n/messages/pt.json#effectiveTime.fullTrain
trainworld/app/src/i18n/sources/pt.json#effectiveTime.fullTrain
trainworld/app/src/i18n/messages/ru.json#effectiveTime.fullTrain
trainworld/app/src/i18n/sources/ru.json#effectiveTime.fullTrain
trainworld/app/src/i18n/messages/tr.json#effectiveTime.fullTrain
trainworld/app/src/i18n/sources/tr.json#effectiveTime.fullTrain
trainworld/app/src/i18n/messages/zh-Hans.json#effectiveTime.fullTrain
trainworld/app/src/i18n/sources/zh-Hans.json#effectiveTime.fullTrain
trainworld/app/src/i18n/messages/zh-TW.json#effectiveTime.fullTrain
trainworld/app/src/i18n/sources/zh-TW.json#effectiveTime.fullTrain
trainworld/docs/ui-panels.md
trainworld/wiki/full-trains.md
trainworld/wiki/read/full-trains.md
