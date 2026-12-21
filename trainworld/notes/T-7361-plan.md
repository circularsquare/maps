# T-7361 plan: BRT stations are called bus stations

**From the checks (12-21, T-7361-check.md passed; review/text-t7361.md; this wins over the list below):** string 8 becomes "Train and tram stations can't go on busways. Bus stations go beside them.": with the new name, a bare "Stations" beside "bus station" contradicts itself. The new glossary term needs an array for each of the 15 languages, or i18n.mjs fails.

Written 12-21 by a read-only planner against master (T-7358 in, 219187df9). Nothing was run. Her words, 12-21: "we should just call them bus stations rather than brt stations". No goal less true, nothing refused that wasn't, nothing saved. Track rules: 0 rows added, removed or reworded.

**One line differs from a plain swap:** `issues.brtStop` would become "Bus stations are for bus lines.", which says nothing. Proposed instead: "Trains and trams can't stop at bus stations.", the same shape as the shipped "Trains and trams can't run on busways."

## Invariant
**One name for the thing in every text a player reads: "bus station". "BRT" names only lanes and the lines that have them.** Each text is already one message in `en.json`, and no name is built out of parts, so this is a wording change with no new code. Nothing simpler exists.

## Strings, old -> new (10, all in app/src/i18n/messages/en.json)
| Key | Where | Old | New |
|---|---|---|---|
| `stationInspector.brtStation` | hover of the Station tool's button, line under the panel's title | BRT station | Bus station |
| `tools.notBesideRoad` | tag and notice, pointer away from a road | Place BRT stations beside a road | Place bus stations beside a road |
| `stationInspector.brtUpkeep` | Upkeep hover | BRT station upkeep is {price} per day. | Bus station upkeep is {price} per day. |
| `stationUpgrades.brtBuiltIn` | waiting room hover | Every BRT station has one | Every bus station has one |
| `busInspector.skipsUnbuilt` | bus line panel, Stops (only the plural changes) | Skips 3 BRT stations until they are built | Skips 3 bus stations until they are built |
| `issues.brtStop` | refusal and marker hover, train or tram line | BRT stations are for bus lines. | Trains and trams can't stop at bus stations. |
| `issues.buswayStation` | refusal, train or tram station on a busway | Stations can't go on busways. Place a BRT station beside one. | Stations can't go on busways. Place a bus station beside one. |
| `issues.joinKind` | refusal of Join to station | Ports and BRT stations don't join. | Ports and bus stations don't join. |
| `blueprint.brtStations` | cost row | 1 BRT station / 3 BRT stations | 1 bus station / 3 bus stations |
| `blueprint.baseCostBrtStation` | that row's price hover | Base cost {price} per BRT station | Base cost {price} per bus station |

The last two don't reach the screen today: `ui/Blueprint.tsx` `KindRows` has no heading for quote row 17 (nor 12, 13, 14: ports, boats, ferry routes), so the "By kind" list leaves them out. Reword them anyway; the missing rows are under "Not asked for".

**Changelog, unpublished:** only c953 (T-7358) names it. Reword it, and add no item of its own:
- Old: Any bus line can stop at a BRT station it passes. Lines with automatic stops do this by themselves; stops placed manually stay where they are.
- New: BRT stations are now called bus stations, and any bus line can stop at one it passes. Lines with automatic stops do this by themselves; stops placed manually stay where they are.

**Stay:** `updates.v046Change1`, `updates.v047Change2`, `updates.v0505Change13`, `updates.v0505Change64` (published) in every language; everything about BRT lanes, lines and fares (`busInspector.brt*`, `busLayer.brtBlueprint`, `blueprint.kindBrt`, `moneyTab.brtFare*`, `lineMoney.fareKind`).

## Checked for clashes
- **Bus stop** stays the street stop. English keeps them apart, also where the difference matters: "Bus stops can't have passages" (`links.busStop`), while a bus station can.
- **"Bus station" is used by no other message today.** A real place called "... Bus Station" can still turn up as a station's name; that is a name in the title, with the kind on the line below. A train station that buses stop at says "Station, Level 0".
- **Simulation:** it sends issue kinds (`BrtStop`, `BuswayStation`, `JoinKind`), never text; `game/issues.ts` maps them to the keys above.
- **Chinese does clash.** A bus stop is already 公交站 (zh-Hans) and 公車站 (zh-TW), the literal words for bus station, so `links.busStop` would say bus stations can't have passages. The station needs another word there (below).

## Changes
1. **app/src/i18n/messages/en.json:** the 10 strings. Keys keep their names: renaming one touches 31 files and deletes nothing.
2. **app/src/i18n/context.json:** "BRT station" -> "bus station" in the 16 notes that say it (translators read them): the 10 keys above plus `stationUpgrades.passageSaves`, `stopMarkers.busUnbuilt`, `toolBar.stationKind`, `toolBar.kindAuto`, `tools.nearBus`, `tools.nearBusOne`. In `stationInspector.brtStation` and `blueprint.brtStations` drop the bracket that then explains itself. In `stationInspector.brtStation` also drop "first line of the Station tool's hover": map/toolMarks.ts no longer writes the kind there (docs/ui-building.md says it does too; fix that line).
3. **app/src/i18n/glossary.json:** a new term "bus station" (forms bus station, bus stations; "A station beside a road where any bus line can stop; a street stop is a bus stop"), one rendering per language, checked. It owns the word for all 15 languages. Proposed for the clash: zh-Hans 公交枢纽, zh-TW 公車轉運站, with a note that 公交站 / 公車站 is the bus stop. The Neon pass fills and confirms the rest (ja バス駅 beside バス停, de Busstation beside Bushaltestelle).
4. **checks/lib/actions.mjs `STATION_KINDS`:** `bus: 'BRT station'` -> `'Bus station'`. It presses the tool's button by its label, so without this every game check that places one breaks.
5. **Wiki** (not reviewed by her): `wiki/brt.md` (the "BRT stations" paragraph's heading and first line, the Busways paragraph, the item named in "Exact rule"), `wiki/full-trains.md`, `wiki/station-upgrades.md`, `wiki/waiting-and-changing.md`. "a BRT line's at a BRT station" becomes "a BRT line's at a bus station". The page stays called BRT: it is about lanes. Then `tools/wiki_build.py`, which rewrites `wiki/read/`.
6. **Docs:** "BRT station" -> "bus station" in SPEC.md, docs/track-and-service.md (its "BRT stations" item too, which the wiki and ui-building.md name), docs/ui-building.md, docs/ui-inspectors.md, docs/ui-panels.md, docs/demand-plain.md, docs/demand-worldwide.md. docs/changelog-style.md quotes a published item and stays; docs/track-rules.md stays (three open trees edit it, and no player reads it). docs/text-style.md section 3 gets a row: use "bus station", not "BRT station"; BRT is for lanes and lines.
7. **changelog/next.json:** `tools/changelog.py reword c953 "<new text>"`.

**Internal names stay** (`brtStation`, `BrtStop`, `add_brt_station`, `BRT_STATION_COST`, `Icon.brt`, code comments): renaming them deletes nothing and touches the simulation's interface.

## Translations, same landing, after the English
- 15 languages (ar ca de es fr id it ja ko pl pt ru tr zh-Hans zh-TW), 10 keys each: 150 short strings. All ten go stale with the English. `issues.brtStop` is stale already: it still says "for BRT lines" in every language.
- **Neon**, on the same tree once Astra is done: `tools/brief.py T-7361 --no-start --kind translate --files none --tree <tree>`. For each language `checks/l10n.mjs batch <lang> --keys <the 10 keys> --out <file>`, then `merge` and `lint`. Never by hand in messages/ or sources/.
- If she rewords a line after landing, only that key is translated again.

## Readers
- `stationInspector.brtStation`: ui/ToolBar.tsx:266 (`allStationKinds`), ui/inspector/StationInspector.tsx:352.
- `tools.notBesideRoad`: map/stationTool.ts:185, map/toolMarks.ts:285. `issues.brtStop`: game/issues.ts:100, map/stopMarkers.ts:1214. `issues.joinKind`: game/issues.ts:96. `issues.buswayStation`: game/issues.ts:103.
- `busInspector.skipsUnbuilt`: ui/inspector/BusInspector.tsx:305. `stationInspector.brtUpkeep`: StationInspector.tsx:519. `stationUpgrades.brtBuiltIn`: StationUpgrades.tsx:104. The two blueprint keys: ui/Blueprint.tsx:57, :130.
- The label as text: checks/lib/actions.mjs:39, read at :214. No other check, tool or mod file has it.

## Deletes
None: no key, function or rule goes.

## What the player will see
Everything that said "BRT station" says "bus station", in every language. BRT still names the lanes, the lines that have them and their fare. Nothing moves and no price changes.

## Not asked for
- The Station tool's bus station button keeps its BRT icon, a road with a lane. Should it get a plain bus?
- The blueprint's "By kind" list leaves out bus stations, ports, boats and ferry routes, though their cost is in the total. Should they be listed? A separate small task.

## Edit time and derived state
No code runs differently. Derived state: none.

## Done
Budget row "UI, text, CSS": typecheck and one screenshot (a bus station's panel, with the tool's button hovered if both fit).
- `node trainworld/checks/i18n.mjs` with none of the ten stale, `npm run check --prefix trainworld/app`, `tools/wiki_build.py --check`, `node trainworld/checks/gates.mjs --change docs`.
- A search for "BRT station" finds only published updates and changelog files, code comments, docs/track-rules.md, docs/changelog-style.md, ARCHIVE.md, DECISIONS.md, TASKS.md and notes/.

## Production files
trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json, trainworld/app/src/i18n/glossary.json, trainworld/checks/lib/actions.mjs, trainworld/changelog/next.json, trainworld/wiki/brt.md, trainworld/wiki/full-trains.md, trainworld/wiki/station-upgrades.md, trainworld/wiki/waiting-and-changing.md, trainworld/SPEC.md, trainworld/docs/track-and-service.md, trainworld/docs/ui-building.md, trainworld/docs/ui-inspectors.md, trainworld/docs/ui-panels.md, trainworld/docs/demand-plain.md, trainworld/docs/demand-worldwide.md, trainworld/docs/text-style.md
Written by tools: the 15 languages' files in app/src/i18n/messages/ and sources/, and wiki/read/.
**Overlap, text merges only:** t5900 and t6366 edit en.json and context.json; t7342 docs/ui-building.md; t7299 and t7360 docs/track-and-service.md; several trees next.json.

## Estimate
**About 45 minutes:** Astra 20 (its text tasks mostly take 5-10, this one adds docs and wiki), Neon 25 (past catch-up translations took 7-8 a batch of languages, plus lint).

VERDICT: simplest
