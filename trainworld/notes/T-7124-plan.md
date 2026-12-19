# T-7124 plan: movement-reasons graph colours in every language

Written 12-19 against master cb267178f. Paths are under `trainworld/app/src/` unless they start with `trainworld/`. Nothing here was run.
The report: dmontsal, 1797548420-ff0d6635, 12-17, Spanish (notes/feedback-sweep-2026-12-19.md "dmontsal's grey graph: cause").
Neon's check (notes/T-7124-check.md) found one gap, a missed reader of the wire names in checks/t325-bare-check.mjs:129. It is now in Changes, Readers and Production files.

## Simplest model and invariant
- **Invariant: a purpose is named by its `PurposeKey` from the demand worker to the screen. Text is made from the key
  only where it is shown, and nothing reads that text back** (no colour, hover, grouping or match is worked out from a label).
- **The fault.** Worker rows carry a second id, the English row names (`ROW_NAMES`: "Work", "Leisure", ...).
  `PurposeBreakdown` turns each one into the shown label (`shownName`, translated), groups rows by that label, and passes the label to
  `purposeColour`. `purposeColour` falls back to English regexes, so in any other language every slice, swatch and bar is the
  grey `#8a817b`. `coverage()` tests the same label against English regexes, so the School, Airports, Medical and
  Attractions heading hovers disappear outside English.
- **The fix is to store the key once:** `PurposeTrips` carries `key: PurposeKey` in place of `name: string`, the workers send keys, and
  `purposeColour` takes a `PurposeKey` only. The typecheck then refuses any label passed as a key.
- **Why nothing simpler works.**
  - Matching translated words in `purposeColour` would need every language's words in a regex list, and it breaks again with each new language.
  - Colouring from `p.name` before translating would fix the colours but keep two ids for one purpose (`ROW_NAMES` and the
    key), with hand maps between them in four files (`ROW_PURPOSES`, `LONGER_ROW`, `purposeLabel`, `shownName`).
    That is the derive-and-repair shape. Storing the key deletes all of them.

## Changes
- **game/demand.ts `PurposeTrips`:** `name: string` becomes `key: PurposeKey` (the model's key: university stays its own row).
- **game/purposes.ts**
  - `purposeColour(key: PurposeKey)`: a plain lookup in `COLOUR`, with no regex fallbacks and no "event" branch (no caller passes either).
  - Delete `ROW_NAMES`, `EVERYDAY_NAMES`, `purposeLabel` and `shownName` (see Deletes). Labels come from `purposeName(shownKey(key))`,
    which already gives the same texts: "longer" gives `purposes.intercity` and "university" gives `purposes.school`.
- **workers/demandProtocol.ts:** the `purposes` and `bareFlows` messages' `names: string[]` becomes `keys: PurposeKey[]`.
- **workers/demandWorkerQuery.ts `query`:** the four sends (both `purposes` sends and both `bareFlows` sends, the real one and the empty one) send
  `EVERYDAY_KEYS.slice(0, purpose_count)`, or `[]`.
- **workers/demandQueries.ts `flowsAt`** (the `bareFlows` branch that builds `purposeParts`): passes `keys`.
- **workers/demandSums.ts:** in `PurposePart`, `names` becomes `keys`. In `flowsBody`, the work row is keyed `"work"`, each everyday row is keyed by its
  reply key, and the parts' consistency check compares keys.
- **map/purposeRows.ts**
  - `ROW_PURPOSES` becomes the filter purposes' keys only (`PurposeKey[]` from `FILTER_PURPOSES`). `LONGER_ROW` goes.
  - `purposeRows` matches rows with `shownKey(p.key) === key`. A row is "known" when its shown key is a filter purpose.
    A new row takes `key`, and the longer row takes `"longer"`.
- **map/selectionTotal.ts `restRows`:** the row's purpose is `shownKey(p.key)`. For `"longer"`, `endOf` finds no `byPurpose`
  entry and gives `EMPTY`, as the unmatched name does today. The copy keeps `key`.
- **map/commuterView.ts `regionalRows`:** reads `ROW_PURPOSES` as a key list (two places).
- **ui/inspector/PurposeBreakdown.tsx**
  - `Row` gets `key: PurposeKey` (the shown key). Rows are grouped by `shownKey(p.key)`, and `name` is `purposeName(key)` and is used only for display.
  - Every `purposeColour` call takes `p.key`. `coverage` takes the key (school, airport, medical, attractions). The four
    "not modeled" checks test `p.key`. Preact `key=` uses the purpose key.
- **trainworld/checks/t066-worker-check.mjs:** it reads `purpose.keys` (its kind loop too). The expected list becomes
  `EVERYDAY_KEYS` in order (`errands, social, school, university, airport, medical, attractions`). This is the same
  claim (every city has every everyday purpose) on the renamed field. The plan sets the change, so the builder doesn't ask first.
- **trainworld/checks/t325-bare-check.mjs:** the assert that a bare zone's purpose list equals the solving workers' list compares
  `b.keys` with `purposes[j].keys`. It still makes the same claim (the bare and solved answers agree), and its message says "purpose keys".

## Readers, from a search (each with its one owner)
- **`purposeColour`** (owner: game/purposes.ts):
  - ui/DemandSelector.tsx:179 (key);
  - ui/inspector/OneRider.tsx:129 (key);
  - ui/inspector/PurposeSplit.tsx:56 (key);
  - ui/inspector/TripGraph.tsx:60, :168 (key, through `drawGraph<K>`);
  - ui/inspector/PurposeBreakdown.tsx:28, :29, :33, :102, :103: **translated label, the fault**.
- **`PurposeTrips.name`** (owner after the change: `key`, set in workers/demandSums.ts `flowsBody` and map/purposeRows.ts):
  - written at demandSums.ts:269-273, :280; purposeRows.ts:45, :71, :80; selectionTotal.ts:64;
  - read at PurposeBreakdown.tsx:69, :85-89; purposeRows.ts:48-52; selectionTotal.ts:60;
  - the type is at game/demand.ts:587-588. `commuterPick` (commuterView.ts:51) carries the rows on to CommutersInspector.tsx:69.
- **Wire `names`** (owner: workers/demandWorkerQuery.ts):
  - demandProtocol.ts:682, :714;
  - demandWorkerQuery.ts:275-276, :396-398, :475, :485;
  - demandQueries.ts:1217 (and :1243 pushes the `purposes` reply itself as a part);
  - demandSums.ts:220, :254, :261-262, :280;
  - checks/t066-worker-check.mjs:61, :65;
  - checks/t325-bare-check.mjs:129 (bare `bareFlows` names against each solving worker's `purposes` names).
- **`ROW_NAMES` / `EVERYDAY_NAMES` / `purposeLabel` / `shownName` / `ROW_PURPOSES` / `LONGER_ROW`:**
  - purposes.ts:27-48, :59;
  - purposeRows.ts:13, :16-18, :48, :50, :71, :80;
  - selectionTotal.ts:7, :60;
  - commuterView.ts:40, :1161, :1164;
  - demandSums.ts:7, :273;
  - demandWorkerQuery.ts:5, :275, :396;
  - PurposeBreakdown.tsx:8, :69.
  - (`shownName` in Leaderboard.tsx:95 and realStations.ts:87 are other functions, untouched.)
- **No unit test, wiki page or doc reads any of these.** docs/code-map.md:441 names the file only.

## Same fault elsewhere: searched, none other
- **Searches run:**
  - English regexes on names (`/.../i.test(`): only purposes.ts and PurposeBreakdown.tsx.
  - Colour functions taking a name or label string: only `purposeColour`.
  - Colour maps indexed by `.name` or `.label`: only `COLOUR`.
  - Comparisons with `t(...)`.
  - Legends and swatches (`tipBullet`, `class="sw"`, `legend`).
- **Every other graph and legend carries its colour with a key:**
  - TripGraph's modes by `Layer` (TripGraph.tsx:34-35, :150);
  - splitTip.ts:50-54 (the colour travels with each row);
  - CommutersInspector.tsx:30-34 (mode arrays);
  - PurposeSplit (key).
- **Same shape, not broken, out of the build:**
  - StatusTag.tsx:75, :266, :279, :281 compare the shown wait text with `t()` of the same key. Both sides are in one language, so it works.
  - schedule.tsx:700 strips an English " day" from a translated day name. Only English "Holiday day" has one, so the strip does nothing elsewhere and needs nothing.

## Deletes
- purposes.ts: `ROW_NAMES`, `EVERYDAY_NAMES`, `purposeLabel`, `shownName`; `purposeColour`'s eight regex branches and its "event" colour.
- purposeRows.ts: `LONGER_ROW`, and `ROW_PURPOSES`'s name lists.
- PurposeBreakdown.tsx: the regexes in `coverage` and in the four "not modeled" checks.
- The wire field `names` in two messages (renamed `keys`).

## What the player will see
In Spanish, German, Japanese or any other language, selecting bubbles shows the Trip purposes section in colour: the pie, its key, and each purpose's swatch and day bars,
each in its purpose's colour, as English shows them today. The longer trips row stays grey, which is its own colour. The hovers on
the School, Airports, Medical and Attractions headings, which say what each covers, show in every language. English is unchanged. No new or
changed player text. One changelog item (selection panel area, `--fix`): "Trip purpose colours show in every language."

## Not asked for
Nothing. The four hovers are in the build because the task's Context names them and they come from the same fault in the same function.

## Edit time and derived state
- **Edit time: no change.** The work runs when a selection's rows arrive, as before. A string compare becomes a key compare. Nothing per edit or per frame touches the save.
- **Derived state: none.** The key is set once where a row is made. Labels are made at render.

## Production files
- trainworld/app/src/game/purposes.ts#purposeColour#ROW_NAMES#EVERYDAY_NAMES#purposeLabel#shownName
- trainworld/app/src/game/demand.ts#PurposeTrips
- trainworld/app/src/workers/demandProtocol.ts#FromDemand
- trainworld/app/src/workers/demandWorkerQuery.ts#query
- trainworld/app/src/workers/demandQueries.ts#flowsAt
- trainworld/app/src/workers/demandSums.ts#PurposePart#flowsBody
- trainworld/app/src/map/purposeRows.ts#ROW_PURPOSES#LONGER_ROW#purposeRows
- trainworld/app/src/map/selectionTotal.ts#restRows
- trainworld/app/src/map/commuterView.ts#regionalRows
- trainworld/app/src/ui/inspector/PurposeBreakdown.tsx#*
- trainworld/checks/t066-worker-check.mjs (expected list, as above)
- trainworld/checks/t325-bare-check.mjs (the compare at :129 reads `keys`)

## Overlap with open trees
- t5900 changes game/demand.ts, map/commuterView.ts and workers/demandProtocol.ts. The edits here are small and in other
  places (`PurposeTrips`, `regionalRows`, two message fields), so the risk is a rebase conflict only. Launch alongside it.

## Done command and tests (budget row: App logic)
- `npm run check --prefix trainworld/app`. The typecheck finds every reader once `purposeColour` and `PurposeTrips` take keys.
- One game run in Spanish:
  - `node trainworld/checks/play.mjs start nyc --port <yours> --query 'lang=es'`, then `wait.final()`.
  - Press a bubble (`wait.bubbles`, `act.press`) and `wait.selection("commuters")`.
  - Read the backgrounds of `.purpose-legend .sw` and `.purpose-heading .sw`. Each must be its purpose's colour, distinct, and only the
    intercity row (if shown) `rgb(138, 129, 123)`.
  - Hover the School heading's span: its hover is the Spanish `purposeBreakdown.coverSchool`.
  - One `shot("t7124-es")`. Then the same press in English (`reload` without the query) gives the same colours.
- No unit test. The typecheck plus one run covers it, and the rule (keys, never labels) is now the type.
- t066-worker-check.mjs and t325-bare-check.mjs are edited but not run in the tree (they are standing checks). Ask the orchestrator to run both once at landing.
- `node trainworld/checks/gates.mjs --change fix`

## Estimate and builder
- **Similar finished app fixes**, launch to landing (launches.jsonl, landings.jsonl):
  - T-7144: 36 min, +60/-57;
  - T-7166: 34 min, +51/-16;
  - T-7153: 19 min, +51/-22.
- **This one:** about +50/-90 over 11 files, plus the Spanish run (about 10 min with the trips calculated): **40-50 min**.
- **Builder:** Astra (Neon when Astra is out).

VERDICT: simplest
