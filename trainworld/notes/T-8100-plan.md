# T-8100: the junction card says plainly what meets and which way

12-28, from master, by reading only. One landing, Sonnet, about 45 lines. It shares no file with T-8098 and can go before or after it; which routes cross is T-8098's.

## Still there? Yes, all four

- **Directions are English everywhere.** `compass()` in `app/src/game/places.ts` returns the English word. The card, search tags and one place name in the demand view (`commuterView.ts`) show it as it is.
- **Two ends can both read "southeast (southeast)".** `parseJunction` adds the direction to a doubled name even where the name is that direction.
- **A row for several lines shows one wait.** `junction_info` (`wasm/service.rs`) makes a row per pair of pieces, but a wait belongs to a pair of tracks. `res_of` takes the first wait any of the row's lines has, so the others' waits and crossings
  are missing, and "Waiting it saves" is off too.
- **"5 tracks meet"** counts pieces of track (`n.ports`).

## Rule

An end is named by the station it leads to, else its direction, in the player's language. Two ends never share a name while there is a way to tell them apart. A row's figures cover all its trains.

## Steps

1. **`places.ts`:** `compassWord(dx, dy)` gives `t("places.compass", { way: compass(dx, dy) })`. The card, `search.ts#direction` and `commuterView.ts` use it. `compass` stays for `stationNames.ts`, which writes a saved
   English name.
2. **`parseJunction`:** for ends with the same name: if it is a station's and their directions all differ, add the direction, as now. Otherwise add the side: sort them by `dy` (north to south) where they run more east to west, else by `dx`. The first and
   last are the north and south (or east and west) side, any between are the middle. It uses the `dx`, `dy` the card has.
3. **`junction_info`:** collect the node's junction waits once. For a row, each of its lines (and way) has its own: the wait shown is the average over the row's trains, the load is the highest, and "Crosses" lists every
   route that any of them crosses. That can be the row's own route, where its lines cross each other on the way; today such a row has a wait and no reason. No trains at a level: 0. The array's shape stays.
4. **`JunctionInspector.tsx`:** the line under the title drops the number.

Goes: `res_of`, `n.ports` on this card, the `ports` placeholder.

## Player text

| Key | Where | Old | New |
|---|---|---|---|
| `junctionInspector.sub` | under the title | Level +1, 5 tracks meet | Level +1 |
| | with a flyover | Level +1, 5 tracks meet, with a flyover | Level +1, with a flyover |
| `places.compass` (new key) | an end's name, search tags, demand view | east, northeast, north, northwest, west, southwest, south, southeast | the same words, now translated |
| `junctionInspector.endWhich` (new key) | an end's name | Kanayama (southeast) | the same, now translated: `{name} ({which})` |
| `junctionInspector.side` (new) | in those brackets | southeast (southeast), twice | southeast (north side), southeast (south side) |
| | | | also: east side, west side, middle |
| `commuterView.farPlace` (new key) | a place far from any station | 12 km northeast | the same, now one message: `{distance} {way}` |

Kept as they are: "{from} to {to}", "Crosses {list}", "trains per hour, wait per train", the hover on the picture and the rest of the card.
Only "north side", "south side", "east side", "west side" and "middle" are new words for Anita to see, and the line that gets shorter.

**Translations:** five keys with their notes in `context.json`. `sub` goes stale and shows in English until it is translated, so these keys go through one `l10n.mjs batch` and `merge` before the next publish (the orchestrator's). Until then
the direction words stay English, as today.

## Checks

UI row: typecheck, `node trainworld/checks/i18n.mjs`, one screenshot of a card with two ends the same way. Rust tests of the changed module. One case added to `junction_inspector_and_delay_split` (`wasm/tests/blueprint_tests.rs`), no new test: a third line
beside the main one on other tracks of the same pieces. The row's wait is the average by trains, and its "Crosses" holds what either line crosses.

## Stop and report if

- a line passes the junction twice in different rows and its wait can't be told apart (today it can land on either): leave it and say so;
- another part of the app reads the English word from `compass` as a value.

## Production files

- `trainworld/app/src/game/places.ts#compassWord`
- `trainworld/app/src/game/search.ts#direction`
- `trainworld/app/src/map/commuterView.ts`
- `trainworld/app/src/ui/inspector/JunctionInspector.tsx#parseJunction#JunctionInspector`
- `trainworld/sim/src/track/wasm/service.rs#junction_info`
- `trainworld/sim/src/track/wasm/tests/blueprint_tests.rs`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
