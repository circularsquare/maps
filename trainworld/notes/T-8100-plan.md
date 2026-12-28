# T-8100: the junction card says plainly what meets and which way

12-28, from master, by reading only. Checked 12-28 (`T-8100-check.md`, passes with fixes), its four fixes are in, no third look needed. One landing, Sonnet, about 60 lines. It shares no file with T-8098 and can go before or after it; which routes cross is T-8098's.

## Still there? Yes, all four

- **Directions are English everywhere.** `compass()` in `app/src/game/places.ts` returns the English word. The card, search tags and one place name in the demand view (`commuterView.ts`) show it as it is.
- **Two ends can both read "southeast (southeast)".** `parseJunction` adds the direction to a doubled name even where the name is that direction.
- **A row for several lines shows one wait.** `junction_info` (`wasm/service.rs`) makes a row per pair of pieces, but a wait belongs to a pair of tracks. `res_of` takes the first wait any of the row's lines has, so the others' waits and crossings
  are missing, and "Waiting it saves" is off too.
- **"5 tracks meet"** counts pieces of track (`n.ports`).

## Rule

An end is named by the station it leads to, else its direction, in the player's language. Two ends never share a name. A row's lines all wait for the same thing, or for nothing.

## Steps

1. **`places.ts`:** `compassWord(dx, dy)` gives `t("places.compass", { way: compass(dx, dy) })`. The card, `search.ts#direction` and `commuterView.ts` use it. `compass` stays for `stationNames.ts`, which writes a saved
   English name. The search tag's "city, direction" goes through `tSeries`, which writes the comma of each language.
2. **Names are made when the card draws.** `parseJunction` keeps each end's station (or none) and its `dx`, `dy`, and no words. A small `portNames(ports)` called in the component makes them, so an open card follows a change of language. For ends with the
   same name, in this order:
   - a station's, and their directions all differ: the direction in brackets, as now;
   - two or three: the side. Sorted by `dy` where they run more east to west, else by `dx`; the outer two are the north and south (or east and west) side, a third is the middle;
   - four or more: all of them numbered in that order, no sides: "southeast 1". Behind a station's name the number goes in brackets, "Kanayama (1)", since "Kanayama 1" reads as another station.
3. **`junction_info`: a row per way through and per wait.** Collect the node's junction waits (`ResKind::Junction`) once. A line belongs to the wait it owns there, or to none, and rows are grouped by in end, out end and that wait. So lines that wait for
   nothing share one row with no wait and no "Crosses", and nothing is averaged. The array's shape stays; the crossing numbers in it now point at these rows.
   - "Crosses" can name the row's own route, where lines on its other tracks are crossed. Leaving that out would show a wait with no reason.
   - The card names each route once in "Crosses", since two rows can have the same route.
   - The totals ("Waiting it saves", "Busiest crossing") need no change: they add up or compare rows.
4. **`JunctionInspector.tsx`:** the line under the title uses a new key, `junctionInspector.level`. `node trainworld/checks/l10n.mjs drop junctionInspector.sub` takes the old one out of `en.json`, `context.json` and every language (the command
   exists, line 161). Reusing the key would fail `checks/i18n.mjs` in 15 languages, whose texts still ask for `{ports}`.

Goes: `res_of`, `n.ports` on this card, `junctionInspector.sub`.

## How many rows a busy junction gets

Counted from saves with a small Python reader, no game run. "At most" gives every pair of tracks that lines use a row of its own; tracks that wait for nothing share one, so the real number is lower.

| Save | Rows on all cards | The ten busiest cards together |
|---|---|---|
| big (336 lines) | 3,400 -> at most 3,421 | 42 -> at most 51 |
| Boston, day 1287 (279 lines) | 5,758 -> at most 7,035 | 65 -> at most 82 |
| Sao Paulo, day 1546 (32 lines) | 543 -> at most 672 | 52 -> at most 88 |

No card on these passes 12 rows. Some small cards could still pass twice today's: 56 of Boston's 2,251 (none over 8 rows) and 4 of Sao Paulo's 214, the most at nodes 760 and 2308 (at most 12 rows for 4). The builder counts the two at Sao Paulo (below).

## Player text

| Key | Where | Old | New |
|---|---|---|---|
| `junctionInspector.level` (new key, `sub` goes) | under the title | Level +1, 5 tracks meet | Level +1 |
| | with a flyover | Level +1, 5 tracks meet, with a flyover | Level +1, with a flyover |
| `places.compass` (new key) | an end's name, search tags, demand view | east, northeast, north, northwest, west, southwest, south, southeast | the same words, now translated |
| `junctionInspector.endWhich` (new key) | an end's name | Kanayama (southeast) | the same, now translated: `{name} ({which})` |
| `junctionInspector.side` (new) | in those brackets | southeast (southeast), twice | southeast (north side), southeast (south side) |
| | | | also: east side, west side, middle (the third of three) |
| `junctionInspector.endNumber` (new) | four or more ends the same way | southeast (southeast), each time | southeast 1, southeast 2, ...: `{name} {number}` |
| `commuterView.farPlace` (new key) | a place far from any station | 12 km northeast | the same, now one message: `{distance} {way}` |

Kept as they are: "{from} to {to}", "Crosses {list}", "trains per hour, wait per train", the hover on the picture and the rest of the card.
Only "north side", "south side", "east side", "west side" and "middle" are new words for Anita to see, and the line that gets shorter.

**Translations:** six keys with their notes in `context.json`. They go through one `l10n.mjs batch` and `merge` before the next publish (the orchestrator's). Until then they show in English in every language, as the direction words do today.

## Checks

UI row: typecheck, `node trainworld/checks/i18n.mjs`, one game run: a screenshot of a card with two ends the same way, the language switched while it is open, and the rows counted on nodes 760 and 2308 of
`artifacts/trainworld/feedback/discord/bug-reports/1581669589178388552-2-trainsworld-sao-paulo-day-1546.save`. Rust tests of the changed module. One case added to
`junction_inspector_and_delay_split` (`wasm/tests/blueprint_tests.rs`), no new test: a third line beside the main one on other tracks of the same pieces, crossing nothing. It gets a row of its own with no wait and no
crossing, and the main line's row keeps its figures.

## Stop and report if

- either Sao Paulo card has more than 8 rows (twice today's 4): report the number and a picture;
- a line passes the junction twice in different rows and its wait can't be told apart (today it can land on either): leave it and say so;
- another part of the app reads the English word from `compass` as a value.

## Production files

- `trainworld/app/src/game/places.ts#compass#compassWord` (new: `compassWord`)
- `trainworld/app/src/game/search.ts#*`
- `trainworld/app/src/map/commuterView.ts`
- `trainworld/app/src/ui/inspector/JunctionInspector.tsx#parseJunction#JunctionInspector#portNames` (new: `portNames`)
- `trainworld/sim/src/track/wasm/service.rs#junction_info`
- `trainworld/sim/src/track/wasm/tests/blueprint_tests.rs`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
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

In the language files and their sources only the dropped key goes.

## Asked by the track lead (12-28, 02:44), part of the build

One picture of the junction card on the `throat` scene from `connect_tests.rs`, with lines on both groups: it shows the new words, and that the
two groups no longer wait for each other. Light mode, into `artifacts/trainworld/scratch/t8100/`. The track lead sees it before the landing.
