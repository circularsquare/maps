# Localization

How the game's text is kept by language. The plan and its reasons are in `research/localization.md`;
this file is the rules. The languages are `LANGS` in `i18n/intl.ts`: English (the source) and 15 more, Arabic written right to left (`isRtl`).

## Files

All in `app/src/i18n/`:

| File | Holds |
|---|---|
| `index.ts` | `t`, `tRich`, the `language` signal, `setLanguage`, and the formatting helpers in the current language (`tNumber`, `tList`, `tSeries`, `tSpaced`, `tDate`, `tCountry`, `tCompact`, `tDuration`) |
| `calendar.ts` | `weekdayLong(i)`: the full weekday name in the current language for the game's weekday index (0 is Monday); use it rather than a list of English day names |
| `intl.ts` | `LANGS`, and the same formatting with the language passed in; no signals or DOM, so workers and Node checks may import it |
| `messages/en.json` | Every English message, the source. Bundled with the game |
| `messages/<lang>.json` | The translations; a missing key shows the English. Fetched when the language is chosen |
| `context.json` | One note per key for translators: where it shows (button, hover, notice), and each placeholder with an example value |
| `glossary.json` | The game's terms, a one-line meaning and one rendering per language |
| `sources/<lang>.json` | For each translated key, the English it was translated from; a key whose English has changed since is stale. Written with the first translation |

Messages are [ICU MessageFormat](https://unicode-org.github.io/icu/userguide/format_parse/messages/),
formatted by `intl-messageformat` (about 33 KB minified, 10 KB gzipped). Tags (`<b>`) are not parsed: `<`
is plain text.

## Writing a message

- **Keys** are `<file>.<name>`, both camelCase: the file the text first lives in without its extension
  (`remove.question` for `game/remove.ts`, `lineInspector.trains` for `LineInspector.tsx`), then a short name
  for what it is. A key keeps its name when the code moves. Text used by several files goes under `common.`.
  One key per meaning, not per English wording: "Keep" on two different questions is two keys, since another
  language may word them differently.
- **Every key gets a note** in `context.json`, written with the message.
- **A key no code uses any more** goes with `node trainworld/checks/l10n.mjs drop <key> [<key> ...]`, which takes it
  out of `en.json`, `context.json` and every language's `messages/` and `sources/` at once (a key left in one of them
  fails the check). Not by hand or with sed.
- **A sentence is one message.** Never join pieces of a sentence in code ("Fares cover " + chip + " of costs"):
  write `"Fares cover {share} of costs"` and pass the piece as a value; another language moves `{share}`
  where its grammar wants it. Joining whole sentences is fine only where each is a message of its own.
- **Choices wrap whole sentences.** `{built, select, true {Remove {what}? Nothing is refunded.} other {Remove
  {what}?}}`, not `Remove {what}?{built, select, true { Nothing is refunded.} other {}}`. Pass a boolean for a
  yes/no select; `t` turns it into `true` or `false`, so the options are `true` and `other`. A word chosen by a
  code value is a select too (`{effect, select, lose {...} stop {...} other {...}}`).
- **Plurals** are ICU plurals on the count: `{count, plural, one {# stop} other {# stops}}`, `#` being the count
  written in the language's digits. Never `n === 1 ? "stop" : "stops"` or `plural()` in new code. Japanese and
  Chinese have only `other`; German and Spanish `one` and `other` as English (Spanish also `many`, which falls
  back to `other`).
- **Lists** are made in code with `tList(names)` ("a, b and c", "a、b、c") and passed as one value; items in a row
  with no "and" ("5 track, 2 stations", "5 track、2 stations") with `tSeries`, never `.join(", ")`.
- **A phrase a message puts straight after a word** ("Trips per day{where}") is passed through `tSpaced(phrase)`:
  a space in front in English, none in Japanese and Chinese. Never `" " + phrase`.
- **Formatting happens in code**, never in the message: numbers, money, distances, durations and dates are
  formatted first (`tNumber`, `tDate`, `game/format.ts`) and passed as text. The only number a message formats
  is a plural's `#`. `{n, number}` and `{d, date}` are refused by the check. English numbers are en-US's; English
  dates and times follow the browser's first English locale (en-GB's "6 Nov, 14:05"), else en-US's.
- **Pieces that are nodes** (a chip, a coloured figure): `tRich("trackHover.fareCover", { share: <Chip .../> })`
  returns children for JSX. `t` returns a string and takes only text, numbers and booleans.
- **Apostrophes**: a lone `'` is text ("don't"). `''` is one apostrophe; `'{'` is a literal brace.
- **Read while rendering.** `t` reads the language signal, so a component or computed that calls it redraws on
  a change. Text kept in a signal or the save (a question asked, a notice) stays in the language it was made in.

## Numbers, money and durations

`game/format.ts` writes every figure in the current language. English keeps the game's own forms; Japanese and
Chinese take theirs, as Intl (ICU) writes them for the locale.

- **Short counts and money** (`count`, `money`, `moneyShort`, `moneyCash`, `millions`, `pointsShort`): English
  "763k", "1.17M", "$74.0M", "$6B", "$10-55M". `count` and `moneyShort` keep two significant digits to 99,999 ("1.0k", "12k")
  and three above ("125k", "1.25M", "12.4M"); `shorten` is the one place that writes k, M, B, T and Q (T-4911, T-4917).
  Japanese, Chinese and Korean count by ten thousand, with the same figures: 1.2万, 12.5万, 125万, 1.23億 (`MYRIAD_UNITS`
  in `i18n/intl.ts`: 万 億 兆 in Japanese, 万 亿 万亿 in zh-Hans, 萬 億 兆 in zh-TW, 만 억 조 in Korean, which has no 천);
  below 10,000 they write 5,200. Any other language gets the value English shows (after English's
  rounding) to as many significant digits, in `Intl.NumberFormat(lang, { notation: "compact" })`
  (`i18n/intl.ts` `formatCompact`, through `compactOf`), and so do `millions`, `moneyCash` and `millionsRange` in every
  language: $7400万, $60億 in Japanese. Money is "$" before the figure in every language, a minus
  "−" before that. Exact sums (`moneyExact`, `exact`) keep en-US's commas in every language. T-2798: the symbol is
  the player's currency's ("£", "€", "¥", "₩"; `game/currency.ts` has the rates), and a T (trillion, 兆) follows B
  for yen and won. T-2860: 44 currencies in all (`CURRENCIES` is the picker's order: USD EUR GBP JPY CNY KRW CAD AUD
  INR MXN, then by code); a symbol ending in a letter carries its space ("CHF 2.90", "kr 20.00"); a player who has
  not chosen starts on the currency of the first browser language that says one (`defaultCurrency`): a language with a
  region by its region (en-GB, es-MX), a plain ja, ko or zh by yen, won and yuan, zh-Hant by Taiwan's dollar (T-3316), the first such entry in the
  list wins (`["ja", "en-US"]` is yen); any other plain language says nothing; USD when none does.
  Each game keeps its display currency across devices and in downloaded files (T-3572). Choosing one
  also sets this browser's default. New games, including real networks, older saves without a choice,
  and Community views and copies use that default. An unknown code stays in the save until the player
  picks another currency. In the meantime the browser's default applies.
- **Durations** (`duration`, `minutesText`, `playedText`, `minText`, `minRound`, `i18n/intl.ts` `formatDuration` and
  `formatDurationMin`): English `"42s"`, `"4min 8s"`, `"45min"`, `"1h 5min"`, `"2h"`, `"25h 10min"` (no space inside
  each part, a space between parts, zero trailing part omitted, over a day kept in hours; see `docs/text-style.md`).
  Japanese `42秒`, `4分8秒`, `45分`, `1時間5分`, `2時間`; zh-Hans `4分8秒`, `45分钟`, `1小时5分`; zh-TW `4分8秒`,
  `45分鐘`, `1小時5分`; Korean `4분 8초`, `45분`, `1시간 5분`; German `4 Min 8 Sek.`, `1 Std. 5 Min`; Russian
  `1 ч 5 мин`. The shape is English's in every language; the words are each language's own, from its
  translators (`inspector.min` and the old `playtime.*` messages), in `DURATION_UNITS`, a table every
  language must fill. Parts are apart where the language spaces words (`SPACED`).
- **Standalone / decimal minutes** (`headway`, `headwayText`, and `game/tripText.ts` `minNum1`/`minFix1` under an hour)
  go through the `inspector.min` message: `"5.5 min"`, `5.5分`, `5.5分钟`, `5.5分鐘`.
- **Units** km, m, mi, ft, km/h, mph and m² stay as written in every language: they are international, and
  Japanese and Chinese players read them so in games and on maps.

## What is never translated

- Save data and anything stored: ids, kinds, slot keys, the names a player gave.
- Station, line, zone and place names from the data (they are the data's, in their own language). Registry
  cities, zones, basemap labels and CJK/Korean place search results are exceptions (below).
  New games on [real networks](architecture.md#real-networks) use station and line names from the
  map in the selected language where the city has enough translations. Later language changes
  leave those names alone. Missing translations and names already in the target
  script keep the saved wording. Line codes stay, numbered lines use `lineActions.defaultName`
  and an express suffix uses the language's word for express.
- Logs, `console.*`, thrown errors that only a developer sees, the `?debug` readouts, checks' output.
- Message keys, CSS classes, `data-*` values other than `data-tip`, URLs.
- The privacy and terms pages (the English is the binding text). The licence notices are on the about page
  (anita.garden), outside the game.

Text that looks like player text but is not, and stays inline, gets an `// i18n-ignore` comment on its line or
the line above, so the scan stops counting it.

## City names

The registry's cities (rows with no `kind`) and zones show in Japanese and Chinese by their
Wikidata labels: cities in `i18n/place-names.json`, zones (T-3318) in `i18n/place-names-zones.json` (`place_names.mjs
--zones`; `tPlace` fetches that file the first time a ja or zh name is asked for, and a zone shows Latin until it
arrives). Both are `{ id: { q, ja, "zh-Hans", "zh-TW" } }`, read through
`tPlace(id, latin)` (`i18n/places.ts`) where a city's name is shown. A missing label, an unmatched city
(`q: null`) and every other language show the Latin name. Labels: ja's own; zh-Hans from zh-hans, zh-cn, then zh
(through OpenCC to Simplified); zh-TW from zh-tw, zh-hant, then zh-Hans through OpenCC s2twp. A city is matched to the
item with the most sitelinks among those Wikidata's search finds for its shown name that have a coordinate within 60 km
of its centre; a town inside the unit named for the place, a museum or camp, and a former country never count, and an
item named otherwise than the place is now shown is matched again (T-3450, `tools/place_names_rules.mjs`;
`checks/place_names_match.mjs` fails on any such match).

`node trainworld/tools/place_names.mjs --opencc <opencc-js folder>` adds the cities not yet in the file (rerun it
after a join, with and without `--zones`; `HAND_LABELS` in the tool sets names by hand: Osaka's metro is 関西, the
Ruhr zone ルール地方), `--relabel` fetches every known item's labels again, `--redo id,...` matches those ids again. A
wrong match the rules miss is fixed by adding the right item to `PINNED` in `place_names_rules.mjs` and running with
`--redo <id>`. Search in the new game
sheet and the map search box find a city by its shown name as well as its Latin one (`cityMatch` in `game/search.ts`;
`isRegistryCity` stays on the Latin name). Every place a city's name is worded (hovers, the status tag, saves panel,
guide, records, bubble tags, diagram labels) reads it through `tPlace`; an achievement record keeps the Latin name and
is translated when shown.

**Basemap labels and place search** (T-2586): basemap symbol layers prefer OpenMapTiles' `name:<lang>` property
(`name:zh-Hans`/`name:zh-CN`/`name:zh` for Simplified Chinese; `name:zh-Hant`/`name:zh-TW`/`name:zh` for Traditional
Chinese) before falling back to Positron's guarded English/Latin label, updated live without reloading tiles
(`map/basemap.ts` `setBasemapLanguage`). In the search box, place-list hits show the place's native alias where the
player's language reads it (`game/placeList.ts` `displayPlaceName`, for `ja`, `zh-Hans`, `zh-TW`, `ko`), using the
local names Japan, China, Taiwan, Hong Kong and Korea already keep.

## Workers

Workers send codes and figures, never words; the main thread words them (as `game/issues.ts` does the track
model's refusals). A worker that must write text imports `i18n/intl.ts` for formatting and is passed the
language with its job.

The clock worker's notices and save reasons are sent as message keys (`"clockWorker.newer"`, `"issues.internal"`);
`game/loadText.ts` `workerText` turns a key into text on the main thread. Default names written into a save
("Saved game", "Bus 3") are the save's data and stay as made; so do diagnostic details in logs.

## Names kept in lists and constants

A list read by index (`DAY_KIND_NAME`, `MONTH_LONG`, `PERIODS[i].name`, `TERRAIN_NAMES`) keeps its shape and reads its
message when read: `game/lazyText.ts` `lazyTexts([...keys])` for a plain list, a `get name()` in an object literal
for a record. A constant text that only a few files read is `export let X = ""` set by an `effect` that calls `t` (as
`heldTip`, `IDLE_TIP`). Where code compares a name with a literal, the object carries a stable `id` beside the
translated `label` (`CostTerm` in `game/trip.ts`).

## Choosing a language

`setLanguage(lang)` fetches that language's messages, then sets `language` and `<html lang>` (its
code), and asks canvas text to be measured again (`tw-fontchange`). At startup `i18n/index.ts`
awaits the language's messages at its top level, so every module that imports it, `main.ts` among them, runs
and first renders in that language; English is bundled and waits for nothing, and a failed fetch opens in
English. Workers (no document) skip this and are passed their language. At startup the language is,
in order: `?lang=<code>` in the address (not remembered), the player's pick on this device (localStorage
`trainworld-lang`), the first of `navigator.languages` that is offered (`zh-TW`, `zh-HK`, `zh-MO` and any
`zh-Hant` give zh-TW, other `zh` zh-Hans; English ranked first keeps English), else English. `?lang=pseudo`
shows every message in ⟦ ⟧ over the English, so text still inline stands out on screen.

**Offered languages** are `OFFERED` in `i18n/intl.ts`, now all 16;
a new language joins once released (below). Settings shows the Language row
(`ui/SettingsTab.tsx`, right under the first row's Help and account buttons), and the start menu the same picker
(`ui/LanguageSelect.tsx`) in its foot line, on the menu and the new game sheet alike (T-2753, T-3630), while `OFFERED` has two
languages, and with `?lang=` in the address lists all of `PICKER` so a language can be seen before release.
Each language is listed by its own name (`LANG_NAMES`, never translated); the globe icon's hover names the row
and says that non-English text is translated by AI. A pick takes effect at once, without a reload (panels
redraw; text already made, such as an open question or a notice, keeps its language), and is remembered on
this device.

## Fonts

`--font` (`ui/style.css`) follows `<html lang>` and element-level `[lang]` attributes (`ja`, `zh`/`zh-Hans`/`zh-CN`/`zh-SG`, `zh-TW`/`zh-Hant`/`zh-HK`/`zh-MO`, `ko`, `ar`): Nunito first everywhere (its Latin, Latin extended, Vietnamese and Cyrillic subsets, `game/fonts.ts`), so Latin letters and digits, and so
tabular figures, are the same in every language and no Latin name in a panel changes font partway (T-5581); then the language's own face. Japanese: Zen Maru Gothic
(`ui/zenmaru.css`), then Hiragino Sans, Hiragino Kaku Gothic ProN, Yu Gothic, Meiryo, Noto Sans JP, Source Han Sans JP. Traditional Chinese (`zh-TW`, `zh-Hant`, `zh-HK`, `zh-MO`): Huninn (jf open-huninn, rounded like Zen Maru, SIL OFL; Google Fonts'
111 woff2 slices self-hosted in `public/fonts/Huninn-400-*.woff2`, 2.5 MB in all, `i18n/huninn.css`; a page
loads only the slices its text uses), then PingFang TC, Microsoft JhengHei, Noto Sans TC, Source Han Sans TC. Huninn has no bold, so
Chinese turns off the browser's made-up bold (`font-synthesis-weight: none`) and sets `.h` headings at 16px instead.
Simplified Chinese (`zh-Hans`, `zh-CN`, `zh-SG`, bare `zh`): Hanzi Round (T-2936), which is Chill Round M (Warren2060/ChillRound, SIL OFL; Zen Maru
Gothic completed to GB2312) cut into 12 woff2 slices, `public/fonts/HanziRound-400-*.woff2`, 1.5 MB in all,
`i18n/hanziround.css`. It covers GB2312 and the whole level 1 list of the Table of General Standard Chinese
Characters; the font's Reserved Font Name forbids keeping its name in a cut, so the family is renamed inside the
files and in CSS, and the licence text is `public/fonts/OFL-HanziRound.txt`. Slice 0 is punctuation, slice 1 the
hanzi the zh-Hans messages and place names use, then GB2312 in 500-650 character pieces. Fallback: PingFang SC,
Hiragino Sans GB, Microsoft YaHei, Noto Sans SC, Source Han Sans SC (for the rare hanzi outside GB2312). Korean: Pretendard, Apple SD Gothic Neo, Malgun Gothic, Noto Sans KR, Source Han Sans K. Arabic: Parastoo (SIL OFL; Google Fonts' Arabic
subset, regular to bold in one 22 KB file, `public/fonts/Parastoo-arabic.woff2`, `i18n/parastoo.css`), then Geeza Pro, Segoe UI, Tahoma, Noto Sans Arabic. Chinese never falls into Zen Maru, which lacks a third of common Simplified hanzi and draws
Japanese glyph shapes. In Japanese and Chinese the page sets `text-autospace` (the small gap between hanzi or kana
and Latin letters or digits, so messages carry no space for it); Japanese lines break between phrases
(`word-break: auto-phrase`). The line height is the page's fixed 1.45 in every language. MapLibre's own CJK/Korean
labels (`localIdeographFontFamily`, `map/mapView.ts` `ideographFont`) follow the language's font stack at startup (T-2586, T-5212).

## The check

`node trainworld/checks/i18n.mjs` (smoke runs it) fails on: a key in a translation or `context.json` that
English lacks, or in `sources/` that the translation lacks; a duplicated key; a message that does not parse; a placeholder missing, added or of another kind
than the English; a select without one of the English options; a plural option the language has no category
for; a formatted argument or a tag; an English key without a note or not shaped `file.name`; a checked glossary
term the English uses whose rendering the translation lacks (a key listed in the term's `except` is let off).
It reports each language's progress (translated, stale, without a source; `--stale` lists them) and then counts
the player text still written inline in `app/src`, per folder (`--list <folder>` lists each, file:line). That
count is zero (T-4355), so a new line in it is a string to move or to mark `// i18n-ignore: <why>`. Whole files of data or
diagnostics (`game/currency.ts`, `saveState.ts`, `crashCount.ts`, `freezeTrace.ts`, `oomRetry.ts`, `workers/clockPatch.ts`,
`demandTrace.ts`) are skipped by the scan (`SKIP` in the check).

**Texts worded by vehicle** (`{vehicle, select, ...}`). `other` stands for exactly one kind, so a kind nobody worded
is a fault and never reads as "train": a text names all but one of every kind, or of one group in
`game/vehicleKinds.ts` (rail, the bus and ferry panel). Six trip texts, listed in the check, are also shown for a
trip over several kinds: they name every kind and their `other` is "ride". In dev the game also logs a console error
when a text is shown for a vehicle it wasn't worded for. A function that words a vehicle has no "train" default: the
caller names the vehicle, or the typecheck fails.

To add a kind of vehicle, add it to `VEHICLES`, and to a group in `VEHICLE_GROUPS` only for texts it can show (not a
group whose texts it never reaches, such as `rail` for a kind without capacity resources). The check then lists
every text that needs words and the typecheck the tables. `--vehicles` prints the texts worded by vehicle, those
under another placeholder name too, to read through.

## Translating

For the release sweep, use `trainworld/tools/brief.py <task-id> --no-start --kind translate --files none` on the release tree for all languages and the final sample review.

For a new language, Claude translates and reviews. Each unit of work goes through passes by
different agents (the reasons: `research/localization.md` 5). The tools are `checks/l10n.mjs` (its header lists
the commands), `checks/i18n.mjs` (faults) and `checks/l10n-shots.mjs` (screenshots).

**Units.** One language and one scope: `--folder <dir under app/src>` (the keys of that folder's files, `.` for the
root), or `--keys <prefix,...>` to split a big folder or take the keys no file is named after (`common.`).
`l10n.mjs status` lists keys, words and progress per folder; a unit of 150-400 keys suits one translator. Each
language's files are shared: `merge` takes a lock and writes through a temp file, so translators of one language
work at once on different scopes. zh-TW is translated from the English like the others, never converted from
zh-Hans. Every agent works in its own scratch folder and never edits `messages/` or `sources/` by hand.

**Pass 1, translate** (an Opus agent per unit; a wrong meaning here is quiet):
1. `node trainworld/checks/l10n.mjs batch <lang> <scope> --out <scratch>/batch.json`: each key still to do (new,
   or `was` and `wasFrom` when the English has changed since) with its English, note and glossary terms.
2. Write `<scratch>/tr.json`, `{ "key": "translation" }`, following the style below, one panel's keys together
   so they agree. A string you doubt goes in `<scratch>/doubts.md` with why, for the review.
3. `node trainworld/checks/l10n.mjs merge <lang> <scratch>/tr.json`; fix every fault it prints and merge again.
4. `node trainworld/checks/l10n.mjs lint <lang> <scope>` (Chinese also `--opencc <dir>`); fix each warning or
   leave it with a reason in doubts.md.

**Pass 2, back-translate** (a fresh agent, Helium is enough): `l10n.mjs back <lang> <scope> --out
<scratch>/back-in.json` gives each key and its translation only. Prompt: "Translate each `text` into plain
English as literally as the meaning allows, keeping `{placeholders}` and ICU syntax as they are; the key names
where it shows. Do not open en.json, context.json, glossary.json or any batch file. Write `{ key: English }` to
<scratch>/back.json."

**Pass 3, review** (a fresh Opus agent that did not translate): `l10n.mjs compare <lang> <scratch>/back.json
<scope> --out <scratch>/compare.json` gives each key's English, note, translation and back-translation. Prompt:
"For each key, compare the back-translation with the English and list every change of meaning: a lost or added
not, a number or unit changed, per day read as a day ago, the wrong subject or object, a cost read as a profit,
a select option or plural branch that says something else, a glossary term rendered otherwise. Then read each
panel's translations together, as a native player of a rail game would, and rewrite whatever is stiff,
machine-made or inconsistent between neighbouring keys, following the style rules in docs/localization.md. Write
fixes as `{ key: translation }` to <scratch>/fix.json, merge them (`l10n.mjs merge`), run lint, and report each
meaning error found and each rewrite with a few words why." Meaning errors go back into the review's report for
the orchestrator; a unit with more than a few is translated again by a fresh Pass 1 agent.

**Pass 4, cross-checks** (the reviewer, at the end): `l10n.mjs lint` clean or explained; for zh-TW once the
same scope's zh-Hans is reviewed, `l10n.mjs opencc <scope> --opencc <dir>` and a look at each difference (most are
Taiwan words, 月台 against 站台; the rest is a slip in one of the two).

**Pass 5, screenshots** (the reviewer, on its own Vite after claiming cores): `node trainworld/checks/l10n-shots.mjs
http://localhost:<port>/ <artifacts>/trainworld/<agent>/ --langs en,<lang> --tabs <the scope's tabs>`, then a
look for clipped or wrapped labels, English left, mixed fonts and boxes for missing glyphs. It prints rows
taller than English's and buttons whose text is clipped. Fixes to wording go through merge; layout fixes are
the orchestrator's to hand out.

OpenCC for `--opencc`: `npm install --prefix <scratch>/opencc opencc-js`, then pass
`<scratch>/opencc/node_modules/opencc-js`.

**Style.** The English's voice in every language: plain, short, a little cute, never a pitch.
- Glossary first: the first rendering of each term, unless the term's notes say otherwise; trips and rides stay
  apart. A rendering that reads wrong in one message is a doubt for the review, not a quiet change.
- Keep every `{placeholder}`, select option and plural; Japanese and Chinese have only `other` (`{count,
  plural, other {#駅}}`). Placeholder values are already formatted (numbers, money, distances) and names come
  from the data in their own language: write around them.
- No space between hanzi or kana and Latin letters, digits or a placeholder (the page adds the gap). Full-width
  punctuation in Japanese and Chinese (、。，！？：；（）); ASCII digits. Periods only on full sentences, as in
  the English; labels and hovers that are phrases end bare.
- Japanese: labels and buttons as plain nouns or short verb phrases (撤去, 線路を削除); full sentences in
  です・ます; katakana only where Japanese players use it; never 〜することができます.
- Chinese: short and plain; 你 or no pronoun, never 您; no 赋能, 无缝, 沉浸式. zh-Hans is mainland usage, zh-TW
  Taiwan's (捷運, 公車, 月台, 轉乘, 預設, 載入, 背景執行; click 按一下, double click 按兩下, right click 按右鍵,
  key combinations with + as in Shift+按一下).
- Narrow places (the note says button, segmented, short or narrow): no longer than the English looks; lint
  flags them.

**Splitting the whole UI.** About 4,000 keys, in five scopes: `ui`
A-L and L-Z (`--keys` lists), `ui/inspector`, `game`, `map` with `workers`, `diagram` and the root, and
`common`. Agents of one language translate different scopes at once;
reviewers start on a unit once its translation is merged. Back-translation, review and screenshots of a unit
can run while its language's next unit is being translated.

**Releasing a language**: once `l10n.mjs status <lang>` shows every key done and none stale, and every unit's
review is in, add the language to `OFFERED` (`i18n/intl.ts`). Every English string added or changed after that
shows as stale (`checks/i18n.mjs --stale`) and shows in English until the release sweep
translates it (above, `batch` picks the stale keys with their old translation and old English).
