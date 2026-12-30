# T-3836 plan: station and line names of a real network in the player's language

**Call made mid-build, 12-29 15:03 (orchestrator, to t3836b):** Neon PASS on the code. Finish: the remaining landing checks (typecheck, the app and pipeline tests you touched, gates, held saves near loading); the full Rust run is the landing's. No game run: our checker looks at it once world data has written the 42 names files with your 80% rule, after the landing. Say in the report what to look at (which city in which language, what must show) and the exact command that writes the 42 files. Fate: left with only those two.

**Call made mid-build, 12-29 17:20 (orchestrator, answering t3836c's question 1):** Agreed: when name:en is only a code (your existing line code pattern), don't split, the station keeps the name in the save. State the rule that way (the English part must be a real name), with R1 as a test case. A name:ar tag still wins as before. Rebase: leave your changes uncommitted and don't rebase; list your files in the report, and say whether master changed real_names.py or its test since your tree was made. The landing does the rebase. Question: "T-3836c: Cairo R1 and R2 both become الحي (district) when removing the English code, losing identity. I recommend excluding code-only name:en like R1 using the existing line code pattern. Agree or keep literal split? Also master advanced and agent-tree rebase commits WIP, forbidden by worker rules. I recommend leaving uncommitted for orchestrator rebase unless you have another method."

**Call made mid-build, 12-29 17:38 (orchestrator, to t3836c):** Review: your model is right, two loose ends in translation() (artifacts/trainworld/review/t3836c-T-3836-final-20261229172659075402-neon.md in the main checkout). (1) key() strips brackets, so '青衣 Tsing Yi (East)' with name:en 'Tsing Yi' loses its (East), and name:en 'R1 (East)' gets past the code test: compare folded text with the brackets kept, on both sides; those cases are refused. (2) A cut may not fall between two letters or digits of one word: 'Tsing Yi2 青衣' must not give '2 青衣'. Test cases for each, failing first. Then compare the 42 cities once more: Hong Kong should keep its 319 (list any it loses, with name and name:en), the others unchanged.

**Call made mid-build, 12-29 21:53 (orchestrator, answering t3836d's question 1):** Yes to both. (1) The Sendai lines: repair those endpoints, and any other existing English value that still holds a Japanese station name; list each one old -> new in the report. No other existing name changes outside cause 5. (2) Update the two expectations to 出町柳 and 谷上: unplatformed already drops 'Station' in English after cutting a platform (Epping), so the Japanese should do the same; T-8094 wrote those two from what the code gave, not as a rule. Limits: drop 駅 only where a platform ending was cut from the name, never from a name that merely ends in or contains 駅 (町屋駅前 stays), and never leave an empty name. Give old and new expectation in the report. Question: "T-3836: four existing Sendai English line values include 仙台駅. Replacing that endpoint with Sendai changes existing names outside #5. I propose allowing only these necessary endpoint repairs, listed individually. Also test_worded_endings expects 駅 kept for 出町柳駅1番線 and 谷上駅4･5番線. I propose updating both expectations to remove 駅 like 長岡京駅4番のりば for consistent platform cuts. Agree or preserve existing outputs?"

**Call made mid-build, 12-29 21:56 (orchestrator, answering t3836d's question 2):** Yes to all four. (1) Repair the Korean endpoints of the same four lines; the rule is the same in every language: an existing value that still holds a station name in the wrong script is repaired, and each one is listed old -> new. (2) Make it a rule, not a Sendai exception: a map label that is only two station names counts as no label when the line's own name says more, so the settings file's JR Senzan Line is used. List any other line this changes. (3) Keep 25%. Other map evidence is fine if it is simple (same name plus a stop in common); otherwise use settings, no new matching layer. (4) Renamed stops: the English of the name as saved, never the new station's name, and say in the report which stops those are, since the next Tokyo build should take the present names. You can decide further cases of this kind yourself: no existing right name lost, every changed one listed, unsure ones in the report instead of the file. Question: "T-3836 measurements: the same four Sendai lines also change Korean endpoints 仙台駅 -> 센다이. Two English rows would read Yamagata - Sendai Sendai - Okunikkawa / Sakunami because the map route label itself is endpoints. May I repair the Korean endpoints too and substitute JR Senzan Line for the duplicated English label via settings if no proper map label? Akechi Railway Akechi Line has 2/11 stops, KitaKyu 0/6 and many lines have no matching route. I plan to keep 25%, use other map evidence where possible and settings otherwise. For old renamed Tokyo stops propose English matching the saved historic"

**Call made mid-build, 12-29 22:05 (orchestrator, answering t3836d's question 3):** Yes to mending labels in the wrong script, and list them. But these three are the wrong line, too: Hakata - Omuta and Mojiko - Omuta (also the express) run on the Kagoshima Main Line, not the Nagasaki Main Line, which leaves it at Tosu. So the Japanese label is JR鹿児島本線 and the English one JR Kagoshima Main Line, with the endpoints as they are. Find out first where the Nagasaki name comes from: if the save itself has it, name that in the report for the next Fukuoka build; if your matching by stops picked it, the match is wrong and other lines may have it too, so check how many lines got a name whose route doesn't serve both ends of the line. Question: "T-3836: JR prefix fix repairs three mixed Fukuoka Japanese values JR Nagasaki Main Line 博多 - 大牟田 / 門司港 / 大牟田 急行 -> JR長崎本線 with same endpoints. These are wrong-script line labels, not endpoints. I propose accepting these repairs as well and listing them, keeping every fully correct value unchanged. OK?"

**Call made mid-build, 12-29 22:06 (orchestrator, answering t3836d's question 4):** On the Fukuoka lines (Hakata - Omuta, Mojiko - Omuta, its express): they are the Kagoshima Main Line. If the wrong name is in the save, give the right one in the names file in every language it writes, through the settings file, and report where realauto got the name, so the next Fukuoka build is right. Keep the check simple: a chosen map line must serve both end stations of ours; use it to list suspects in all 42 cities, fix only the ones you are sure of, and list the rest in the report. Don't change realauto's choice of line names beyond the two-code rule. Question: "Fukuoka: all three saves labels themselves say JR Nagasaki Main Line Hakata - Omuta / Hakata - Mojikō / Hakata - Omuta express. The map has JR長崎本線 for that label, so fallback-only settings cannot correct it without changing priority. Propose exact full saved-line keys in settings for just these three as an explicit exception before composing endpoints (whole line unavailable in map), en and ja, with the normal component keys still map-first. OK?"

**Call made mid-build, 12-29 22:06 (orchestrator, to t3836d):** Yes: a full saved line name in the settings file always wins over the map, for en and ja. Make that the plain rule (full line name: settings first; the parts, label and station: map first), written in one line where the file is read, not an exception for Fukuoka. Correct names: JR Kagoshima Main Line with the save's own ends, and the express likewise. Add the city or country to the key so the same text elsewhere isn't touched.

**No mixed languages (Anita, 12-29, typed to world data; overrides the text below):** "i feel like we should maybe not translate paris to korean for koeran players. i feel like using the native name or english is prob fine?" Rule, in `real_names.build`: a city keeps a language only if at least 80% of its named stations have a name in it; otherwise that language goes from its stations and its lines alike, and the player sees the name in the save. English and the city's own language are always kept. Counted on the 42 files: every language kept has 82% or more (Sendai in Korean is the lowest), every one dropped 53% or less (Taipei in Korean and Japanese, Paris in Korean 14%, Berlin in Japanese 4%, the rest under 10%). Goes in with landing B, with one unit test (a language under and one over the limit; English under it stays); world data then writes the 42 files again. The files there now still have the mixed ones.


**Call made mid-build, 12-29 11:50 (orchestrator, to t3836):** Reviewed by Neon: the model is right, two faults to fix, each with a test (artifacts/trainworld/review/t3836-T-3836-final-20261229114647758970-neon.md). (1) No branch for Russian: shorten every language's route name the same way, without pick_name, in real_names.py itself (t8248 still owns realauto.py; you may import its ARROW). (2) A name splits into end stations only when both sides are stops of the line; 'Osaka - Kobe Line' with only Osaka a stop is a name of its own. Then write the six scratch cities again, say which names changed, run the same tests and gates, and report in 8 lines. No rebase.

**Settled after the check (world data, 12-29; T-3836-check.md). Where the text below differs, this holds.**
- **A doesn't wait for T-8248.** `real_names.py` takes a line's name apart itself: a code in front, then "first - last" or one station, then " express". It must work on today's names and on T-8248's. The line below that says `save_service` already does this is wrong for master.
- **A names file is optional in `cmd_resave`**: no file beside the source save means none is copied, with a line in the output; a file with a row that finds no station or line stops it.
- **"Line 1" and " express" are translated too, in A** (instead of section 5's ask). "Line N": the game's own wording for a numbered line, read from the app's locale files, never copied into Python. " express": a small table for the languages A writes: ja 急行, ko 급행, ru экспресс, zh-Hans 快车, zh-Hant 快車, ar سريع. A code such as JC or U2 stays.
- **B comes after A** and after I have written the files for the shipped cities, so its game run has Osaka's. B also needs: the dev server answers 404 for a missing names file (it answers 200 with the page today, `vite.config.ts:118-142`, both places); `open_save` takes the names before the save is decoded, so a failed load can't leave them for the next one.
- C stays a task of noritetsu's, for its next refresh.

VERDICT: simplest. A finished city's names are looked up by name and place in the kept country file and written to a small file beside its save. The app swaps them in once, when a new game starts. No city is extracted or built again.

The design (`T-3836-design.md`) carried the names through extraction, joining and `realsave`. This replaces its landings 1 and 2.

**Rule for a player:** a new game on a real network uses your language's names where the map has them.
Exceptions, all "keep": no name in the map, so today's name stays; a name already in your language's letters stays (an English player keeps "Osaka", a Japanese player keeps a Japanese name); codes ("7", "U2", "JC", "Line 1") stay. Later language changes and existing games change nothing.

## 1. Where the names live
`data/packs/real/<city>.names.json`, one file per city, all languages in it:
- `stations`: `[name today, x, y, {"ja": ..., "ko": ...}]`, x and y in whole millimetres as the save stores them.
- `lines`: `[number in the save, name today, {"ja": ..., "ko": ...}]`, each name finished.

**Keyed by name and place, not by name alone.** One name can be two places in a city: Osaka's Shoji and Owada each are. Not by node number either: `realnet.py resave` runs in every release build (`freeze.py:893`) and may renumber nodes, but keeps names and places to the bit.

**Not in the save's header.** An app refuses a save whose header has a field it doesn't know (`headerUnread`, `saveFile.ts:413`), so an open tab on the old app could not start a real network.

**Joined stations:** each station gets its own row. The game goes on showing the one it shows today (`named`, then the oldest).

**Line names are put together, as you expected, but in the pipeline and not at the start of the game.** T-8248's names split into code, end stations and " express" (`save_service`, `realauto.py:1787`, already does it). The two ends are swapped for their names in the language. A code that is really a name ("Gyeongui-Jungang Line") is swapped too if the map has it. **t8248 changes nothing.**

## 2. Landings
**A. Pipeline (world data).** New `pipeline/real_names.py`, `write(city, save, out)`:
- Station: the nearest stop of the country file within 400 m whose shown name, `name:en` or `name` is the same after dropping case, accents, punctuation and brackets. Take `name:en`, `name:ja`, `name:ko` from the nearest one that has it.
- The plain `name` also counts as the country's language: Japan ja, Korea ko, Russia ru, China zh-Hans, Taiwan and Hong Kong zh-TW, Egypt ar. Only if it is in that script and has no Latin letters.
- Line with a name of its own: looked up **per line**, among routes that call at a quarter or more of its stations and whose name is the same or ends with it, the same name first, then the most stations. By name alone, Tokyo's two Shinjuku Lines (Toei and Seibu) both came out as Seibu.
- That name is shortened as `line_name` (`realauto.py:277`) does, and a "(first - last)" at its end goes if today's name has none. " express" and a "（1）" at the end stay.
- `cmd_ship` (`realnet.py:1568`) calls it after each save it writes. `cmd_resave` copies the file across and stops if any row no longer finds its station or line, so names can't go missing unseen. `freeze.py:110` lets `.names.json` through.
- Command to write them for the shipped files as they are: `real_names.py [city ...]` (the orchestrator runs it; workers aren't allowed to).

**B. App and sim (trainworld orchestrator).** After T-8252 (same area, `wasm/saves.rs`).
- `NewGame.tsx:132`: also fetch the names file and keep only the current language's rows in `NewGameSpec.names`. 404 means none; any other failure is the same message as the save's.
- `clockSaveOpen.ts:391` passes them to `openNetwork` (`clockGround.ts:835`) for a fresh game only, which hands them over just before `load`, beside `set_load_level`.
- `wasm/saves.rs`: `set_load_names(...)`, taken by the next load and applied in `open_save` beside `tidy_network`: one pass over the stations and lines, before anything is derived. No edit, no undo step. A row whose station or line has another name today is skipped.
- A renamed line with no symbol gets today's bullet as its symbol (`letterOf` of the old name, worked out in the app), so the bullet never changes.
- **`names.rs` `shouting` needs a fix with it.** It takes "JR" plus kanji for a word in capitals, on every load: "JR河内永和" becomes "Jr河内永和". 13 Osaka names and two Moscow ones (НИИАТ, ЦНИИТМАШ) break. Fix: a part with a letter outside the Latin alphabet is never in capitals.
- `vite.config.ts:206`: copy `.names.json` too.

**C. More languages** (section 6), any time.

| | Old names data (none) | New names data |
|---|---|---|
| **Old app** | as today | as today, it never asks for the file |
| **New app** | 404, today's names | names in the player's language |

A and B can land in either order.

## 3. Cities and time
- **Fresh extraction: none. Save step: none. 0 hours at 4 cores.** All 42 shipped cities took 155 s on one core, mostly reading the country files.
- **The seven built by hand take part.** Stations found: Tokyo 98%, Seoul 99%, Sendai 96%, Paris 99%, London 78%, New York 44%, Toronto 20%. The last three have almost no ja or ko names to lose.
- **Tokyo gains most.** Its names are Japanese for everyone today. An English player gets 98% of its stations and 109 of 133 lines in English.
- More languages than expected work now, from the plain `name`: Russian in Moscow and St Petersburg (99% and 100%), Simplified Chinese in 16 cities (98-100%), Traditional in Taipei (100%), Arabic in Cairo (95%).
- Little or nothing yet: the cities of Europe, the Americas, Australia, India, Singapore and Istanbul, and Hong Kong, whose names mix both scripts. They wait for C.
- Size: about 343 KB for all 42, at most 47 KB for one (Tokyo), against a 157 KB save. A player downloads one city's.

## 4. Joining, matching and line choice
- They can't depend on language: they are done and saved before the names are looked up, and the save's bytes don't change. In the game, stations join by distance and links (`complexes.rs`), never by name.
- The other way could have broken them: extraction groups stations by the name's text (`realnet.py:520`).
- Is the lookup as good as carrying the names through? Compared with the map stop each station was built from, over the stops whose source has the name: Osaka Japanese 1,488 of 1,503 the same, Korean 1,135 of 1,138, Moscow Russian 1,160 of 1,163. The rest are other spellings of the same place. It also finds 264 Korean names in Osaka that the source stop lacks. Seoul has no map source to compare with (it is built from timetables); 99% of its stations are found in both languages.

## 5. What players would see
"=" is today's name. An English player sees the first column, but for Osaka's 62 stations written in Japanese today (53 get English: 尼崎 becomes Amagasaki).

| Osaka | Japanese | Korean | | Seoul | Japanese | Korean |
|---|---|---|---|---|---|---|
| Osaka | 大阪 | 오사카 | | City Hall | 市庁 | 시청 |
| Osaka-Umeda | 大阪梅田 | 오사카 우메다 | | Gangnam | カンナム(江南) | 강남 |
| Shin-Imaimiya | 新今宮 | 신이마미야 | | Hongik Univ. | 弘大入口 | 홍대입구 |
| Juso | 十三 | 주소 | | Yongsan | 龍山 | 용산 |
| Takarazuka | 宝塚 | 다카라즈카 | | Incheon | 仁川 | 인천 |
| Nishi-Akashi | 西明石 | 니시아카시 | | Sadang | サダン(舍堂) | 사당 |
| JR Namba | JR難波 | JR난바 | | Seongsu | ソンス(聖水) | 성수 |
| Kansai Airport | 関西空港 | 간사이공항 | | Sinimun | シニムン(新里門) | 신이문 |
| Tennoji | 天王寺 | 덴노지 | | Hoegi | フェギ(回基) | 회기 |
| Itami | 伊丹 | 이타미 | | Jonggak | チョンガク(鐘閣) | 종각 |
| A Osaka - Kakogawa | A 大阪 - 加古川 | A 오사카 - 가코가와 | | Line 1 Yangju - Incheon | Line 1 楊州 - 仁川 | Line 1 양주 - 인천 |
| HK Tsukaguchi - Itami | HK 塚口 - 伊丹 | HK 쓰카구치 - 이타미 | | Line 2 Seongsu | Line 2 ソンス(聖水) | Line 2 성수 |
| NK Kansai Airport - Namba express | NK 関西空港 - なんば express | NK 간사이공항 - 난바역 express | | Line 4 Jinjeop - Sadang | Line 4 チンジョプ - サダン(舍堂) | Line 4 진접 - 사당 |
| H Hirahata - Tenri | H 平端 - 天理 | H 히라하타 - 덴리 | | Gyeongui-Jungang Line Yongmun - Munsan | = with 竜門 - ムンサン(汶山) | 경의·중앙선 용문 - 문산 |
| Airport Express | 空港急行 | = | | Sillim Line | = | 신림선 |

**Moscow:** all three see today's names; the map has Korean for five stations and Japanese for none. A Russian player: Okruzhnaya Окружная, Kievskaya Киевская, Belorusskiy vokzal Белорусский вокзал, Delovoy Tsentr Деловой центр, Tsaritsyno Царицыно, Ostankino Останкино, Universitet Университет, Chistye prudy Чистые пруды, Nekrasovskaya Некрасовская, Depo Депо. Lines: Lvovskaya - Tsaritsyno Львовская - Царицыно, 5 Belorusskaya 5 Белорусская, 14 Nizhegorodskaya 14 Нижегородская, 12 Vostochnoe Izmaylovo - MTsK Dubrovka 12 Восточное Измайлово - МЦК Дубровка, Paveletskiy vokzal - Uzunovo Павелецкий вокзал - Узуново.

Ask Anita: in line names, "Line 1" and " express" stay English in every language ("Line 1 용산 - 동인천"). "Line 1" could use the game's own word for a new line (1호선), and " express" would need a word per language. Do both, or leave them? I'd do both, as a follow-up; nothing here waits for it.

## 6. C: more languages at the next refresh
Task: **the country files keep station and line names in all the game's languages.** `noritetsu/extract.py:63` (stations) and `:73` (routes): add `name:<code>` for en, ja, ko, es, pt, de, fr, tr, ru, ca, id, it, pl, ar, and `name:zh`, `name:zh-Hans`, `name:zh-Hant`. Nothing reads them but `real_names.py`, so no other output changes. Leave out `int_name` and `name:latin`: `pick_name` reads those, and today's names would change.
Chinese: `name:zh-Hans` is Simplified, `name:zh-Hant` Traditional. Plain `name:zh` counts as Simplified in China and Singapore, Traditional in Taiwan and Hong Kong, and nowhere else. No converting one into the other.
After a refresh only `real_names.py` runs again (about 3 minutes); no city is rebuilt for it. It is noritetsu's file: its orchestrator lands it, and `real_names.py`'s language list grows with it.

## Tests, done, checks
- **A:** `pipeline/test_real_names.py`, made-up stops: two places with one name; two lines with one name; ends, " express" and a named code swapped; a code kept; a name already in the script kept; resave stops on a lost row. Done: `venv/Scripts/python.exe -m unittest trainworld/pipeline/test_real_names.py`.
- **B:** Rust, citing `docs/architecture.md` "Real networks": a load with names renames by name and place, skips a row that doesn't fit, keeps the bullet, and the saved game opens with the same names; "JR河内永和" and "НИИАТ" stay as they are. Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test names`, then `npm run check --prefix trainworld/app`. Budget row: **App logic**, its one run a new Osaka sandbox in Japanese (`play.mjs`), with A's file for Osaka.
- Docs: `docs/architecture.md` "Real networks"; `docs/localization.md:98` (names from the data are no longer always in their own language).
- Edit time ok: nothing runs after the start. Derived state: the names file, written with each save it belongs to, checked at each release build. Limits: none. Goals: none further away. Sonnet for all three.

VERDICT: simplest

## For landing B's builder (world data, 12-29)

- The 42 files are in `trainworld/data/packs/real/<city>.names.json`, 1.08 MB together. Stations are [name, x_mm, y_mm, {lang: name}], lines [index from zero, name, {lang: name}].
- Traditional Chinese is zh-TW, Simplified zh-Hans: match them to the app's own language codes. Osaka has ja and ko, Tokyo en and ko, Moscow ru.
- Istanbul, Madrid, Delhi, Melbourne and Toronto have a file with nothing in it: an empty file, and a missing one, must work like today.
- The files are not in freeze 20261229-083719. Test against `data/packs/real` in the tree; 8800 shows the names from the first freeze after 12-29 13:40.

## Landing B, calls of 12-29 (orchestrator)

- Landing A is on master (042f98bb4), T-8252 too. Build B only. T-8179's landing changes `wasm/saves.rs` as well and goes in first: keep your lines there few and together.
- The no-mixed-languages rule (80% of a city's named stations) belongs in `pipeline/real_names.py` with its test: do it here, so world data can write the files again. English and the city's own language are always kept.
- A game look is ours after your report: Osaka in Japanese, Tokyo in English, Paris in Korean (stays as it is), Delhi (empty file).

## Production files

- `trainworld/app/src/ui/NewGame.tsx`
- `trainworld/app/src/workers/clockSaveOpen.ts`
- `trainworld/app/src/workers/clockGround.ts`
- `trainworld/app/vite.config.ts`
- `trainworld/sim/src/track/wasm/saves.rs`
- `trainworld/sim/src/track/names.rs`
- `trainworld/pipeline/real_names.py`
