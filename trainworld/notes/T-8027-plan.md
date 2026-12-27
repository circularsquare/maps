# T-8027 plan: places have everyday names, not official ones

The check (`notes/T-8027-check.md`) passed this plan, and its fixes are in the text below.

Written 2026-12-27 against master 3faf20a66. Paths start at `trainworld/`. The names, old -> new: `notes/T-8027-names.md`. Nothing in data/ or app/ was written; the rule was run by a scratch script over the live packs.

## What is wrong, and where it isn't
- **What a zone shows** is `zone-names.json`'s hand-set name, else the registry's name with only brackets and " CC" taken off (`zoneNames.ts` `cleanName`). That cleaning changes 4 of 4,944 zones. Russia's zones came from the boundary file as "X District" and "X Urban Okrug", 121 of its 179 have no hand-set name, so 58 show the official form.
- **`market.places` is not a source.** No official name reaches a player from it. `demand.ts` (`SHOWN`, `INTERCITY_PLACES`, `intercityPlaceName`) already takes a place's name from its zone's shown name. 6,771 of its 11,715 entries belong to zones that no longer exist, which is where most of the "City of ...", "County" and "District" counts came from. A place's `regionName` only lends the ending " region", so Tomsk shows "Tomsk region".
- So every screen follows one function, `zoneName(id, raw)`, and fixing it fixes them all.

| Where a player meets the name | Source |
|---|---|
| Zone sheet, top bar, map labels, cities table, search, saves panel, trip explorer's city names, leaderboard, records | `CITIES[].name` (`cities.ts`, from `zoneName`), through `tPlace` |
| Long-trip lists, "X region" in the trip explorer | `INTERCITY_PLACES` and `intercityPlaceName`, from `CITIES[].name` (Latin letters in every language) |
| A new game's slot name | `newGameName` in `saveFile.ts`, `zoneName` again |
| Japanese and Chinese | `i18n/place-names-zones.json` by zone id. It is official there too: Sochi's Chinese name says "Sochi resort city area" |

## Simplest model
**Invariant: a zone shows its hand-set name, else the name `zone_aliases.py` wrote for it, else the registry's name. No reader cleans a name itself.**

- `pipeline/zone_aliases.py` already runs after every solve, over every zone, with each zone's town list. It also writes `app/src/game/zone-shown.json`, `{zone id: name}`, for zones with no hand-set name whose everyday name differs from the registry's. 61 entries today: 58 in Russia, plus Rotterdam, Minneapolis and Lloydminster, which `cleanName` does now.
- **The rule:**
  - A registry name with no word for a kind of authority only loses its brackets and " CC", as today.
  - The words: district, rayon (raion, rajon), okrug, municipality, municipal, resort town, "city of", "town of", governorate, oblast. Not county, parish, borough, Kreis or "X City": those are everyday names somewhere (Kern County, Batangas City).
  - With such a word, the zone takes the name of its main city: the city or town in its list with the most people for its distance from the zone's centre, people / (10 km + distance). The name is the town's own (`p[0]` of its row in `places.json`) if that is in Latin letters, else the first of its other names (`p[5]`) that is; a town with neither is passed over.
  - With no town of known population, it keeps its own name without those words.
- **Tried on names set by hand:** of the 107 hand-named zones whose registry name has such a word, the rule gives the hand-set name in 90. 9 of the other 17 are the same town in another spelling (Bərdə for Barda) or with "City"; in 7 the hand picked another city of the zone or the area's own name (Novorossiysk, not Anapa); one has no town with people, where the rule gives "Local of Madibeng". Spellings are what hand-set names are for; 5 of Russia's need one.
- **A name once written stays while its town does.** The script reads its own last file first, so a change in OSM's populations can't flip Noginsk to Elektrostal in a later run. A zone with a kind word keeps its earlier name only if that is still the name (as above) of a city or town with people in its list; otherwise it is worked out again. So a zone redrawn away from its town gets a new name, and a stripped name gives way once the zone has a town with people. Every other zone is worked out afresh each run. A redraw that leaves the old town inside keeps the name; delete the line to have it worked out again.
- **What gets no line:** an id no longer in the registry, and a zone with a hand-set name (hand-set always wins over a kept one).
- **Clashes** (the same name twice in one country): a hand-set name, or a registry name shown as it is, wins over a written one. Between two written names, kept or new, the zone with more `localTrips` in the registry keeps it (the registry has no head count; this is there for every zone and grows with it). The loser shows its registry name, and the script prints a line asking for a hand-set one. None today.

Why nothing simpler works:
- *Hand-set names only* (no code) fixes today's list, but the next country or redraw brings the same fault back.
- *At the source* (`plan_zones.zone_name`, `centre_name`): the planner has no town list, only urban centres over 100,000, so Borzya (29,000) can't be found; and a built zone's registry name isn't rewritten. `zone_name` stays the planner's own, for ids and matching units.
- *In the app*: `zone-aliases.json` has no distances and drops towns under 20,000, and the rule would need copies in `pack_gate.py` and `place_names.mjs`.

Track rule rows: none added or removed. Goals: none touched.

## What changes
1. **`pipeline/zone_aliases.py`**: new `shown_name` (the rule, one zone) and `shown_names` (all zones: gone ids and hand-set zones left out, earlier names kept while their town is there, clashes settled and printed). `main` writes both files.
2. **`app/src/game/zone-shown.json`** (new): copied from `../artifacts/trainworld/scratch/t8027/zone-shown.json`, one entry a line. It lands with the code, since the app imports it.
3. **`app/src/game/zoneNames.ts`**: `zoneName` reads hand-set, then `zone-shown.json`, then the raw name. `cleanName` goes. `zoneAliases` is unchanged and keeps the registry's name searchable.
4. **Achievement records**: a record keeps the city's name as text, so "Krasnodar Municipality" would no longer find its city. A new `cityOfRecord(name)` in `app/src/game/cities.ts` finds the city that shows the name, else the one whose registry name or hand-set alias it is (`zoneNames.ts` exports a small test for that; Sochi's old form is a hand-set alias). It never reads the town names in `zone-aliases.json`. In `achievements.ts`, `cityShown` uses it, for the city steps, bus, tram, water and intercity lines only. Corridors keep today's lookup by shown name, under its own name `stationShown`, because theirs are station names: "San Jose" is a hand-set alias of Southern Mindoro.
5. **`tools/place_names_rules.mjs`**: `cleanName` goes; a new `shownName(id, raw)` reads the two files. `tools/place_names.mjs` and `checks/place_names_match.mjs` call it. `textsOf` uses the raw name as it is (a bracketed one is never within 2 letters of the shown name).
6. **`checks/pack_gate.py` `browser_row`**: the same three steps instead of its own copy of the cleaning. **`tools/place_names_check.py` `main`** reads `zone-shown.json` between the hand-set and the registry name too.
7. **`pipeline/freeze.py`**: `zone-shown.json` joins `CARRIED_GAME` (it is keyed by zone id like its neighbours), so freezes, the sync and the game copies take it along. `tools/country/backup.py` `SHARED` and `tools/claude_audit.py`'s list get it too.
8. **Docs**: `docs/zones.md` "Names" (the "Automatically" bullet becomes the rule; "Hand-set names" says what is still theirs: statistical areas, spellings, English names, clashes), `docs/world-run.md` (the `zone_aliases.py` step, the `freeze.GAME` list), `docs/adding-a-country.md` step 4, `docs/code-map.md`.

## Readers of what moves
Owner of the shown name after this: `zone_aliases.py` for the worked-out one, `zone-names.json` for the hand-set one.
- `cleanName`: `zoneNames.ts:17,34`; `place_names_rules.mjs:92,116`; `place_names.mjs:25,124` (`:25` the import); `place_names_match.mjs:11,30`; a copy as three regexes at `pack_gate.py:1084-1086`
- `zoneName`: `cities.ts:41`, `saveFile.ts:1431`, `zoneNames.ts:39`
- `zone-names.json`: `zoneNames.ts:8`, `pack_gate.py:1083`, `place_names_match.mjs:21`, `place_names.mjs:29`, `place_names_check.py:87,98` (change 6), `plan_sources.py:75` with `plan_zones.py` `carried_names` (below), `tools/zonediff/build.py:47` (a review page, untracked, leave it)
- `zone-aliases.json`: unchanged
- `cityShown`: `achievements.ts:167-171` (city records), `:178` (corridors, which move to `stationShown`)

## What a rename could break
| Keyed by name? | Finding |
|---|---|
| Saves, shared links, leaderboard rows, shonei-server | No: zone ids. The server holds no zone names. Slot names and fare area names players already have stay as they are |
| Achievement records | Yes, change 4 |
| `holiday_places.csv`, `assign_places`, market rows | No: by point, id and place number |
| Japanese and Chinese names | By id, but matched to the old name. The rerun below; until then those players see what they see today |
| Search | The registry's name stays an alias. Sochi's shown form today is not quite its registry name, so it goes in by hand (`res`) |
| Browser gate | Waits for the shown name; change 6 keeps it equal. A zone new in a run has no line yet in either place, so both use the raw name. Never edit `zone-names.json` while a run is building |
| Replans (`carried_names`) | Reads hand-set and plan names. It may carry "Balakovsky District" to a new row; the rule names the new id Balakovo after the solve. No change |

## Order, and the Europe run (T-7559)
No registry write, pack, row or solve is needed.
1. **Land the code with the rebuild queue empty** (landings of `pipeline/` are refused while a job runs). It fixes the 53 names the rule gets right, and 5 more except for spelling. The landing may include `zone-shown.json` because master's own list doesn't have it yet.
2. **The orchestrator adds the hand-set names** from `../artifacts/trainworld/scratch/t8027/hand-names.json` (36 names and Sochi's alias) to the main checkout's `zone-names.json`, uncommitted, as `docs/adding-a-country.md` says, then runs `venv\Scripts\python.exe trainworld\pipeline\zone_aliases.py` once. Expect the 5 respelled zones to leave `zone-shown.json`, and no other change in it.
3. **They reach master with the next freeze and sync.** If steps 1 and 2 are done before T-7559 is queued, its own freeze carries them. If not, wait for that run to end; nothing in either task depends on the other.
4. **After the sync**, `node trainworld/tools/place_names.mjs --zones --redo <ids>`, the 89 ids in `../artifacts/trainworld/scratch/t8027/redo-ids.txt` (named, because "Krasnodar Municipality" still passes as a match for Krasnodar), then `tools/place_names_check.py --dry` (China and Taiwan; needs pypinyin, its header says how) and, if it drops only wrong matches, without `--dry`; then `node trainworld/checks/place_names_match.mjs`. Commit `app/src/i18n/place-names-zones.json`. `place_names.mjs` asks Wikidata.

## What the player will see
Sochi, Krasnodar, Borzya and 86 other places have the name people use, everywhere the game names them. Searching for the old name still finds them. No new controls and no in-game strings; place names need no string review. Changelog: one item, area "other", such as "Places in Russia and a few other countries now have their everyday names, like Sochi and Krasnodar".

## Not asked for
- Hand-set names outside Russia (31 of the 36): statistical areas and joined-up names such as Zuidoost-Noord-Brabant, now Eindhoven. They follow the rule already in docs/zones.md; the doubtful ones are listed for her.
- Long-trip lists show Latin names in Japanese and Chinese, unlike the rest of the game. Its own small task, if wanted.
- Many Indian zones are named after a small block instead of their main town (Airayan, 1.8 million people). Its own task, if wanted.

## Edit time and derived state
Edit time: nothing runs per edit; two small lookups per zone at load, less work than the cleaning they replace. Derived state: `zone-shown.json`, written by the step that already writes the aliases, at the same moments.

## Deletes
- `app/src/game/zoneNames.ts` `cleanName`
- `tools/place_names_rules.mjs` `cleanName`
- `checks/pack_gate.py`: the copied cleaning in `browser_row`

## Production files
- `trainworld/pipeline/zone_aliases.py#shown_name#shown_names#main` (first two new)
- `trainworld/pipeline/test_zone_aliases.py` (new)
- `trainworld/pipeline/freeze.py#CARRIED_GAME`
- `trainworld/app/src/game/zone-shown.json` (new)
- `trainworld/app/src/game/zoneNames.ts#zoneName#cleanName#wasNamed` (`wasNamed` new)
- `trainworld/app/src/game/cities.ts#cityOfRecord` (new)
- `trainworld/app/src/game/cityOfRecord.test.ts` (new)
- `trainworld/app/src/game/achievements.ts#cityShown#stationShown#FIRSTS`
- `trainworld/tools/place_names_rules.mjs#cleanName#shownName#textsOf` (`shownName` new)
- `trainworld/tools/place_names.mjs#cities`
- `trainworld/checks/place_names_match.mjs#places`
- `trainworld/checks/pack_gate.py#browser_row`
- `trainworld/tools/place_names_check.py#main`
- `trainworld/tools/country/backup.py#SHARED`
- `trainworld/tools/claude_audit.py#KNOWN_DIRTY_GAME_JSON#SYSTEM_PROMPT`
- `trainworld/docs/zones.md`, `trainworld/docs/world-run.md`, `trainworld/docs/adding-a-country.md`, `trainworld/docs/code-map.md`

## Tests and done command
New `pipeline/test_zone_aliases.py`; its comment cites docs/zones.md "Names". Fixture: a temporary root with a small registry and town lists, as `pipeline/test_register.py` `_setup_root` makes them. It must show:
- a kind word gives the main city, also where the names share nothing (Kavkazsky District, Kropotkin)
- a bigger town far away doesn't win (Voskresensk over Orekhovo-Zuyevo), a big city 8 km off does (Perm)
- no town with people: the name without its kind; a town whose own name isn't Latin goes by its first Latin other name, and is passed over with none
- Kern County, Batangas City and Oberbergischer Kreis stay; "Rotterdam [The Hague]" is Rotterdam
- a hand-set name gets no line, also where the last file had one; an id gone from the registry loses its line
- a kept name stays when populations change, goes when its town leaves the list, and a stripped one goes once a town has people
- a clash: hand-set and registry names win; of two written ones the zone with more `localTrips` keeps it, also when the smaller one's was kept

New `app/src/game/cityOfRecord.test.ts`, on the real files, citing the same section: "Krasnodar Municipality" and "Krasnodar" both find Krasnodar, "Rotterdam [The Hague]" finds Rotterdam, "The Hague" and "Yokohama" find nothing. It also reads `achievements.ts` as text and fails if the corridor line calls `cityShown` ("San Jose" would become Southern Mindoro). Sochi's old form needs step 2's alias, so the test leaves it out.

Commands, from the maps root (all allowed for a Claude worker by `tools/worker_allowlist.py`):
- `venv/Scripts/python.exe -m unittest trainworld.pipeline.test_zone_aliases` (new)
- `npm run test:ts --prefix trainworld/app src/game/cityOfRecord.test.ts` (new)
- `venv/Scripts/python.exe -m unittest trainworld.pipeline.test_run_done` (on master: 25 pass, under 1 s)
- `venv/Scripts/python.exe -m unittest trainworld.pipeline.test_freeze_carry` (on master: 35 pass, 55 s)
- the typecheck: `npx --prefix trainworld/app tsc --noEmit -p trainworld/app`, and `node trainworld/checks/gates.mjs`
- One game run: `node trainworld/checks/play.mjs start res --port <the brief's>`, one screenshot. The top bar says Sochi, and searching "Resort Town" finds it.

A worker may not run `zone_aliases.py` itself (refused by the allowlist), which is why the first `zone-shown.json` is copied in and the orchestrator's run in step 2 is the check on it. Stop rule: if that run changes any line other than the five respelled ones, the script and this plan disagree; find out why before the freeze.

Budget row: App logic. No benchmarks.

## Estimate
About 45 minutes, a guess from the size (one script, small edits to its readers, four docs); I found no landed task that matches closely. Builder: Claude Sonnet; the work follows existing patterns. Orchestrator's steps 2 to 4: about 15 minutes, plus waiting for the freeze.

VERDICT: simplest
