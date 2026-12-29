## For Anita

**I recommend choosing station and line names in the player's language when they start a real network.** Keep those names for the rest of that game.

Today, the game usually shows station names in Latin letters. A Japanese player starting in Osaka can see the English spelling even when the map has the Japanese name.

### How many names do we have?

I counted the local map data for the 20 countries and territories where we offer real networks.

| | Has a name marked with a game language | Has none marked |
|---|---:|---:|
| Stations | 28,051 | 54,929 |
| Lines | 1,458 | 8,648 |

These are whole country counts. Several routes belonging to the same line count once.

I also checked the built networks for 35 of the 42 cities players can choose.

| | Has a name marked with a game language | Has none marked |
|---|---:|---:|
| Stations | 7,769 | 5,571 |
| Lines | 612 | 876 |

I couldn't establish the answer for another 46 stations or for the seven cities built separately.

A missing language label doesn't mean the station has no name. A German station can have its German name without anyone marking it as German.

### What players would see

The game offers English, Japanese, Simplified Chinese, Traditional Chinese, Spanish, Portuguese, German, French, Turkish, Russian, Korean, Catalan, Indonesian, Italian, Polish and Arabic.

The map data we keep today has station names marked as English, Japanese or Korean. For lines it keeps only English.

I'd support all 16 languages wherever the map supplies them. We can keep the other languages the next time we collect the map data.

* Show the name in the chosen language when we have it. Otherwise show the name players see today.
* Keep line numbers and letters such as 7 and U2 in every language.
* When several stations share a name, use the same station that gives the whole group its name today.
* Changing the language later changes the menus. Station and line names stay as they were. Anything the player types stays exactly as typed.
* Games players already have stay unchanged.

**Download size.** With the translations we keep today, I estimate about 39 KB extra across the 35 cities together, at most 15 KB for one city, Osaka. Players download only the city they choose. I don't know yet how much the other languages would add.

**Ask Anita:** Is choosing the names when a game starts enough, or should changing the language later also change every name the player hasn't edited?

--- for the orchestrator

**Simplicity verdict: PASS** for choosing once at New Game. Store the available spellings with their source station or line through the build. Resolve once on import. Keep the ordinary saved name thereafter. No matching after edits, translation history or new player rename flag.

**Evidence and counts**

* `trainworld/TASKS.md:304–305` gives the Japanese request and design call. It names no separate note. I found no T-3836 design file. `trainworld/TASKS.md:417–419` gives T-8193's current state.
* `trainworld/app/src/game/realNetworks.json:1` lists 42 cities. `trainworld/pipeline/realauto.py:158–167,293–298` maps them to the 20 local country extracts.
* `trainworld/app/src/i18n/intl.ts:4–19` offers all 16. `noritetsu/extract.py:63–75,174,202` explains the limited labels in the local files.
* Country counts read `noritetsu/data/proc/<country>/stops.pkl` and `rels.pkl`. Count station and halt records, then the five rail route kinds grouped by route master or standalone route. These are source records, including services the city builder excludes. `trainworld/pipeline/realauto.py:102–104,339–345,601–610`.
* Country station labels overlap. English 27,146, Japanese 10,791, Korean 10,629. All 1,458 labelled lines have English.
* City sample used `artifacts/trainworld/scratch/t8145/extract/<city>_real.json` and `osm_<city>.json`, joining source keys to the country records. These are staged networks before final station joins, not a count decoded from shipped saves.
* City labels overlap. English 7,728 stations, Japanese 2,564, Korean 2,172. All 612 labelled lines have English. Only 75 lack a reference.
* Size estimate is gzip of compact alternate names differing from today's strings, keeping references. 2,611 station rows and 17 line rows, 39,126 bytes against 1,680,767 shipped bytes. Final serialization and additional languages remain unmeasured.
* `trainworld/pipeline/realauto.py:250–290,470–476,500–508,733–745` selects Latin spellings, borrows names for unnamed stops and discards station alternatives.
* `trainworld/pipeline/realnet.py:21–35,412,523–564,874–881` handles the different feeds, station grouping and reference preference.
* `trainworld/sim/src/bin/realsave.rs:250–251,444–447,502,551–557,624–625` writes names. `trainworld/sim/src/joined_names.rs:24–37,47–58` chooses the joined name. Its named flag already serves this purpose and cannot identify player edits reliably.

**Landings after Anita's answer**

1. Preserve available translations through `trainworld/pipeline/realauto.py:470–476,733–745` and `trainworld/pipeline/realnet.py:523–564,874–881`. Keep grouping, matching and line selection independent of language. Carry the winning source's names together.
2. Package sparse alternatives with the starting network through `trainworld/sim/src/bin/realsave.rs:624–625` and `trainworld/pipeline/realnet.py:1491–1532,1582–1585,1618–1630`. Use final station and line identities from the writer. Verify release conversion preserves them.
3. Pass the chosen language at `trainworld/app/src/ui/NewGame.tsx:132–133,199`. Resolve only on fresh import at `trainworld/app/src/workers/clockSaveOpen.ts:348–391,468–471`. Ordinary saves retain one name. Leave `trainworld/app/src/i18n/index.ts:29–43` and rename behavior alone.
4. Widen country tag retention in `noritetsu/extract.py:63–75` for the next source refresh. Existing country files cannot recover discarded languages. Check Chinese script variants explicitly.

**Rebuild scope**

* Landings 1 and 2 need fresh city extraction through save writing. They could ride with the 51 full builds if approved and ready. Landing 3 needs no data rebuild.
* `trainworld/notes/T-8193-plan.md:168–181` lists 51 full builds, 10 save steps and 13 unchanged. The latter 23 need fresh extraction too for full translation coverage. A save rewrite alone cannot restore lost names.
* `trainworld/notes/T-8193-landing2.md:6–15` and `trainworld/notes/T-8193-plan-check.md:53–61` confirm the joined naming distinction and rebuild order. Keep the seven separately sourced cities outside the automatic count.
* The wider country refresh requires another affected city build. I would keep the scheduled rebuild moving if approval or the naming work isn't ready.
* Read only. No files changed, benchmarks or game checks run.
