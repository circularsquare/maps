# Plan: 0.5.2.1, a small update before 0.6 (T-7946)

Brought up to date 12-27 14:45, by reading and dry runs; nothing was built, typechecked or run. Anita, 12-26: "we might wanna do anothe rlittle hotfix before 06. for
stuff like this "minus" thing, and some other minor things we've worked on since 0.5.2". 12-27 14:25: "might be good to try to get the hotfix out today so we stop having
to juggle versions." Publishing needs her own yes. Live: 0.5.2, ef1135a2e, freeze 20261225-120044 (kept).

**Is today realistic?** Yes for this evening, if the cut starts by about 15:15: about 2 h 30 to 3 h from the cut to a build ready to publish, then about 25 min from her yes to live.
What would stop it is at the end of "Checks".

## The way

A release branch from master's ae2a843f6 (T-7750, the last app or sim commit before 0.6's first), on 0.5.2's freeze 20261225-120044, plus the ten picks below. 0.6 landings go on meanwhile.

- **Everything between ef1135a2e and ae2a843f6 ships** (13 commits; table "Already in the base"). No new mode is open to players there; track prices, speeds and curves are 0.5.2's.
- **Old freeze, not 20261226-170549 or later.** Its rows give players the same figures as the base's; zones picture, moved.md and riders_check stay as told for 0.5.2. The base commit's rows
  (5f26574df) go back to the old freeze's.
- **Not in it**: the trips switch, the rules switch (T-7694), new train numbers, new packs.

## The pick list, in order, onto ae2a843f6

Dry-run three-way merges, file by file, on copies in `artifacts/trainworld/scratch/hotfix-plan/` (git here is 2.29, without `merge-tree --write-tree`; `pick.py` does the same job with
`git merge-file`). Result in `final.txt`. After all ten, every named import between the app's files resolves and every literal text key exists in English (`imports.py`, 808 files). That is no typecheck.

| # | Task, commit | What the player sees | Applies |
|---|---|---|---|
| 1 | T-7948 fa038af62 | On a touch screen the small - and + are easy to hit (needed: T-7943 in the base makes them 14 px) | clean |
| 2 | T-7953 144d606ed | A double click on track selects past crossovers | clean |
| 3 | T-7945 791076ac2 | A terrain error, city bars and edits' progress show while a save loads | clean; T-7937 needs it |
| 4 | T-7971 adb5951cf | Picking one arrow highlights only that track (her ask) | clean |
| 5 | T-7972 0e4cb709a | Track panel: "Double train track", "Curve speed limit" or "Ramp speed limit", shorter upkeep hover (her ask) | clean |
| 6 | T-7989 d085d7c53 | Very big saves: no refused downloads as they open | 2 places by hand |
| 7 | T-8009 7d6d54893 | Target max speed takes any number | 1 place by hand |
| 8 | T-8018 b4e78e6e2 | Narrower track bar boxes, "Flyover speed", no "31 disabled", purple Bus and teal Ferry icons, brighter mode icons in dark mode (her asks) | 4 places by hand, 1 file left out |
| 9 | T-8048, tree t8048, not landed | + and - go on past 320 (400, 500, 600...) | import line by hand |
| 10 | T-7937, tree t7937, not landed | The game starts on a slow or broken connection | clean after 3 |

9 and 10 were tried from their trees as they stood at 14:35 (t8048 still being written). Pick their landed commits, and look at the diff again if they changed.

**The hand merges.** Resolved whole files are in `artifacts/trainworld/scratch/hotfix-plan/fix/<commit>/`; they fit this exact order only.
- T-7989, `workers/demandClientPacks.ts`: keep the two rank constants and `spread`, leave out T-7918's `AuxPack` type; `postMarkets` keeps the base's first line with `.length` made `.size`
  (`if (this.marketsDownloading.size || !this.marketsHeld.size) return;`), without `resumeCopies`. `game/cityBubbles.test.ts`: keep the base's (the rest tests T-7918).
- T-8009 and T-8048, `ui/ToolBar.tsx`: the import line only; keep `buildPlatform` and `buildTramPlatform`.
- T-8018: `ui/ToolBar.tsx` keeps the base's tram and train platform step and gains `sizes`; `ui/BuildTab.tsx` and `ui/widgets.tsx` import lines; `ui/style-main.css` keeps the `.modes-gear` rules and
  gains `.tool-modes > .btn svg { color: var(--icon); }`; `ui/ModesSheet.tsx` doesn't exist there, so leave it out.
- Not code: `docs/ui-building.md` (8), `changelog/next.json`, `docs/architecture.md` and `docs/code-map.md` (10) conflict too. Keep the branch's side; master has the right ones. T-8048's docs weren't tried.

## Already in the base

| Task | What the player sees |
|---|---|
| T-7906 | Making one track of a two-track station one way no longer breaks its lines (worked in 0.5.1.1, broken in 0.5.2): the main reason to publish |
| T-7943 | The - and + for tracks are small, touching and centered (her ask) |
| T-7922 | The station tool always says how many trips are near, also at a city border |
| T-7921 | A new line no longer says it has no route before its trains are worked out |
| T-7919 step 1 | Bubbles get estimated colors sooner while a save opens |
| T-7750 | Track set to both ways stays so when an automatic crossover beside it goes |
| T-7777 L2 | Pointing at a stop trains can't reach is quick on very long lines |
| T-7924, T-7941 | A busway being drawn has one dashed middle; its dashes stay put when zooming |
| T-7757, T-7692, T-7813, T-7903 | Nothing |

## Out

| Task | Why |
|---|---|
| T-7266 trains queueing after a neighbor line goes | applies cleanly, but moves timetables, and its plan says no player reported it |
| T-7987 stops no train can reach | 8 conflicts in 3 sim files; built on T-7973 and T-7977 |
| T-7827 Y station preview | 4 conflicts, 25 files, station placing; not landed |
| T-7653 waits at a line's end | raises the save level (0.5.2 couldn't open new saves) and moves timetables |
| T-7778 clicking a platform trains can't reach, up to a minute on huge saves | applies cleanly; first to add if there is a second small update, but it changes the stop search |
| T-7950 crossover beside a ramp on a curve | applies cleanly; changes how track is cut, and T-7959 (save level) finishes it |
| T-7934 busway's darker patches | applies cleanly; adds a drawing pass for all phones, for looks only |
| T-7839, T-7869, T-7956, T-7885, T-7242, T-7900, T-7960, T-7935, T-7969 | apply cleanly alone; small or rare, or change routes or station placing; not needed |
| T-7944, T-7918 | change when trips are calculated during a load, and memory |
| T-7727 L2, T-7782, T-7993, T-7760, T-7973, T-7977, T-7970, T-7819, T-7964, T-8013 | the stop, waypoint, crossover and bridge rework: conflicts or new behavior |
| T-7866 | moves riders and money on bus lines |
| T-6212 | conflicts in the drawing code; new look |
| T-8027 place names, T-7840, T-7790, T-7990, T-8035 | new long trips or a newer freeze |
| T-7694, T-7979 to T-7984, T-7991, T-7996, T-8001, T-8014, T-7927 to T-7930, T-7595 | new modes, new train numbers and their groundwork; two raise the save level |
| T-7732 "sign in" wording | changes the privacy page's text, so its date too |
| T-7903 L3, T-8007, T-7674, T-8031 | players see nothing |

## Changelog, for Anita's OK

None of these has her edit yet, so all wait for her OK. "New" were not in the plan of 12-26. The branch gets its own list on the board, as 0.5.1.1 had.

- fixed lines breaking when one track of a two-track station was made one way
- fixed the game sometimes never loading on slow or unstable connections (**new**, replaces the tree's t7937-1)
- fixed some cities on very big saves loading late or showing "could not load" when the save opens (**new**, c024)
- target max speed has no upper limit now, for wider curves (**new**, c038; hide T-8048's own item, it says the same)
- the buttons for adding and removing a track are smaller and centered (**new**, T-7943 had no line)
- double click on track selects past crossovers (**new**, c006)
- selecting one track of a double highlights only that track on the map (**new**, c015)
- the track panel says whether a curve or a ramp limits the speed (**new**, first half of c016; the hover needs no line)
- a track you set to both ways stays that way when an automatic crossover beside it goes
- fixed missing trip counts when placing stations, including near city borders
- bubble colors show up sooner while a save loads
- a new line no longer flashes "No route between these stops" before its trains are worked out
- mode icons are brighter in dark mode (**new**, T-8018 had no line)

Her start-menu line is hers, on the board.

## Strings

- **Translated in all 15 languages already**: "Flyover target max speed" -> "Flyover speed", "flyover target max speed" -> "flyover speed".
- **From T-7972, not translated in any language, on master neither** (12 new, 2 changed). She said "yes extra words good" on 12-26 to the extra words; whether she saw every line of the hover isn't recorded, so show them again:
  - Panel title: "Double track" -> "Double train track", "Single track" -> "Single train track", the same in lowercase in the subtitle; "train track"; "Part of double train track"; "Part of a bundle of 4 train tracks"
  - "Curve speed limit", "Ramp speed limit" (was "Slowest limit")
  - Upkeep hover: "Once constructed"; "Viaduct: $35k per km per day" (also Ground, Cut and cover, Bored tunnel); "High-speed track: 1.5x"; "Single track: 0.6x", "4 tracks: ..."; "Station: $50k per day";
    "Underground station: $200k per day"; "The lines here share it by their trains per day." (or "buses")
- T-7937 adds no string; it reuses "No progress for {n} s" and "There's a new version of the game."
- The changelog lines need all 15 languages after her OK.

## Saves

No save level is added: the same 60 files as 0.5.2, saveFile.ts unchanged, no pick touches how saves are written. By reading: 0.5.2 opens a save made in 0.5.2.1, and 0.5.2.1 opens every 0.5.2 save.
A curve drawn for 1,000 km/h is a wide radius in the same field, so it opens in 0.5.2 too. The target speed itself is a browser setting; 0.5.2 would read 1,000 as 320.

## The world data must be 0.5.2's (Anita, 12-27: "make sure we dont send out 0.5.2.1 with the wrong world data")

- Checked 12-27 16:20: all nine game json files on the branch equal freeze 20261225-120044's, and no game json differs from the live commit ef1135a2e.
- Every file under packs/ is compared with 0.5.2's own build (`artifacts/trainworld/publish/20261225-120044-r2`): `scratch/r0521/packs_same.py <0.5.2 dist> <new dist>`. Run it again on the final build.
- If all are the same: publish with `--data-prefix v0.5.2 --skip-data`, as 0.5.0.3 did (release-timings.md): the page reads the files players use now, and nothing is uploaded. If only packs/real differs (the start networks, saved again by each build), weigh it: the live copies must open in the new build as fast as before, else a full upload.
- After the publish: the live page's `tw-data` address and one city's figures against 0.5.2's.

## Checks and who does them

Minutes come from notes/release-timings.md, publish.md and past checks; those marked * are guesses.

| When | What | Who | Minutes |
|---|---|---|---|
| now | Land T-8048 and T-7937 (its three load checks; loadfail.mjs needs T-8047's fix, or the corrected copy) | landing agent | 20-40*, beside the next row |
| 1 | Cut the tree at ae2a843f6; picks 1 to 8, then 9 and 10; `run_commit.py sync ... --root <tree>/trainworld --freeze 20261225-120044 --force` and the checkout in publish.md (Release prep, 3); the tree's WASM; typecheck; the Node tests of the picks (fetchLine, wholeFiles, speedStep, blueprintPick, cityBubbles) | one builder in the release tree | 30* |
| 2, all at once | Full Rust run in the tree (8); held saves with `--new <the tree's track WASM>` (10; expect only Polska line 24); release review ef1135a2e..branch, one pass, with release-findings.md (about 35 with the changelog review last time); the changelog and strings to Anita | orchestrator starts them; Gemini reviews | 40 |
| 3 | One fix round; translate 14 strings and the lines in 15 languages (15); `i18n.mjs --stale`, typecheck, gates; `changelog.py publish --version v0.5.2.1` on the branch | the builder, a translator | 30 |
| 4 | Final build on 20261225-120044 (expect 41 starts, 1,832 of 1,838 lines) | orchestrator | 5 |
| 5, at once | Smoke from the release tree (6-11); the short agent try below (20*) | orchestrator, one agent | 20 |
| 6, one at a time | `perf_bench run <dist> --leaks` (1); `perf_bench run` on both judging saves, for bytes and memory (15-20*: the big one takes about 8 to load); `compare v0.5.2 <dist>` on the typical save, alone (10*) | orchestrator | 30 |
| 7 | `deploy.py --dry-run --version v0.5.2.1` | orchestrator | 5 |

Total from the cut: about 2 h 40 if nothing is found. 0.5.0.5 took about 1 h 30 from cut to live, and 0.5.2 about 1 h from cut to its first final build. A second fix round adds about 40 min.

**The agent try**, on the release build with `?published=1`: one track of a two-track station made one way, and a save 0.5.2 broke this way (T-7906 mends it on load, by reading only); + past 320 and a wide
curve; the flyover box stops at 320; tram and train platform lengths step as before (hand-merged); one track of a double selected; the Build tab with something disabled, light and dark, desktop and phone; a busway at three zooms;
the trip count at a city border; the North America day 875 save opened with 0 refused requests (`scratch/t7989/opens.mjs`), since T-7989 ships here without T-7918, a mix nobody has run.

**What would stop it today**: a finding in the review of T-7989 or T-7937 (both change how the game loads; drop the one at fault, not the update: T-7937 can go alone, T-7989 too); a lost line in held saves; T-7937 or T-8048
not landed by about 16:00; her OK on the text coming after step 3. Pick T-7989 is the first to drop if time runs short.

Not needed: riders_check, moved.md, a new zones picture (same freeze), a server deploy.

## For Anita

- **OK on text**: the 13 lines, the track panel strings, her start-menu line.
- **Try**, on the release build served from 8800 under its own name with `?published=1`: - and + on her phone too, a one-way track at a two-track station, the target speed past 320, opening a big save.
- **One look on a phone at a map with track**: T-7924, T-7941 and T-7971 change the drawing code all track goes through, and some phones have been picky there (T-7670).
- Then her yes: upload, website push, `--verify --page`, open-source copy.

## Merging back

Right after `--verify`, in a tree, as 0.5.2 was (250fc89a4). **Take master's side for every game json file** (the branch put the old rows back) and for every picked commit's files. Check with
`git diff master -- trainworld/app/src/game/market-rows.json`: empty. Keep the branch's new translations of T-7972's strings: master lacks them. Then hide the shipped lines in master's next.json, take the branch's list off the board,
clear release-findings.md, add a row to release-timings.md, and move the "kept" mark only once 0.6's freeze is chosen.
