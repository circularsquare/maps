# T-8215 plan: all of Taiwan as one real-network start

**Call made mid-build, 12-29 18:03 (orchestrator, to t8215):** Your claim for 3 cores holds up every smaller one behind it. Please stop that waiting claim (only your own process) and claim again with 1 core (cores.py claim 1, or 2 with --min 1), running your builds one after the other. Time isn't short: Taiwan's build takes about two minutes on one core.

**Call made mid-build, 12-29 18:05 (orchestrator, to t8215):** You hold 3 cores since 18:12, and with them the world pool is full. As soon as the step running now ends, release them (cores.py release t8215) and claim 1; keep to 1 core from then on, builds one after the other. A short job of another builder waits for exactly that.

**Call made mid-build, 12-29 19:06 (orchestrator, answering t8215's question 1):** Agreed, keep the rule and add no trains for them. As far as I know Shengxing, Tai-an and Yutengping lie on the old Mountain Line, closed to regular trains since 1998, and Suantou is a sugar railway station: no regular service, which is what the rule should leave out. List the six in the note for landing C with that reason, and mark Zhongxing and Zhongyanghaozhi as not checked. Question: "T-8215 A matches every named row and serves all 241 eligible main-line register station ids. But the original tw2.py operator-name test still finds 6 of 246 names missing: Shengxing, Tai-an, Yutengping, Zhongxing, Suantouchezhan, Zhongyanghaozhi. None of those six OSM nodes occurs in any register line display. I recommend keeping the settled register rule and reporting this difference for C, rather than adding speculative services. Agree or investigate further?"

**Call made mid-build, 12-29 19:16 (orchestrator, to t8215):** Very good work. The review (artifacts/trainworld/review/t8215-T-8215-final-20261229191132499703-neon.md) has two findings; check each against the code first, then fix. (1) load_osm: only a country extract lets high_speed, long_distance and highspeed=yes through; night, tourism and preserved stay refused everywhere, a city extract keeps all of its old refusals. Tests for the refusals the review names. (2) local_hops: a mapped local with a stop the register doesn't know still serves the stretch between its known stops, so no made-up local repeats it; one test with such a stop. A stop skipped that way must not join two calls across a real gap: say how you guard that. Then build Taiwan again and compare with your last result (54 lines, 507 stations, every named row; name every difference), and Taipei, Osaka and Berlin byte for byte as before. One core, one build after the other. Report in at most 12 lines, uncommitted as before.

**Call made mid-build, 12-29 21:25 (orchestrator, to t8215b):** Review: trainworld/notes/T-8215-review-B.md in the main copy (Neon, FIX 2). The missing autosave was the probe (a test page never saves, and the first autosave isn't awaited), so nothing to mend there. 1. Sandbox, Taiwan picked, then Normal: the sheet shows no start city though the button says Taipei. Switching to Normal with a country picked picks its start city, so Find a city shows Taipei. 2. realName only for a row with a country, so the 42 cities keep their slot names in every language. Also take the reviewer's small note along: a start city button isn't lit while a country with that start is picked. Then typecheck, i18n if strings moved, the app tests near saveFile.ts, gates. The look is the look agent's.

**Call made mid-build, 12-30 01:09 (orchestrator, to t8215c):** Good report. Your verdict holds: not yet. You mend it yourself now, in this tree, pipeline only (no sim, no app). Rebase isn't yours. World data's calls, all settled:  0. pipeline/realauto.py is at its 2,000-line limit. First move what serves only country starts (refused_service, fast_patterns, country_rates, local_hops and their constants, whatever hangs together) into a new pipeline/realcountry.py, nothing else changed. Taiwan's save must stay the same to the byte after this step; say so before you go on.  1. Straight shortcuts over mountains (route_hops, realcorridors.py): a hop refused as "detour" becomes a straight line, which is always worse than the mapped railway. Rule: when the route gives no shape for the hop and the stops are main railway, a mapped path longer than ROUTE_SLACK is taken if it is the line's own railway and there is no shorter one; a far looser limit stays against nonsense (choose it from the numbers). Count with the 42 shipped cities' last inputs (scratch/t8248b/out, t8193/out; read only) how many hops the rule would change, and list them: those cities aren't rebuilt now, but nothing should come out worse there. If the count shows it does harm in cities, limit it to country starts and say so.  2. Stops out of order: a route whose own track or shape is known is ordered along it (T-8194 has code for this, see why it passes over these). A relation without a shape, like 406 ending at Fenglin after Luye, is ordered along the register line it runs on if all its stops lie on one; else that pattern is left out when others serve all its stations. The three reversals in the log must be gone.  3. Rates. (a) country_rates works in whole trains: it turns each level's rate into the number of trains fleet would run, takes the nearest whole number, at least one at the high level, zero allowed in the evening and at night, and writes the rate that gives exactly that. So no rare pattern gets a night train of its own. Read service.rs fleet for the arithmetic; if the save can't hold zero trains at a level, stop and say so, that is then a sim question for the orchestrators. (b) High speed together about 5 an hour high, 3 evening, 0 night, shared out by the patterns' own counts. (c) Settings per register line in the country entry of realauto.json, high/evening/night: Hsinchu - Keelung 2.4/1.1/0.5; South-link 0.25/0/0 (whole trains: one that runs); Taitung 0.5/0.25/0; Pingtung 1/0.5/0; Pingxi and Jiji as their timetables; the other seven from their timetables, as you did for these: count locals and rapid locals together, since our lines stand for both. One table in the note: line, timetable a day, game a day after rounding. Within a third is good enough.  4. Names, in pipeline/real_names.json under "tw" (zh-TW), for the twelve register locals: 成追線, 北迴線, 屏東線, 沙崙線, 深澳線, 南迴線, 臺中線, 臺東線, 海岸線, 縱貫線（北段）, 縱貫線（南段）, 宜蘭線. And the three "Nei Wan Liu Jia Xian" services in English: "Neiwan and Liujia Line" with their own ends. Check that key() finds them with the save's spelling.  5. Then the whole judging again, shorter: build; 0 reversals, 0 straight hops over 3 km on main railway (list any left); no place over 90% (fewer trains means fuller ones: if a line passes 90%, tell me the line, don't add trains back); names; one game run: opens, alerts at opening and at the end, riders of the three systems, four pictures: the three former shortcuts and the whole island. The city check: Taipei, Osaka and Berlin line lists the same to the byte as before your change (or only hops that rule 1 mends).  Tests for the new rules beside the existing ones, one each. Gates and Ruff. Notes: rewrite your landing C section so it says what is true now. Report as before, 30 lines, verdict first. A question to me beats a guess: my inbox works. Cores: 1, the computer is full.

**Call made mid-build, 12-30 01:19 (orchestrator, to t8215c):** One more case for your rule 1, from T-8073's new cities: long straight pieces in the save although both the route's shape and the rail graph have the bends. Jakarta A Batu Ceper - Bandara Soekarno 2 (4.82 km, 743 m off) and CB Taman Mini - Cawang (3.48 km), Hamburg A3 Henstedt-Ulzburg - Alveslohe (4.36 km, 284 m off), Sydney BMT Lithgow - Rydal (11.47 km, 4 km off). Inputs and saves: artifacts/trainworld/scratch/t8073b/out (read only). See whether route_hops refuses them too (detour, off its shape, no route) or whether the bends get lost later, in realsave. If your rule mends them, count them in; if the cause is in realsave or the sim, only name the place and the reason in the report, don't build it.

**Call made mid-build, 12-30 01:22 (orchestrator, answering t8215c's question 1):** Agreed. The 2.5x limit covers Jakarta A and Sydney BMT, and put the same limit in geom's shape test so a mapped shape isn't thrown away first: one constant for both, if the 42 cities' count shows no harm. Jakarta CB and Hamburg A3: diagnose only, name the step and the line where the bends go and the smallest mend, as a task proposal in the report; build nothing for them here. If it turns out to be a mend of a few lines in a function you change anyway, you may include it, with its test. Taiwan comes first. Question: "Jakarta A and Sydney BMT lose their shapes under the 2x + 1 km test in geom, then route_hops refuses their mapped 2.28x and 2.20x paths. The wider 2.5x limit fits both. Jakarta CB and Hamburg A3 have bent graph routes and bent corridor pieces, but the straight spans are already in the pipeline model before realsave. I recommend diagnosing those two in detail and leaving that independent change to a separate task unless it affects Taiwan. Agree or include that fix here?"

**Call made mid-build, 12-30 01:27 (orchestrator, answering t8215c's question 2):** Agree on all three. Keep the one-train minimum and list those lines as outliers with their departures against the real ones. 406 stays out only if every one of its stations really keeps a train; say so in the report. And yes: a straight hop is a fault only where mapped track bends away from it (use rule 1's measure), so real straight high speed track is listed apart and is fine. Question: "First geometry run, 53 running lines, 0 reversals. Shapeless 406 dropped under rule 2 because all calls have other service. One high train for 14 hours on very short branches implies at least 54 departures on Shen-ao vs 8 real, 67 on Chengzhui vs 14. Recommend keep the one-train minimum and report these unavoidable outliers. Also I am checking straight station-to-station hops over 3 km and separately listing long straight portions within shaped hops, including real straight high speed track. Agree?"

**Call made mid-build, 12-30 01:49 (orchestrator, answering t8215c's question 3):** No, neither peak holds it: full trains on two lines on some days are what a player may see and fix. But high speed fell from 104k to 77k riders a day and is only just inside the limit, so find out why before you finish: fewer trains, a lost stop or transfer, slower running after the new shapes, or riders gone to ordinary trains? Give trains a day each way against the real ones, run time Taipei - Zuoying against the real 94-120 minutes, and ordinary rail and metro riders before and after. If it is something our build does wrong, mend it; if it is only the game's demand, say so and it ships. Don't add trains to raise the number. Question: "All 53 lines run, 0 alerts on both paused reads and busiest place 76.83%. Two trains exceed 90% on some day views by fullestPct, South-link 110% and 402 99%. No trains added back. I would ship with those two noted as rider pressure since places pass and average THSR riders 76652 vs 224849 are within threefold. Should either passenger peak hold shipping?"

**Call made mid-build, 12-30 01:59 (orchestrator, to t8215c):** Your brief for this round: artifacts/trainworld/scratch/orchestrator/t8215c-round3.md (read it first). Taiwan ships after it.

**Settled after the check (world data, 12-29; T-8215-check.md). Where the text below differs, this holds.**
- **A: id and frame stay apart.** `auto_city` and `cmd_net` use `tw` for every file they write (`tw_real.json`, `osm_tw.json`) and for the boundary, and `tai` only for the map frame. A test shows that building `tw` writes no `tai` file.
- **A before B, one after the other**: both change `write_app_list`. A writes the new rows `{id, start, country?}` only once B can read them, so B owns the change of shape and A leaves `realNetworks.json` as it is.
- **A:** the new test in `test_realcorridors.py` cites `docs/architecture.md` "Real networks".
- **B:** a new Taiwan game's slot is "Taiwan sandbox", not "Taipei sandbox" (`newGameName` gets the name the button shows). The "Find a city" box doesn't fill with "Taipei" when Taiwan is picked. `checks/t3225-real-load.mjs` reads the new rows. Done command: `npm run check --prefix trainworld/app`.
- **C:** the load check is `node trainworld/checks/t3225-real-load.mjs <url> tw`.
- T-3836 comes in between: `ship` writes a names file for `tw` too, from Taiwan's country file. C checks that it does.


One more entry in the list of real networks, built by today's steps in one go. Its entry names a country instead of a zone; that alone switches on high speed trains, long-distance trains and made-up locals. No zone picking, no cut, no save format change, no sim change. Tokyo and the other city starts stay as they are.

**Tried 12-29** in `artifacts/trainworld/scratch/t8215/plan/` (`proto.py`, `part2.py`, `part3.py`), on today's code plus T-8256's `realsave`, without T-8257 and T-8248: 54 lines, all running, 507 stations in 10 of the 12 zones, save 94 KB. 69 s for net, geom and corridors, 24 s for `realsave`, on one core. The trial ran Hsinchu - Keelung at 1 an hour, not the 5 and 4 below.

## Rules
A player's sentence: **Every rail line in Taiwan with passenger trains is there, with a local train on all of it.** Exceptions: tourist railways (Alishan, Zhushan), as in every start.

1. **Area.** A country entry covers every registry zone of that country. The map frame is its `start` zone's (Taipei).
2. **What gets in.** For a country entry `cut` skips three filters: `high_speed` and `long_distance` service, high-speed track, and stops over 15 km apart. `night`, `tourism` and preserved track stay out. City entries keep all of today's filters.
3. **Made-up locals.** Source: noritetsu's register lines (`dist/data/<cc>/lines.json`: `service` false, `src` not `osm`), left out where over half the track is high-speed or tourist track in OSM.
   - A route is a **local on a register line** when it calls at 80% or more of that line's stations between its first and last call there (stops matched to the nearest station of the same mode within 500 m). It then serves that whole stretch, also for other register lines with the same stations.
   - 80%, not all: asking for every station doubled mapped lines elsewhere (Hong Kong's trams, Istanbul's Marmaray). In Taiwan both give the same 12 lines; the nearest train under the line calls at 67% (Taroko 402).
   - An express passing through serves nothing.
   - Each unbroken run of unserved hops becomes one all-stops line. It starts and ends where the register line ends or a local takes over, and shares that station. So it never repeats a hop a local has.
   - This differs from `realtracks` today, where any route running over the track covers it. Osaka and Nagoya keep that rule.
4. **How often, main line or metro.** From the stored `kind` of the register line: `subway`, `light_rail`, `monorail`, `tram` get 2 trains an hour; `rail`, `narrow_gauge` get 1. Never from length, size or noritetsu's `types.json`, which is worked out from length.
5. **How often, mapped trains in a country entry.** First that applies:
   1. OSM's `interval`, or a rate stated in `realauto.json` `tph`.
   2. High speed: one line per stopping pattern, either direction. Trains an hour each way = numbered trains mapped / 2 / 17 hours. No numbers: 0.5.
   3. A train that is a local on no register line (Tze-Chiang, Taroko, Puyuma): 0.5, one every two hours.
   4. Any other train on `rail`: rule 4's floor, 1. Metro, light rail and tram keep today's defaults.

   The same rate at high and medium demand, a twelfth of it at low. T-8248 gives every line at least 1 train. Patterns of one route share its rate.
6. **High speed is a class of its own** in the corridor step, so it never shares track with the main line where they run side by side (Nangang - Banqiao). `realsave` already gives such lines high-speed track and trains when `hsr` is set: 9 of 9 in the trial.
7. **Names.** A high speed pattern takes its lowest train number ("603", "802"), as intercity trains here already do. End stations can't tell them apart: six run Nangang - Zuoying. Made-up locals take the register line's name.

## The present cities
The new rules hang on `country`, so none of the present entries change. If they were general:
- 32 of the 35 automatic cities would gain **322 made-up locals**: Berlin 101, Melbourne 58, Osaka 20, Nagoya 17, Delhi 16. Osaka and Nagoya were counted without the track lines they already have, so theirs are too high. The 7 hand-made starts don't use this step.
- 15 would gain **40 high speed patterns**, cut off at the zone's edge. Taipei: 4 patterns and one local (Shen'ao).
- Many of the 322 are pieces of 2 or 3 stations, and some follow freight links (Moscow's sorting yards). So the register doesn't prove passenger trains in every country. Before a second country gets an entry, check that its register does. Counts: `cities2.txt` in the scratch folder.

## Landing A: the build (world data, about 85 minutes)
After T-8256, T-8257 and T-8248 have landed (same files).
- `pipeline/realauto.json`: `{"id": "tw", "name": "Taiwan", "country": "TW", "start": "tai", "left": true}`, `ship` added in landing C. `left`: `runningSide.ts` has Taiwan's railways on the left; the metro alone would measure right. No zone id has two letters, so ids can't clash.
- `pipeline/realauto.py`: new `entry(id)`; `region_of` reads its country; `cut` (rules 2, 5, 7); `cmd_extract` and `cmd_tracklines` go through `region_of`; `stated` also matches a route with no ref by name. `cut` writes `rates`: route key -> trains an hour, `hsr`, cars (12 for high speed).
- `pipeline/realtracks.py`: new `register_locals(cc, routes, nodes)` beside `infra_candidates`, returning what `elements` takes. Correct the docstring: it says coverage goes by stops, the code goes by track.
- `pipeline/realnet.py`: `boundary(id)` gives the union for a country entry; `auto_city` takes frame `pack` = `start`; `_register_auto` uses `region_of`; `load_osm` passes `rates` on and `cmd_net` applies them after `build_lines`, where `plan` is applied now. The rates can't go through the `interval` tag: at high demand it keeps the kind's default ratio.
- `pipeline/realcorridors.py`: `line_class` and `line_key` return `"hsr"` when `l["hsr"]`. No shipped city sets it.
- `tools/release/riders_check.py`: `before[z]` fails with a KeyError on a start that is no zone. Take those from the entry's country and name.
- Tests, all under `docs/architecture.md` "Real networks". `test_realauto_places.py`: an express over a register line leaves its hops unserved, a local missing one station in ten serves them all, a partly served line gives one run with shared ends, a tourist line gives none, a city entry gives none. `test_realauto_rates.py`: 4 numbered trains of one pattern make one line at 4/2/17; `subway` 2 and `rail` 1; an intercity train 0.5; a city entry's rates are unchanged. `test_realcorridors.py`: a high speed line and a main line side by side get separate corridors.
- Done command: `venv/Scripts/python.exe -m unittest trainworld/pipeline/test_realauto_places.py trainworld/pipeline/test_realauto_rates.py trainworld/pipeline/test_realcorridors.py` (allowed for both kinds of worker). `realauto.py build` is refused to workers, so the build is landing C.
- Budget row: Trip figures, sim, but no Rust changes, so the Python tests only. No game run.
- Docs: `docs/architecture.md` "Real networks", `docs/code-map.md`.

## Landing B: the game (trainworld's orchestrator, about 45 minutes, any time before C)
- `app/src/game/realNetworks.json` and `realauto.write_app_list`: rows `{id, start, country?}` in place of bare ids. For a city, `start` is its id. Readers: `NewGame.tsx`, `checks/t3225-real-load.mjs`; no others.
- `app/src/ui/NewGame.tsx`: the choice in the Real world network list is kept as the row's id. For a country row the zone picked is `start`, the name shown is `tCountry(country)`, the file `real/<id>.save`. Picking another place clears it, as today.
- `app/src/workers/saveFile.ts` `NewGameSpec`: `realId`. `clockSaveOpen.ts` `putLineage`: `real: fresh.realId ?? fresh.start`.
- Needs no change: **zones** (stations and built track open theirs, 10 of 12 here), **camera** (opens on Taipei, the start zone with the most stations), **money** (a new sandbox game sets its own cash, not the file's), **difficulty** (only search results show it).
- Magong and Jincheng (islands, no rail) stay closed dots until the player builds there.
- Strings: none new. Reused with "Taiwan" for {city}: "Start in {city}", "Start with {city}'s real rail lines already built.", "{city}'s real network could not be downloaded."
- Done command: `npx --prefix trainworld/app tsc --noEmit` (allowed for a Claude worker, refused for a Gemini one). Budget row: UI, 1 screenshot of the sheet with Taiwan picked.

## Landing C: build, judge, ship (world data's orchestrator, about 40 minutes)
Add `ship`, run `realauto.py extract tw`, `build tw`, judge by the table, `ship tw`. Then one load with `t3225-real-load.mjs tw`. Changelog, area `other`: "All of Taiwan is a real world network to start from, high speed trains included."

## Size and time
- Build about 2 minutes with the later steps. Save 94 KB.
- Loading to final trip figures, last sweep (November): Taipei 253 stations 31 s, Nagoya 747 in 37 s, Osaka 1,567 in 142 s. Taiwan has 507 but 10 zones to open, so I expect 40-90 s. Not measured; landing C measures it.
- Edit time: nothing here runs in the game.

## Judging: Taiwan's lines by name
Trains an hour each way, at high and medium demand. Metro and light rail as today (Taipei, Taoyuan, New Taipei, Taichung, Kaohsiung: all mapped, no made-up line).

| Line | Stops | An hour | From |
|---|---|---|---|
| High speed, 9 patterns, together | 12 stations | 5.1 | train numbers |
| - 603: Hsinchu, Taichung, Chiayi, Tainan | 9 | 1.8 | 62 trains |
| - 108: Banqiao, Taichung, Zuoying | 5 | 1.3 | 43 |
| - 802: all stops | 12 | 0.9 | 32 |
| - six more, 1 to 11 trains each | 6-9 | 0.03-0.3 | 36 |
| Western Trunk, Changhua - Kaohsiung | 46 | 1 | made up |
| Taitung Line, Hualien - Taitung | 27 | 1 | made up |
| Taichung Line, Zhunan - Changhua | 23 | 1 | made up |
| Yilan Line, Sandiaoling - Su'ao | 22 | 1 | made up |
| Pingtung Line, Kaohsiung - Fangliao | 21 | 1 | made up |
| West Coast Line, Zhunan - Changhua | 18 | 1 | made up |
| North-link Line, Su'aoxin - Hualien | 13 | 1 | made up |
| South-link Line, Fangliao - Taitung | 12 | 1 | made up |
| Western Trunk, Zhunan - Hsinchu | 5 | 1 | made up |
| Shalun, Shen'ao, Chengzhui branches | 3, 3, 2 | 1 | made up |
| Hsinchu - Keelung local | 32 | 5 / 4 | `tph`, see below |
| Pingxi (Badu - Jingtong), Jiji (Changhua - Checheng) | 12, 10 | 1 | floor |
| Neiwan Line's three patterns from Hsinchu; a second Hsinchu - Liujia train | 13, 8, 6; 6 | 1 together; 1 | floor |
| Tze-Chiang 103, 108, 139; Taroko 402; Puyuma 406; local express Hsinchu - Changhua | 10-27 | 0.5 each | rule 5.3 |

Pass: every row there with these ends; no main-line station without a line (157 of 246 today); Yilan, Luodong, Hualien, Taitung and Yongkang have trains; no line stopped. Nangang - Zuoying, all stops, took 142 minutes in the trial.

## Still needs a run (landing C)
- The build with T-8248 and T-8257 in, and with Hsinchu - Keelung at 5 an hour: do all 54 lines still run, and does the capacity list stay empty?
- Seconds to the first and final trip figures, and riders on the made-up locals.

## Not settled
- **Hsinchu - Keelung** is the busiest local. The floor would give it 1. The row keeps today's default (5, 4, 0.5 at low) and has no source yet. Check it against the railway's timetable in landing C.
- The high speed counts include trains numbered 1000 and up, which look like extra trains on busy days, so they may be a little high.
- The two rarest high speed patterns (1 and 2 trains) still get one train each, so they run more often than in reality.
- Expresses wait behind locals: up to 20 minutes over the whole trip for train 108 in the trial.
- Japan later: private suburban railways are `rail` too and would get 1 an hour. They need a second stored fact, such as the operator class in the national register. Shinkansen services aren't numbered one by one, so they need stated rates.

VERDICT: simplest

## Production files

Landing B:
- `trainworld/app/src/game/realNetworks.json`
- `trainworld/app/src/ui/NewGame.tsx`
- `trainworld/app/src/workers/saveFile.ts`
- `trainworld/app/src/workers/clockSaveOpen.ts`
- `trainworld/pipeline/realauto.py`
- `trainworld/checks/t3225-real-load.mjs`
