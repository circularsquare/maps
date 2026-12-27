# T-7559 first step plan: Europe's open borders at 0.10, and worker counts on five borders

Written 12-27 against master b4e78e6e2 for the first step only. Plan check: notes/T-7559-check.md, pass with fixes, all four in. The task stays open afterwards (goal Demand 6).
No solve was run. Checked by a scratch copy of the placing step on the live packs: `artifacts/trainworld/scratch/t7559-plan/final.py`.

## Where this differs from what Anita was told
**Told 12-27, with these figures and the quiet directions below; she chose this plan** ("uh, lets just use aA i think") over keeping 0.07 and placing counts on nine borders.

- **Poland to Germany: about 19,000, not a bit under 98,000.** The 98,000 is every resident of Poland registered in a German job.
  In June 2019, the last year found with places, 46% worked in western Germany, and only about 21% in the districts by the border
  (the ones the game's reach can fill). BBSR says itself that the count doesn't record how often people travel.
  Placing 98,000 would put them all in Goerlitz and Frankfurt (Oder), because a Polish worker's 10 km reach leaves nothing for Hamburg.
- **Czechia to Germany: about 25,000, not a bit under 40,000**, and **Hungary to Austria: about 30,000, not a bit under 60,000.** Same reason, less extreme.
- **Slovakia to Austria: about 8,500, not a bit under 19,000.** A 2013 border survey counted 6,700 work trips a workday.
- **Only the busy direction gets a count.** A count can add workers, never take them away, so the quiet directions rise with 0.10
  (Germany to Poland 12,200 to about 17,400). All four borders that 0.07 was fitted on are already too high in their quiet direction.
- Everything else is as asked.

## Simplest model and invariant
- **One number per border, plus one published count per receiving zone where the number can't reach it.** Game total = placed workers + what the border number gives by itself.
  So each row's `workers` = target minus the border number's share at 0.10.
- Nothing simpler works: a border number is the same both ways, and these five are lopsided. One row per country pair fails too: with a 10 km
  reach it fills the towns at the line first (one 40,000 row for Poland put 10,000 into Goerlitz's square of 20,600 jobs).
- No code changes: settings, tests, docs. Track rule rows added 0, removed 0. Goal Demand 6 comes closer in the busy directions and moves
  a little away in the quiet ones (listed under "What the player will see"); Anita chose 0.10 knowing trips rise about 40%.

## 1. The 0.10 list
The 43 European pairs at 0.07 in `borders.json` today, all to 0.10:
AT-CH AT-CZ AT-DE AT-HU AT-IT AT-LI AT-SI AT-SK BE-DE BE-FR BE-LU BE-NL BG-GR BG-RO CH-DE CH-FR CH-IT CH-LI CZ-DE CZ-PL CZ-SK DE-DK DE-FR
DE-LU DE-NL DE-PL EE-LV ES-FR ES-PT FI-NO FI-SE FR-IT FR-LU GB-IE HR-HU HR-SI HU-RO HU-SI HU-SK LT-LV LT-PL NO-SE PL-SK.
- **Stay 0.05:** IT-SI (her word). DK-SE (Oresund bridge) and FR-GB (tunnel) were never at 0.07, so they aren't "0.07 to 0.10"; Denmark to Sweden is
  already over its count (2,067 against 910). **Stays 0.07:** IN-NP, the only 0.07 pair outside Europe.

## 2. Counts and targets
Workers one way. "Alone" is today's figure x 0.10/0.07 (an upper guess, DK-SE unchanged). Rows are what goes in `net_commuting.json`.

| Direction | Published | Now | Alone at 0.10 | Rows | Game total |
|---|---|---|---|---|---|
| HU to AT | 60,000 (2024, EU Labour Force Survey) | 4,389 | 6,270 | 23,600 | **29,900** |
| SK to AT | 19,000 (2024, same survey) | 1,196 | 1,710 | 6,850 | **8,600** |
| SE to DK | 20,998 (2024, Region Skane) | 1,964 | 1,964 | 16,000 | **18,000** |
| CZ to DE | about 40,000 (2024, BBSR) | 4,796 | 6,850 | 17,800 | **24,700** |
| PL to DE | 98,000 (2024, BBSR) | 11,286 | 16,120 | 3,200 | **19,300** |
| AT to HU | none found | 839 | 1,200 | none | 1,200 |
| AT to SK | 4,000 (2024, survey, weak); 1,630 (2013) | 3,779 | 5,400 | none | 5,400 |
| DK to SE | 910 (2024, Region Skane) | 2,067 | 2,067 | none | 2,067 |
| DE to CZ | none found | 5,058 | 7,230 | none | 7,200 |
| DE to PL | none found | 12,186 | 17,410 | none | 17,400 |

**The 15 rows** (hub zone: workers; total there with the border number's share):
- **HU to AT, 4 rows:** nrd Nordburgenland (all Burgenland) 13,000 (18,900); vie Vienna 6,800 (7,000); moi (Wiener Neustadt side) 1,800 (2,000); grx Graz 2,000 (2,000).
  - 20% of Burgenland's employees live abroad (Foresight 2024, opened), about 22,000 people from Hungary and Slovakia together. Vienna had 8,380 from Hungary in 2021, weekly and monthly included (Stadt Wien, opened).
  - Hungary's 2022 census (KSH Korfa 2024/4, opened): about 40,000 people in the three border counties work abroad, mostly in Austria, not all daily. 30,000 is a quarter under that.
  - moi and grx have no count of their own: my split of what's left.
- **SK to AT, 2 rows:** vie 5,400 (6,950); nrd 1,450 (1,600). Vienna had 8,564 in 2021 with weekly and monthly; the 2013 survey had 6,700 (33% of 20,280 trips).
- **SE to DK, 1 row:** cop Copenhagen 16,000 (18,000, 14% under the count).
- **CZ to DE, 6 rows:** rge Regensburg 9,400 (9,950); pss Passau 3,200 (3,240); ere Erzgebirgskreis 2,500 (3,000); zwi Zwickau 1,100 (1,800); bmb Bamberg 1,000 (1,730); drd Dresden 600 (2,470). but Bautzen none: 2,470 by itself against about 1,400.
  - From June 2019 figures by district (IAB Kurzbericht 9/2020 and IAB Sachsen 3/2020, both opened), scaled 34,200 to 40,000, and set about 10% under. The Bavarian districts list all foreign commuters; at the Czech line they are taken as Czech. IHK Regensburg says 13,500 a day into the Oberpfalz (opened; no year or source given).
  - ere, zwi and drd rest partly on a split of the Saxon districts the report doesn't give in figures.
- **PL to DE, 2 rows:** ber Berlin-Brandenburg 2,500 (3,500); mcn (Uckermark, Vorpommern-Greifswald) 700 (3,700). but none: about 12,100 by itself against about 10,400.
  - From June 2019 by district (IAB Berlin-Brandenburg 1/2020 and IAB Sachsen 3/2020, opened): border districts 14,400 of 68,902, scaled to 98,000 = 20,400. Assumes the shares held since 2019. Berlin's own 4,119 and Potsdam's 1,630 are beyond the reach and are not placed.

**Sources**
- Opened: BBSR's page (98,000 and "fast 40.000"), IAB-Forum (94,200 on 30 June 2023), the three IAB reports, KSH Korfa, Stadt Wien leaflet, Foresight 2024, BRAWISIMO AP5 page 29 (6,700 and 1,630), IHK Regensburg, Oresundsbron's release (21,585 both ways, Q4 2024).
- **Not opened:** Region Skane's report (refuses scripts, 403; its figures are from search excerpts: https://utveckling.skane.se/siteassets/publikationer/2026-rapport-oresundspendling.pdf); the table in the EU report with 60,000, 19,000 and 4,000 (only its page opened).
- **Not found anywhere:** the note's 29,800 (Hungary) and 9,258 (Slovakia) "AMS 2019". Leave them out.

## 3. Does the Luxembourg and Switzerland mechanism hold?
Yes with one row per receiving zone; no with one row per border. `place_border_slices` weighs home zones by workers x reach x jobs, caps each home zone at half its workers, and reads no border number.
On the live packs all 15 rows place in full. Three things to know (none stops the run):
- **Small places at the line get a lot.** Of the jobs in about 14 km squares: Waldsassen side (50.0 N 12.4 E) 57%, Hainburg and Kittsee 37-39%, the Koeszeg side of Burgenland 36%, Frankfurt (Oder) 8%. The jobs there are a population estimate. The two Tirschenreuth squares add up to 2,700, which is that district's own count.
- **Home towns at the half cap:** about 7,200 workers live in such zones by Koeszeg and about 1,000 near Domazlice.
- **Vienna is reached mostly at its edge:** half of the Hungarian row travels under 48 km, half of the Slovak row under 24 km.

## 4. What reads the border numbers, and what is made again
Neither the long trips rule nor its fit reads 0.07 or 0.10. `border_fit.py` and `border_table.py` only ask whether a pair is closed (0). `market.rule`'s hash leaves out `market.national`. **border_factors.json is not refitted.**
Order inside the one Europe run: solve (commutes, then everyday trips per unit), market step (registry's `national` pairs, `named` factors, `commute` rows), then drives, corridors, realms, outlines, place index, fit board, freeze, sync. Nothing outside it needs a rerun, except `start_difficulty.py` afterwards.

## Changes, by file
- `pipeline/borders.json`: the 43 pairs to 0.10; rewrite the note's sentence on open-area borders (0.10, IT-SI 0.05, IN-NP 0.07).
- `pipeline/net_commuting.json`: the 15 rows. `workers` is the placed figure; `definition` says the published count, the total aimed at, and what was left out as not daily. Remove the five placed directions from `pairs`; AT to SK and DK to SE stay there, AT to SK with the 2013 count added. Hubs are pack ids from the table. **Keep this row order** (each row uses up its home zones before the next): nrd, vie, moi, grx; vie, nrd; cop; rge, pss, ere, zwi, bmb, drd; ber, mcn.
- `pipeline/test_crossunit_borders.py` `test_national_factors`: **expected results change, approved here:** FR-DE, GB-IE, CH-FR 0.07 to 0.10. Add one assert each for DK-SE 0.05 and IN-NP 0.07.
- Docs: `SPEC.md` (the borders sentence in the demand section), `docs/demand-worldwide.md` (the same sentence, and the paragraph "Cross-border job-magnet hubs": which countries have rows, one row per receiving zone, workers = target minus the border number's share), `docs/zones.md` (0.07), `docs/demand-kernel.md` ("Open European land borders take 0.07"), `docs/data-register.md` (row "Cross-border workers, Europe": sources used, and the ones not opened).
- Stop rule: if a hub id isn't in `world_plan.json` under the row's country, `test_border_slice.py` fails: fix the row, not the test.

## Readers (grep, master)
Owner of the numbers: `borders.json` and `net_commuting.json`.
- 0.07 pairs: `sim/src/demand/joint_solve.rs:60`, `sim/src/bin/cross_everyday.rs:24`, `sim/src/demand/cross.rs:357` (`border`; its test at :783 pins none of the 43), `pipeline/borders.py:48`, `pipeline/market_zones.py` `assign_places` (writes `registry.market.national`), `pipeline/tier0.py:1793` (airport shares, at a pack's next build), `pipeline/solve_stage.py:30` (hash).
- Closed pairs only: `pipeline/border_fit.py:278`, `pipeline/border_table.py`, `sim/src/demand/intercity/tests.rs:885`.
- Reach only: `pipeline/build_city.py:930`, `pipeline/fit_board.py`, `pipeline/usa.py:18`. Home workers only: `pipeline/work_from_home.py`.
- Rows: `sim/src/demand/joint_solve.rs:62`, `sim/src/demand/border_slice.rs:90`, `pipeline/borders.py` `slice_named_pairs` (which hubs to look for in solved files), `pipeline/solve_stage.py:30`.
- In the game: `app/src/game/borderMults.ts:35` reads the registry, never the file. The sandbox's border multiplier for these pairs tops out at 10x instead of 14.3x once the run has written it.

## Landing it
**The settings can't simply sit on master.** Landing changes no live figure by itself, but the next job of any country would pick them up:
- a market step anywhere writes 0.10 into the registry while Europe's trips are still at 0.07 (sandbox cap wrong);
- a light pass redraws everyday trips across European borders at 0.10 with commutes still at 0.07;
- kept solve stages of every country are thrown away.

So build and review now, keep the branch, and **land it right before the run is queued, with the queue empty** and nothing else queued until the run is synced, or undone and the settings commit reverted (a run held on its fits leaves master at 0.10 and the live data at 0.07).

## The overnight run (the orchestrator's, not the builder's)
- **Countries (28, each with an end on a changed border):** `AT,BE,BG,CH,CZ,DE,DK,EE,ES,FI,FR,GB,GR,HR,HU,IE,IT,LT,LU,LV,NL,NO,PL,PT,RO,SE,SI,SK`. Liechtenstein rides in St. Gallen.
- **One rebuild queue job:** `["{py}","-I","trainworld/pipeline/world_run.py","solve","T-7559","<the list>","--jobs","{cores}"]`, `kind: rebuild`, `locks: own`, `backup: true`, `cores: 6`. Run the same command with `--dry` first and read the units. One batch, so both sides of every border come from the same night.
- **Length: about 5.5-6.5 h on 6 cores.** T-5548's Europe took 211 + 100 + 65 min = 6.3 h in three batches, 2.1 h of it solving; one batch saves about 1-1.5 h of repeated steps, and packs have grown since. On 4 cores plan for 8-9 h. It writes packs, so the queue must be free all night.
- **Undo copy:** the job's own `data/work/pre-T7559/` (the run prints its undo command), and the freeze that is newest before the start: write its name in the handoff. Undoing also means reverting the settings commit, or the next job applies them again.
- **After it:** read the log's 15 new "border slice" lines, the checks below, `start_difficulty.py`, then `run_commit.py sync`. `riders_check.py` before publishing (about 45 min on 4 cores).

## Done when (stated before the run; game against count, workers one way)
1. Every "border slice" line places at least 99% of its target, old rows too.
2. Five borders, busy direction: HU-AT 27,000-33,000; SK-AT 7,500-9,500; SE-DK 17,000-19,500; CZ-DE 22,000-27,000; PL-DE 17,000-22,000.
3. The four 0.07 was fitted on, both ways added up, each within 40% of its count (the fit board's own margin):

| Border | Count | Now | Expected at most |
|---|---|---|---|
| FR-DE | 52,679 | 43,200 | 61,700 |
| FR-BE | 55,851 | 32,800 | 46,800 |
| NL-DE | 53,080 | 48,800 | 69,800 |
| NL-BE | 56,780 | 35,000 | 50,000 |
| Sum | 218,390 | 159,800 | 228,300; pass 195,000-235,000 |

4. Luxembourg and Switzerland within 20% of their counts. Expected highest: Germany to Switzerland 77,400 against 66,799 (+16%, now +11%), since the border number adds on top. If one passes 20%, lower that row in the next run, don't rerun.
5. Fit board: for each of the 28, trips a person, share over 10 km and commuters between zones: no country that passes in the run's `fit-before.json` fails afterwards. Several already sit under the 22-28% share (Estonia 14%, Spain 17%); that isn't this run's to fix.
- **How 2, 3 and 4 are measured:** no committed tool adds up commutes by country pair. The builder writes `artifacts/trainworld/scratch/t7559/after.py`: it reads `commute` in market-rows.json (path as an argument) and prints, for the five borders, the four fitted ones and every placed row of Luxembourg and Switzerland, both directions, the game's workers, the count and pass or miss against the ranges here. Run on today's file it must give this plan's "Now" figures.
- A miss in 2 or 3 is reported with its figure, not rerun the same night. A miss in 1 or 5 holds the sync.

## What the player will see
More commuters and everyday trips across Europe's open borders: everyday trips up at most 40%, probably less, because they level off. Commuters into Burgenland, Vienna, Copenhagen, eastern Bavaria and Frankfurt (Oder) go up a lot, so lines like Bratislava-Vienna, Sopron-Wiener Neustadt and Malmo-Copenhagen carry more. The sandbox's border multiplier tops out at 10x.
**Would look wrong to someone who knows the place** (all are quiet directions, commuters, now to at most):
- Belgium to France 23,200 to 33,200 (count 8,582); Germany to France 12,300 to 17,600 (2,130); Netherlands to Germany 21,000 to 30,000 (6,470); Netherlands to Belgium 17,900 to 25,600 (11,490).
- Germany to Poland 12,200 to 17,400, as many as come the other way. The most obvious one: Goerlitz and Frankfurt (Oder) sending as many workers to Poland as they get.
- Switzerland to Germany 14,000 to 20,000, Luxembourg to Belgium 16,300 to 23,300: almost nobody does this. Austria to Slovakia 5,400 (1,630-4,000).
- Fixing these needs a number per direction: the part of T-7559 left after this step.

No player text changes. Changelog: one raw item, added with the run's sync, not with the settings.

## Not asked for, edit time, derived state
Nothing is built beyond the ask. Edit time: none, no game code changes. Derived state: `registry.market.national`, `slice_named` in the pair files, `commute` and everyday rows: all written by the run. In step again when it ends.

## Deletes
- The five placed directions in `net_commuting.json` `pairs` (they become rows), and the 0.07 sentences in the notes and four docs. No code.

## Production files
- trainworld/pipeline/borders.json
- trainworld/pipeline/net_commuting.json
- trainworld/pipeline/test_crossunit_borders.py
- trainworld/SPEC.md
- trainworld/docs/demand-worldwide.md
- trainworld/docs/zones.md
- trainworld/docs/demand-kernel.md
- trainworld/docs/data-register.md

## Done command and tests
Budget row: "Trip figures, sim" for the Rust test only; no game run, no benchmark. All three are allowed for a worker (`worker_allowlist.py`, asked with `--tree t7559`):
- `venv/Scripts/python.exe trainworld/pipeline/test_crossunit_borders.py` (master: 11 pass)
- `venv/Scripts/python.exe trainworld/pipeline/test_border_slice.py` (master: 3 pass; it checks every row's hub, country, year, source and unique key)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test border` (master: not run by me; includes `shipped_net_commuting_json_parses_cleanly` and `borders_json_national_factors_and_fi_ru_closed`)
- No new test, no fixture: the shipped tables are what is tested.
- The builder also reports, from a short script in its scratch folder: 43 pairs at 0.10, one at 0.07, no other pair changed against master, 15 new rows, 5 fewer `pairs`.

## Estimate
About 40 min for a Claude Sonnet builder, a guess from the size (two settings files, one test, four docs; no landed task matches it closely). Review about 10 min. The run is separate: one night.

VERDICT: simplest
