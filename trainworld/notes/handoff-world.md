# Orchestrator handoff, trainworld world data

Orchestrator: session ebc9b922-19df-4091-948c-b6ef7f79cd60, name world data orch 22, account 1, since 2026-12-15 22:24
Updated: 2026-12-15 22:24

Rules live in docs/orchestrator-world.md (and docs/orchestrator.md with its per-moment files); this file is only what
is true now. Live state: `venv\Scripts\python.exe trainworld/tools/handoff.py status`, `tools/rebuildq.py status`.

## Now

- **Running:** Bolivia's second half (t5571-bo-w2: Santa Cruz takes Viru Viru airport's land; the first half,
  Warnes without it, shipped 12-15 22:13, freeze 20261215-221311). It finishes a move already half done. Ship it
  yourself if its fit figures are as expected (her rule).
- **Queue:** everything else is held. The area jobs (India, Pakistan, Saudi, Cambodia airport and unit moves, Cambodia's
  census, Kyiv) hold on her 12-15 words: no piecemeal rebuilds, they fold into each country's no-cut rebuild. China's
  ~20 jobs hold on China's switch. Six jobs sit under closed tasks and won't start until given an open task or dropped:
  t4876-seo, t4876-riy-sa, t4876-mum-in-maharashtra (T-4876, airport staff), t4366-mwh-plan, t4366-mso-plan,
  t4366-origins (T-4366, Mirwah and Mae Sot centres). Fold each into its country's no-cut rebuild.
- **Tidying done 12-15** (her ask): queue jobs name their places and use build, solve or rebuild only; the queue has one
  writer (`rebuildq.py add/set/hold/lift/drop/cores`, never a hand edit); no seamless list; no frozen pipeline copy
  (a pipeline landing is refused while a job runs). Open: **T-6694** (the seamless list's last trace in the Rust
  solver) is the main orchestrator's; **T-6700** is done but `tasks.py done` refuses it because the worker's last report
  says "left" and its tree is gone (the steps are done, recorded in report r-4730fe43): ask the main orchestrator how
  it closes such a task.

## Which countries have had their no-cut solve

- **Done:** the 31 European countries in borders.json `commute_reach_km` (EU, UK, Norway, Switzerland, Iceland), Japan,
  Indonesia (5 km), Bolivia's unit.
- **Not yet, in player-priority order:** China (next, her 12-15), Korea, the US, the rest of East and Southeast Asia,
  then everything else, including Europe outside those 31 (Russia, Ukraine, Belarus, Moldova, the Western Balkans,
  Türkiye, the Caucasus).
- Mexico and Brazil: reach set by T-6293 at 5 km (the floor; notes/T-6293.md). Their solves are not queued yet:
  borders.json MX 5 and BR 5, then `solve T-6293 MX` / `BR` after the Before-a-region checklist. Brazil's subset solve
  settled slowly (1.3% after 79 steps): watch it.

## Next

0. **Mexico at 5 km first** (her 12-15 ~22:50: "lets just run mexico switch first since it's ready"). Once Bolivia's
   second half has ended (jobs read borders.json mid-run): borders.json `commute_reach_km` add "MX": 5, commit it;
   `world_run.py solve T-6293 MX --dry` (about 9 min; check its units are Mexico's only); queue it with
   `rebuildq.py add`; the board's before is MX live (between 2.52). Ship if as expected. Brazil the same after.
   `--dry` done 22:37 (before the borders.json edit; units come from the registry, not the reach): one unit, gud-mx,
   Mexico's packs only. Job file ready: artifacts/trainworld/scratch/orchestrator/rq-t6293-mx.json. Left: the
   borders.json edit and `rebuildq.py add` once Bolivia's job ends AND trainworld orch 22 says T-6611 (pipeline/
   readsave.py) has landed (its finish refuses pipeline code while a job runs; promised 23:25).
   **Her idea: keep a backlog of fitted countries** (reach decided ahead by the T-6293 method on spare cores), so each
   country's full solve runs once at the right reach. Stage 1 (census between per pack) done by two Opus helpers:
   Philippines takes 5 km (only ceilings exist; orch 22's call; PSA microdata ask a-2026-12-15-51, optional); Korea: her
   download in, census between 1.48 per 100 commuters only (live 3.24); stage 2 done: 5 km gives
   3.22 on the southeast set against census 2.25, line rule says under the floor, so 5 km; game's mean commute at 5 km
   about 9.1 route km against the Korea Herald's 9.2 km she found (6-7 km if that figure is straight-line). Korea's solve
   comes after China, at 5 km unless she says otherwise (notes/T-6293-asia.md); US national 3.31 per 100 against live 4.21, stage 2 on California's 17 packs at 7 km first,
   1-3 h on one core, after China (notes/T-6293-us.md). Stage 2 sweeps wait for free world cores.
0a. **T-5960, the long-trip refit: HELD by her** (12-15 ~22:48, a-2026-12-15-49): "i'd rather hold off on landing 0.72
   ... itd be good to have the starting reference point be what's on live ... we might actually want to effectively
   lower intercity travel in some places." Today's fit gives 0.72/0.55 (the 12-12 table said 0.74); builder t5960v
   stopped and its tree removed (its edits were for the held values; nothing landed). The venv has no pytest: the
   plan's pytest done command runs as unittest. pairs-research done (research/intercity-pair-counts.md): Japan MLIT 2015
   932 prefecture pairs in hand (Japan exempt: checks), a few CA, AU, BR, VN pairs; Spain MITMA phone OD and Germany
   VP2040 could give many; almost nothing all-mode for lower-income countries. Waiting on her: NHTS OD export
   (a-2026-12-15-52), Australia HSR PDF (-53), the fit rule "typical pair matches, one vote per country" (-54).
1. **China's no-cut rebuild (T-6709).** Plan in: notes/T-6709-plan.md (p6709). China has no commuting census figure
   (T-5548 never measured it); reach guess 9-10 km from CAUPD-Baidu's Shanghai mean commute, decided by a Jiangsu-unit
   sweep at 10 km. Folds in 86 rows plus fii retired (T-6052, T-1765, 19 airport-staff rows to retask to T-6709,
   Hefei airport); about 10-13 h of 6-core queue. Neon plan check: PASS WITH FIXES (notes/T-6709-check.md: the Hefei retire job and the Tibet test
   solve each trigger a full-China fit_board settle and freeze, about 2 h each, not 5-45 min; drop the old China jobs
   before adding the new ones; --dry doesn't print fixed neighbours). Her 12-15 ~23:10 (a-2026-12-15-56): "for china lets fold in neweset population figures yeah. also we can probably
   start with a guess of 8km since its not that high income of a coutnry". Plan rewritten (p6709b) and checked twice:
   every China row built once on the newest totals, 8 km first, queue 12-17 h; the solve job is added only after the
   build jobs end clean. T-4044 prep running 23:45: Opus helpers cnpop-a/-b/-c gather totals (scratch/cnpop-*/part_*.csv,
   15 web searches each: the session's pool is shared), Sonnet builder t4044 (tree t4044): code and fixture tests
   done 00:15 (notes/T-4044.md in its tree); found townships.fgb's county codes are helper1m's, not GB/T, so the
   helpers keep GB/T codes plus Chinese names and the builder, resumed with the three part CSVs, maps them by name.
   Done command uses `-m unittest discover -s trainworld/pipeline -p test_china_totals.py`. Was: T-4044
   (China's newest populations: all 717 rows, about a day of work first) under her all-rebuilds-together rule.
2. Mexico and Brazil at 5 km (above).
3. The held area jobs fold into their countries' no-cut rebuilds as each country comes up. India's scales its 2011
   census to the official state projections, the China way (her 12-16 ~00:10, a-2026-12-15-59).
4. Before Europe's no-cut data publishes: check the BA data licence (Germany's census). After it ships: T-5549
   (Luxembourg and Geneva cross-border against published figures), T-6294 (Italy's reading), T-5960's values with the
   world light pass (notes/T-5960-plan.md).

## Her words, still holding

- Priorities are mine ("theyre mostly just to help you keep track", 12-13).
- A country with no survey: inside the five surveyed countries' real range or within 40% of its nearer end; the range
  (pipeline/fit_ranges.json) "shouldn't move from where we have it now unless u confirm with me" (12-13).
- Reach: floor about 5 km; rising with GDP per head is a pattern she expects, not a rule (12-15).
- Wroclaw car times: ignore. Car speed 0.75x and population 1.25x: no. Airports and tourist spots fold into T-3270.

## From trainworld

Hand-overs from the trainworld orchestrator; delete a line once acted on.
- 12-15 01:05 (orchestrator 0), T-5059's 5 judgment calls (Greater Cairo's new cities, Al-Kharga, Lesosibirsk, Trairao;
  ask a-2026-12-15-3), her words: "zone pieces: i dont particularly care about these places. we should do them on next
  rebuild of these regions." Fold each call into that region's next rebuild.
- 12-12 10:10 (orchestrator 9), players' place requests, her "yeah we can add these as build queue, none that high
  prio": Scranton and Wilkes-Barre (report 1797019689), Palau and Micronesia (1797045625), Sakhalin north of
  Poronaysk has no trips (1796725019), Chicago's real network in sandbox (1796695391).
- 12-12 09:40 (orchestrator 9), feedback sort's data bugs, yours to file or fold
  (artifacts/trainworld/scratch/orchestrator/feedback-sort-2026-12-12.md bugs 11-13): Shanghai and Nanjing real
  networks differ from the real ones (reports 1796716289, 1796717491); Macau's land sits mostly in Zhuhai's zone
  (1796956127); North Korea's Chagang province shows as Jeogang-do (Discord 1581283195847049350).

## Only a person knows

- Never run a pipeline script with --help: realms.py has none and started a real run (12-14).
- A shell `cd` into a tree moves the app session's folder there for good; use `git -C` and full paths.
- start_hidden.ps1 over a live runner starts nothing; read the runner log's last line after a restart.
- An Astra (codex) agent's report arrives as a `[report, automatic]` message; still run `reports.py list` after a resume.
- `tasks.py launch` and the agent start go in separate calls, the start only if the launch succeeded.
- Workers can't run `rebuildq.py check` or anything on main's data: run those yourself at landing; never put them in a brief.
- A pipeline data step (realgraph, realauto build, fit_board measure) is ours; fit_board and realauto need plain
  `python` (no -I).
- Worktrees pick up main's uncommitted game json (market-rows.json, registry.json) while a run writes them: they are
  never a worker's change; a landing leaves them out.
- `world_run.py <kind> --dry` spends about 9 minutes listing solve units.
- Persistent, don't kill: the queue runner and serve.py on 8800 (restart only with tools/ops/restart_serve.py).
- Uncommitted on purpose: `pipeline/world_plan.json` and the files runs write in `app/src/game/`.
- Edits under .claude: the settings changer session (local_d759d2b7-072a-409d-a8c1-4f4b897130a9); it asks her itself.
- Standbys: world data B (local_400d2207) and local_d561b0c0; the A standby was used at the 22:24 takeover. Replace a
  used one on her next turn, yourself (a turn a message began can't start a session).
- t4876-ahw-ir (failed, Isfahan airport staff) names 84 zones after the conversion: check before any `again`.
