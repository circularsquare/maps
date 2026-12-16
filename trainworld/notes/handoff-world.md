# Orchestrator handoff, trainworld world data

Orchestrator: session 713b70e8-edde-47ac-a0d7-2865c8bdc410, name world data orch 0, account 1, since 2026-12-16 00:52
Updated: 2026-12-16 01:10

Rules live in docs/orchestrator-world.md (and docs/orchestrator.md with its per-moment files); this file is only what
is true now. Live state: `venv\Scripts\python.exe trainworld/tools/handoff.py status`, `tools/rebuildq.py status`.

## Now (Anita asleep from about 00:55; she said hand over)

- **Running in the queue: Mexico at 5 km** (job t6293-mx, started 00:24, joint solve at 00:50, est 90 min; runner pid
  39756, log artifacts/trainworld/rebuildq/t6293-mx-20261216-002419.log). Board before: MX live between 2.52. Ship if as
  expected (`fit_board.py yes MX`, plain python) and tell her the three numbers. MX 5 is in borders.json (1b47f1df8).
- **Running beside it: China's "with cut" before-measure** (`fit_board.py measure CN --label "With cut, 12-15"`, hidden,
  python pid 37464, claim cn-measure 2 world cores, log artifacts/trainworld/scratch/orchestrator/cn-measure.log,
  about 2 h from 00:30). Its time also says whether job 5's fit settle nears STEP_LIMIT_S["fit_board"] 7,200 s.
- **China next (T-6709, plan notes/T-6709-plan.md, checked twice; reach notes/T-6709-reach.md):** T-4044 landed
  (1370a8fbe: pipeline/china_totals.csv, 202 rows, newest totals; T-4044 stays open until China ships on it). Her OK on
  8 km (12-16). When Mexico's job has ended: borders.json `"CN": 8`, commit; `rebuildq.py drop` the 21 old China jobs
  (plan section 3 lists them); `rebuildq.py add artifacts/trainworld/scratch/orchestrator/rq-t6709-a.json` (jobs 1-4,
  previews clean: job 3 four regions, job 4 711 rows in 7 regions, all China, extracts to download); add
  rq-t6709-solve.json (job 5) only after jobs 3-4 end clean. Queue 12-17 h. Nothing else writes packs from job 2 to 5.
  After: plan section 4's checks, fit numbers to her.
- **Long trips (T-5960):** pull refit HELD by her (12-15). Per-country pull fit built, read-only, in tree t5960p
  (Opus builder done, Neon review fixes in, Fate: left): Europe 0.68, Japan 0.40 (she: Japan none), US a level gap
  (game about a quarter of NextGen 2022's long trips). Her 12-16: the pull has no real evidence; **fit trip rates and the
  income power instead**. LAND t5960p after Mexico's job (a pipeline landing is refused while a job runs):
  `agent-tree.mjs finish t5960p "<sentence>" --left T-5960 "her pick after the level fit" --change tooling`; the
  survey_pairs JSONs are generated (I ran pair_counts.py jp/us; last us run 00:45 lists 3 left-out zones). Then
  pair_counts.py jp/us into worker_allowlist PIPELINE_READS, after a Neon or Opus look at the rule.
  Level plan committed (98aa5b3b9, notes/T-5960-level-plan.md, VERDICT simplest): kR (ground) and kT (far) per group
  on live shapes; plan check passed with 3 fixes (notes/T-5960-level-check.md). Her answers 12-16 (in the plan's last
  section): trips abroad stay as now, held by lowering the border factor's 0.26, applied and checked by one real
  market-only pass (~2.3 h, 4 cores, her pick over figures-times-factors); Brazil partway. After t5960p lands: Opus
  world worker (La rows ~45 min, Lb level fit ~80 min), then the 2.3 h pass, then one table to her. US shape: T-6712.
  Running, mine: Opus research helper on long trips against income in poorer countries (her 12-16: "someone must have
  studied this globally"), writing research/long-trips-by-income.md; its sources may become fit rows for eps. Australia HSR PDFs in
  scratch/pairs-research/fetched/australia: delete both once stored (her: no extra copies).
- **Commute reach backlog (T-6293):** Mexico 5 (running), Brazil 5 (after China; its subset settled slowly, watch it),
  Philippines 5 (only ceilings; she declined the microdata), Korea 5 (census 1.48 per 100 against live 3.24; 5 km gives
  3.22 on the southeast and a 9.1 km mean commute against a published 9.2; notes/T-6293-asia.md), US: California's 17
  packs at 7 km first (notes/T-6293-us.md). Korea and the US after China.
- **Queue:** everything else held: area jobs fold into each country's no-cut rebuild ("all rebuilds should be no cut",
  her 12-15, docs/orchestrator-world.md); India's rebuild scales its 2011 census to state projections (her 12-16).
  Six jobs sit under closed tasks (t4876-seo, -riy-sa, -mum-in-maharashtra, t4366-*): fold into their countries' rebuilds.
- **Open with the main orchestrator:** T-6694 (seamless list in the Rust solver) is theirs; T-6700 done but `tasks.py
  done` refuses it (report r-4730fe43): ask them how it closes.
- **Tooling note for her (told 12-16):** the launch retry counter counts a run stopped at her hold as failed; she may ask
  for a fix.

## Which countries have had their no-cut solve

- **Done:** the 31 European countries in borders.json `commute_reach_km`, Japan, Indonesia (5 km), Bolivia (default
  10 km, both airport halves shipped 12-15 23:45, fit numbers flat).
- **Not yet, in player-priority order:** China (queued next), Korea, the US, the rest of East and Southeast Asia, then
  everything else. Estimate for the rest: about 70 machine hours at 6 cores, 2-3 weeks by calendar
  (notes/T-5548-remaining-estimate.md).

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
  (1796956127, China's after-check); North Korea's Chagang province shows as Jeogang-do (Discord 1581283195847049350).

## Only a person knows

- Never run a pipeline script with --help: realms.py has none and started a real run (12-14).
- A shell `cd` into a tree moves the app session's folder there for good; use `git -C` and full paths.
- start_hidden.ps1 over a live runner starts nothing; read the runner log's last line after a restart.
- An Astra (codex) agent's report arrives as a `[report, automatic]` message; still run `reports.py list` after a resume.
- `tasks.py launch` and the agent start go in separate calls, the start only if the launch succeeded.
- Workers can't run `rebuildq.py check` or anything on main's data: run those yourself at landing; never put them in a brief.
- Workers can't run a new pipeline script (worker_allowlist PIPELINE_READS): run it for them in their tree after
  reading what it writes.
- A pipeline data step (realgraph, realauto build, fit_board measure) is ours; fit_board and realauto need plain
  `python` (no -I).
- Worktrees pick up main's uncommitted game json (market-rows.json, registry.json) while a run writes them: they are
  never a worker's change; a landing leaves them out.
- `world_run.py <kind> --dry` takes under a minute for builds, about 9 minutes when it lists solve units.
- The venv has no pytest: tests run as `-m unittest discover -s trainworld/pipeline -p <file>`.
- WebSearch is capped per session (200, subagents share it): give research helpers a search budget.
- Persistent, don't kill: the queue runner and serve.py on 8800 (restart only with tools/ops/restart_serve.py).
- Uncommitted on purpose: `pipeline/world_plan.json` and the files runs write in `app/src/game/`.
- Standbys: two, 'standby: world data A' and the one started 12-16 ~01:25 (local_4749b0b7). docs/orchestrator/handover.md.
  /takeover step 3b (replace the used standby yourself on her next turn, never a card) is with the settings changer,
  waiting for her yes in its tab.
- Edits under .claude: the settings changer session (local_d759d2b7-072a-409d-a8c1-4f4b897130a9); it asks her itself.
- t4876-ahw-ir (failed, Isfahan airport staff) names 84 zones after the conversion: check before any `again`.
