# Orchestrator handoff, trainworld world data

Orchestrator: session 713b70e8-edde-47ac-a0d7-2865c8bdc410, name world data orch 0, account 1, since 2026-12-16 00:52
Updated: 2026-12-16 01:10

Rules live in docs/orchestrator-world.md (and docs/orchestrator.md with its per-moment files); this file is only what
is true now. Live state: `venv\Scripts\python.exe trainworld/tools/handoff.py status`, `tools/rebuildq.py status`.

## Now (Anita asleep from about 00:55; she said hand over)

- **Mexico at 5 km: shipped** 02:06 (`fit_board.py yes MX`, freeze 20261216-020638). Trips 2.59 -> 2.58, far 0.172 ->
  0.143, between 2.52 -> 1.80: shorter reach, fewer crossings, as expected. Told her.
- **China running (T-6709, plan notes/T-6709-plan.md):** CN 8 in borders.json (d218455b8); 21 old China jobs dropped;
  jobs 1-4 added (rq-t6709-a.json, `"locks": "own"` added to jobs 3-4, which add required); runner started 02:12
  (pid 9424 tree), job 1 t6709-cn-hfe-plan first. Before-measure done (CN live trips 1.0, far 0.96, between 1.0; 45 min,
  well under the 7,200 s settle limit). Add rq-t6709-solve.json (job 5) only after jobs 3-4 end clean. Nothing else
  writes packs from job 2 to 5 (the T-5960 2.3 h market pass included). Look at job 4 about 5 min and 2 h in. After job
  5: plan section 4's checks, fit numbers to her. T-4044 stays open until China ships on it.
  ~19:30: job 4 ended 14:22 (exit 3: 9 pop_vs_plan parks from the 2020 census factors, relaxed with setbuilt as
  T-1185; tia browser "no page errors", rerun only; qie). Landed T-6720 (left: qie build), T-6731 (left: 7 old rows),
  T-6716 (left: --check after China's market files). qie's plan row set to guangxi + vietnam by hand. `again
  t6709-cn-build` and the runner restarted ~19:35 (gates the parked rows, builds qie); then add job 5.
  **T-6732 launched ~19:40: Neon t6732** (brief artifacts/trainworld/scratch/orchestrator/brief-t6732.md; "Code
  written" first, then an Opus review of its diff; its 2.3 h market pass is a queue job after China's job 5, not
  the worker's). Orchestrator 12 freed slots and holds its starts until **T-6741 stage 1 (Astra) and T-6742
  stages 0-1 (Opus)** are running: next, launch both (briefs from their plans; T-6741's check fixes and T-6742's
  notes, incl. her curve-shape and staying-home questions and Carbon's gate fixes).
  Earlier: jobs 1-3 done; job 4 t6709-cn-build (711 rows, batch 20261216-025359, started 02:53, backup
  data/work/pre-T6709/20261216-025359) running: 393 rows started by 10:30 (7.6 h), so it ends about 16:30-17:00.
  Parked so far: hag (pop_vs_plan 1.52), dot (0.70): look at each after the build (a known reason: relax with it, as
  T-1185 did; else a fix), rebuild with qie before job 5. **qie (Qinbei) failed** 06:18 on its asia/sea read (30 min limit;
  same as 10-25, T-1185). T-6720 **built, ready to land** (tree t6720, Fate: done, gates ok): plan_sources.extracts()
  owns the asia/sea -> asia/vietnam swap, order kept; parts_run imports it. Cause: asia/sea and asia/vietnam tie on
  share and the group came first. When job 4 ends: land t6720, set qie's extracts by hand to guangxi + vietnam in
  world_plan.json, queue a qie-only build, then job 5.
- **Long trips (T-5960):** pull refit HELD by her (12-15). Per-country pull fit built, read-only, in tree t5960p
  (Opus builder done, Neon review fixes in, Fate: left): Europe 0.68, Japan 0.40 (she: Japan none), US a level gap
  (game about a quarter of NextGen 2022's long trips). Her 12-16: the pull has no real evidence; **fit trip rates and the
  income power instead**. t5960p landed 02:08 (a2cf6b675; T-5960 left open on the level fit). T-5960 closed (retry limit; the
  rest split): **T-6716, the level fit: built** (Opus t5960l, report
  03:20, notes/T-6716.md; released from the board). National totals give kR 0.86, kT 1.86; pairs say kT ~1.0 (shape);
  eps stays 0.7; one border value can't hold trips abroad (US -29%, GB +34%). Her asks a-2026-12-16-9 (totals or pairs)
  and -10 (accept spread or a home-only level). Review's 4 fixes done (04:xx; both pairs reported, neither applied:
  median 0.80/1.86, totals 0.86/1.86; border 0.092 leaves US -29%, BR -64%, GB +49%). Her 12-16 calls: national totals (0.86/1.86), levels at home only, trips abroad
  separate (T-6730: one factor per border, research helper writing research/trips-abroad-by-border.md); pull dropped
  (her ~09:40). t5960l resumed ~09:45 to plot the rate over distance (today, new levels, no pull) for her smooth-curve
  question: PNGs in artifacts/trainworld/scratch/t5960l/curve/ (done ~10:10, sent her curve-all.png). Proposal
  to her: one smooth sum R d^-A + Rt d^-G with no 300-700 km crossfade, fitted with the levels, one 2.3 h pass for
  levels + no pull + the new shape; waits on her yes. t5960l is near 450k tokens: a new builder does it.
  T-6732 plan done (notes/T-6732-plan.md, PNG artifacts/trainworld/scratch/t6732p/out/smooth-all.png): the plain sum
  fails (ground overfills 300 km+), so keep both parts with a smoothstep handover in log km over 300-700; kR 0.856,
  kT 1.917; pull off; one 2.3 h pass. Neon check (notes/T-6732-check.md): simplest, FAIL on gaps (levels must
  multiply after the normalisers; many pull readers; done command; goal D3: the pull carries the beach/resort boost).
  Plan revised (~11:40): her calls in (S curve yes, resort boost its own factor, domestic only; her "yes S curve"
  = build without waiting once the check passes). Neon recheck: PASS WITH FIXES (5: dep vs leaving_by "elsewhere"
  scaling, t4632.rs reads .b, corridor_file TripPrep domestic factors, domestic default [1,1] + t1148 override
  compare, wiki pull_w). Her ~12:00 calls: drop Poland's pull; per-country levels OK, Europe higher; world kT ~2.2;
  rethink the 300-700 window (shorter/lower?). ~12:20: the US and Japan keep their own pairs, Europe its own, the
  rest the US-Japan blend. Refit done ~12:50 (plan committed; PNG artifacts/trainworld/scratch/t6732q/out/
  plan-300-700.png): US 0.910/2.001, JP 0.802/1.833, blend 0.856/1.917, BR 0.687/1.028, Europe (open_area, one pair)
  1.149/3.899; window kept 300-700 (shorter ones tested, worse). Ack a-2026-12-16-29 filed. Neon recheck: PASS, no gaps. Ready to build once t5960l lands.
  T-6740 filed (trip counts by what's nearby; her "leave as is for now"). T-6741 (demand explorer, her 12-16): Opus
  plan done (notes/T-6741-plan.md: tools/demandview as twdemand, longtrip_fit's scenario engine via a serve.py
  helper route, stages 1-2 Astra after T-6716 lands, 3a Opus after T-6732, 3b Astra). Neon check: PASS WITH FIXES
  (drop prep.py/real.json, match airports at helper start; serve.py and served.json are the orchestrator's to land
  and wire; helper spawned windowless, exits on stdin EOF; gates in each done-when; Market.directed needs a
  ground/far split; seconds limits as measured, not gates). Put them in stage 1's brief. Asked
  her: flights / GTMD judging rules, and the exact one-city mode later.
  Her ~14:00 calls: China takes the blend (DECISIONS 12-09 line updated); trips abroad fixed in shape per border
  but generous overall (T-6730). T-6742 filed: long trips by purpose (her idea); Fable design round running (her yes ~14:10;
  claude_audit.py, brief artifacts/trainworld/scratch/orchestrator/brief-t6742-fable.md, out notes/T-6742-design.md);
  then a Carbon check, then to her. Design done (notes/T-6742-design.md: four purposes on one formula with a
  stay-home term; stage 0 purpose rows, stage 1 read-only fit as the go/no-go gate, stage 2 build). Carbon: simplest,
  PASS WITH FIXES (notes/T-6742-check.md: gate must add trips abroad, Hakone/Atami, Brazil pairs, floors at 1.0x;
  stayed-home trips must not leak into "elsewhere"; keep a mode-choice eps; survey_targets needs a purpose filter;
  full reader list). Her yes ~15:10 (notes/T-6742.md: social/business/tourism/outings, business on jobs,
  tourism by attractions with per-zone overrides, income powers by hand, NO stop rule: the fit is a report).
  Launch stages 0+1 (Opus) once t5960l lands; Carbon's fixes in the brief.
  She left ~12:20 for the day; her Poland and France asks are answered by these calls
  (Poland's pull goes; France via Europe's own pair). Fresh Opus planner (t6732q, background) revising the plan; then a
  light recheck. Build after t5960l lands (both touch longtrip_fit): a Neon builder per the model split
  (sim-heavy; Opus review), brief = the plan + notes/T-6732-check.md's fixes; then the one 2.3 h pass. Asked her: Poland's near pull (Warsaw -
  Kraków falls to 4.4k, under 7.2k by rail alone), and France's 300-700 km shortfall as a follow-up. Asked her: build without
  waiting if the done-when passes? France (home 0.65x EMP, abroad 2.6x): ask filed, my pick a follow-up. T-6733 landed 554519a4d: the GTMD
  viewer, http://localhost:8800/twtrips/ (GTMD CSV in data/raw/gtmd2/, 278 MB, kept for T-6730). T-6731 (Sonnet t6731): fit board labels with cut
  or the packs' km: **built, ready to land** after China's queue (fit_board.py is pipeline); US before set to with
  cut by hand; after landing, look at http://localhost:8800/twfit/ (builder had no screenshot). Ready to land after China's queue (pipeline landing refused while a job runs) with
  `--left T-6716` for her calls and the 2.3 h pass; then rerun `longtrip_fit.py --check` once China's market files are
  back. Australian PDFs deleted. Still to do:
  pair_counts.py jp/us into worker_allowlist PIPELINE_READS, after a Neon or Opus look at the rule.
  Level plan committed (98aa5b3b9, notes/T-5960-level-plan.md, VERDICT simplest): kR (ground) and kT (far) per group
  on live shapes; plan check passed with 3 fixes (notes/T-5960-level-check.md). Her answers 12-16 (in the plan's last
  section): trips abroad stay as now, held by lowering the border factor's 0.26, applied and checked by one real
  market-only pass (~2.3 h, 4 cores, her pick over figures-times-factors); Brazil partway. After t5960p lands: Opus
  world worker (La rows ~45 min, Lb level fit ~80 min), then the 2.3 h pass, then one table to her. US shape: T-6712.
  Poorer countries researched (research/long-trips-by-income.md; summary in the plan's last section): 0.7 fine under
  300 km, far trips likely steeper (1.0-1.2); told her 12-16 ~01:40. Australia HSR PDFs in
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
- 12-16 13:10 (trainworld orchestrator 12): trees t5960l (long-trip fit, notes/T-6716.md), t6720 (parts_run/plan_sources,
  notes/T-6720.md) and t6731 (fit board) have pipeline-only changes and no agent on the board: yours, I think. Land, file or
  remove them, or tell me if any is mine.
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
- Standbys: two, 'standby: world data A' and the one started 12-16 ~01:25 (local_4749b0b7). docs/orchestrator/handover.md.- Edits under .claude: the settings changer session (local_d759d2b7-072a-409d-a8c1-4f4b897130a9); it asks her itself.
- t4876-ahw-ir (failed, Isfahan airport staff) names 84 zones after the conversion: check before any `again`.
