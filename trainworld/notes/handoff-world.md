# Orchestrator handoff, trainworld world data

Orchestrator: session 403af326-c064-4380-a97e-ec037fe0b65c, name world data orch 11, account 1, since 2026-12-15 11:50
Updated: 2026-12-15 11:50

## First, for the next orchestrator (12-15 11:45)

- **12-15 14:20**: T-6640 L-B on master e72b634b0 (main orch 13 landed it; its NYC figure diff still owed to me). seams.py
  run on main (197 pairs to 1.0, borders.json uncommitted until a run commits it). borders.json ID reach 5 (her floor).
  Her 12-15 ~14:40 (correcting ~14:35): "if it lowers trips from live ... because we think the actual correct number is
  below live. so if we improve on that, i think its fine": baseline is what players have now, the beta (freeze
  20261214-114527, Indonesia with the cut): trips 2.70, far 18%, cross zone 4.7. If the 5 km numbers come out below those, it
  ships without her look (fit_board yes ID if held); else to her first.
  Queue job t6293-id-5km (Indonesia's 7 units, dry run: all 7 units Indonesian) running, runner pid 38536 (cmd). Look at
  5 min and 2 h; then the fit board's three numbers to her. The 15 old single-zone jobs (Bolivia, Seoul, ...) held "waits for
  T-6646". L2 (stop) Code written with Neon's 3 fixes (r-3bf165a8; review
  artifacts/trainworld/review/t6629-L2-review.md, APPROVE WITH FIXES, fixes done; chain.py added outside its files): land with
  `agent-tree.mjs finish t6629 ... --left T-6629 "parked-row half (L4)"` once the runner has exited after Indonesia (it is the
  only ready job), --skip-checks only for T-6650; then the settings changer allowlist line for `world_run.py stop`, delete
  stop_at_groups.ps1 and stop_after_step1.py; launched 14:08; its landing waits for the runner to be idle (pause with
  `rebuildq.py stop` first, restart after). Answered its test question (case 4 -> rc 0, carries on).
- **12-15 13:55**: T-6654 L1 landed bbe77362e (T-6654 archived; holds rewritten: 15 China's switch, 14 cleared, t4065-pull
  its own check). Queue runner left STOPPED on purpose: L2-L5 land in world_run/rebuildq and Indonesia 5 km waits for L-B; start
  it only between landings. T-6640 L-B handed to main to land (handoff.md "From world data"; messaged); then seams.py on main.
  L2 (stop) briefed under T-6629 (artifacts/trainworld/scratch/orchestrator/t6629-brief.md; T-6629 has "Plan:
  notes/T-6654-plan.md", check copied to T-6629-check.md and T-6646-check.md, 7151b6b0f). Launch refused only because t6640b
  holds fit_board.py: once main lands t6640b, run the tasks.py launch with L2's block (plan lines 115-135, not brief.py's
  printed --files, which are L1's), then `codex_agent.py start t6629 --brief <that file> --task T-6629 --tree t6629
  --new-tree --model gpt-6.3-astra`. Main orchestrator 11 is handing over; its successor lands t6640b and messages me.
- **12-15 13:37**: T-6654 L1 launched (Astra, tree t6654; plan + check committed 0e52d0cb0, VERDICT simplest). T-6640 L-B
  reported Code written (r-92b544f6, read; it reached main's inbox: T-6435): Opus review running ->
  artifacts/trainworld/review/t6640b-review.md; its joint_gravity bin test needs `agent_cargo.py test --demand`; then hand
  the landing (sim + pipeline) to the main orchestrator via "From world data". Asked her: may a job name several
  countries/regions (each named) instead of one per job? Japan is among the 63 hand-built cities L4 converts: name Japan in
  L4's brief and require a Japan rebuild dry run before L5 deletes the chains.
- **T-6293 reported** (via orch 10, which is done; notes/T-6293.md, staged only): India about 5 km (B-28), Indonesia 3 km
  under Sakernas, but India shorter-than-richer contradiction; next Mexico (INEGI 2020) and Brazil (IBGE 2010). Its 2-line
  docs/data-register.md hunk (India, Indonesia commute cells) is uncommitted: stage only that hunk. Ask a-2026-12-15-23
  (Indonesia 3 km now or wait for a distance source) put to her.
- **12-15 13:16**: T-6640 L-B launched (Neon, tree t6640b, gemini_agent.py). Indonesia measured after no cut: trips 2.695
  (before 2.70), far 18.0% (18%), cross zone 5.32 (4.7, +13%; Sakernas ceiling 2.7, T-6293 shortens reach); told her. Hand
  freeze 20261215-131544 (342 zones moved over 20% since the beta: Europe + Indonesia), synced b983ef98c; t6263-id-nocut
  dropped from the queue (shipped by hand). Her 12-15 "yes please get these workflow changes in": Opus
  planner writing notes/world-tooling-plan.md for T-6654, T-6646, T-6629 (then Neon plan check, then Astra builds in order).
  Her 12-15 ~13:40: "i'd really like this to simplify our process rather than complicate it ... we don't have that many types
  of runs we want to do": planner redirected to a few named run kinds, each taking only a list of places, fixed steps, one
  stop, old modes/flags/scripts/rules deleted; plan leads with before/after counts. Show her that before any build.

- **t6263-id-nocut's fit_board settle measures ~98 countries** (12-15 ~12:55; diagnosis scratchpad settlediag/): its
  fit-before.json was written by fit_board before 6e5f77071 (every country) landed mid-run, so every newly covered country
  counts as changed; 3-5 h on 1 core, and could hold the freeze on ~97 first-time countries. Stopping python 30288 + child
  trip_bands.exe 43360 was refused to orch 11 by the auto-mode check; she stopped it 13:12 (job failed as expected, runner
  ended "nothing left to start"; borders.json committed 2962730ec). T-6629 widened: one allowed stop command. Next: `fit_board.py measure ID`, then a
  freeze by hand and the game json sync. Root cause (a job spanning a code landing reads new code): add to T-6646's notes.

- **T-6652's report is in** (12-15 ~11:55, via orch 10; figures in notes/T-6652.md "Figures"): US NHTS 2017 3.13 trips a day,
  26.2% over 10 km (route 13 km; straight line about 25%), cross zone 3.31 per 100 (ACS 2016-20 county flows, pairs in
  artifacts/trainworld/scratch/t6652/us_pairs.json); South Africa NHTS 2020 about 1.0 trips a day, a floor, no far row. US 5+
  factor and Connecticut crosswalk are from memory: check in the plan. Next: one plan (Opus) + landing with T-6651, so ZA shows
  as an at-least mark.
- **Reach floor about 5 km** (her 12-15 ~14:00): Indonesia takes 5 km (not 3), queued after T-6640's L-B lands. Reach
  rising with GDP per head is NOT a rule, only a pattern she expects might emerge from the data ("indonesia being lower
  than india is not a break in the rule"): never call a country an exception to it. Her "clean up all these weird cases and
  keep what we actually would want to use" = yes to notes/world-tooling-plan.md; build L1 once Neon's check passes. Plan now
  notes/T-6654-plan.md; Neon's free-form check PASS WITH FIXES (artifacts/trainworld/gemini/world-tooling-plan-check.md),
  planner applying them + production-file blocks; then the standard check (plan-check-generic.md -> notes/T-6654-check.md,
  needs "VERDICT: simplest"), commit plan + check, brief.py T-6654 --kind tooling (Astra). Her 12-15: no limit on how many
  countries a job names ("just drop the limit please. seems not worthwhile"; Sonnet helper removing it from the plan), but
  places are always named, never implied; no whole-world option;
  Seoul and the US metros become ordinary rebuild jobs (no chain.py) unless something real stops it.
- **Her words in orch 10's tab 12-15, not in asks-log**: where a country has no data, reach may follow GDP per head as a
  rough pattern (T-6293's goal); cross zone range 0.6-10 for multi-zone countries; fit board asks all done and live; weigh any new check's
  load against its benefit.

- **Indonesia's no-cut re-solve** (t6263-id-nocut, `join --reseam --ids sur,med,mat,hul,nax,waj,pua --merged-solve`, started
  11:07) had 5 of 7 groups passed at 11:40. When it ends: read its fit-board row for ID (the before record is "With cut, 12-15":
  trips 2.70, over 10 km 18%, cross zone 4.7) and give her the three numbers' percent change. Expect cross zone above the
  Sakernas 2.7 ceiling (research/travel-evidence-world.md); a shorter Indonesian reach comes from T-6293. Its run commits
  borders.json at the end.
- **Then launch T-6640 L-B** (the 10 km default): brief ready, artifacts/trainworld/scratch/orchestrator/t6640b-brief.md;
  the launch line is in t6640b-launch.txt but use --files without fit_board/test_fit_board/index.html (L-A's, landed). It was
  refused at 11:20 only because borders.json was uncommitted mid-run. Neon (gemini_agent.py). Its sim part lands through the
  main orchestrator (orchestrator 11 now). After landing: seams.py on main before any solve.
- **Two subagents of orch 10's session report to it; orch 10 forwards their reports to you**: T-6293 (India's reach from B-28,
  Indonesia's at 4/6/8 km staged; notes/T-6293.md) and T-6652 (US NHTS 2017 and ACS county flows, South Africa NHTS 2020
  figures; notes/T-6652.md). Then T-6651 (city-survey and at-most marks) and T-6652's code go in one small landing (plan first).
- **Mine to build, filed today**: T-6629 (a parked row leaves its group unsolved), T-6646 (widened 12-15 on her ask: one pack
  set for every world_run mode, bare reseam refused unless --world, the solve refusing units outside the set; notes/T-6646.md;
  build before China's run), T-6653 (missing lines graph names its rebuild command), and from her consistency ask's survey
  (notes/world-tooling-survey-2026-12-15.md): T-6654 (P2, merged solve default + stale holds, before China), T-6655 (queue's
  one writer), T-6656 (seamless deletion after T-6640); folded into T-6629 (clean STOP), T-6435 (one status), T-6651 (measure
  any reach). Order before China: T-6654, T-6646, T-6629. T-6650 (work-from-home test uses a copied pack; it fails on master, so landings use --skip-checks for it).
- **Her answers 12-15 ~12:05**: measure Mexico, yes (done: 11-29 solve from the 09:41 freeze vs live 12-15 re-solve, all
  three numbers within 0.01%: trips 2.590, far 17.2%, cross zone 2.52; told her; nothing to hold; the old solve stays in freezes 20261215-094127 and the beta's 20261214-114527 if she wants it
  back); a fourth board number for cross-border commuters, no; look into what deleted data/work/realgraph-lines, yes (Opus
  read-only helper done: the 12-07 test wipe of data/work (T-5725) took it; T-5725's "Still gone" table missed it because
  its only reader is hand-run realnet.py; evidence scratchpad realgraphdiag/evidence.md. To file (P3, mine): realnet.py /
  realcorridors.py name `realgraph.py --lines-only <cc>` when a lines graph is missing.
- Her 12-15 rules: weigh any new check's load against its benefit (no big delays, complexity or new ways to stall); fit board
  wording is hers (columns "Trips per day", "Cross zone commutes", "no figure"); next region is China, one no-cut rebuild,
  after the pre-run checklist (docs/orchestrator-world.md "Before a region's run").

Rules: docs/orchestrator-world.md (lasting habits go there, never here). Start: `/takeover trainworld world`. Live state:
`venv\Scripts\python.exe trainworld/tools/handoff.py status` (run it after any resume too, so queue messages reach
you), `tools/rebuildq.py status`. Main orchestrator:
see notes/handoff.md's Orchestrator line. The plan of record for the commuter cut is `notes/no-cut-plan.md`.
My helper scripts (queue edits, relax jobs, OSM frees, water lookups): artifacts/trainworld/scratch/orchestrator/world-tools/
(each says its usage at the top).

## Running now (12-15 06:35)

1. **Europe's second half is done** (eu-rest, T-6263): 12-15 01:32-03:11 on 6 cores, all 19 joint groups passed, freeze 20261215-031052
   (game json synced 05d4730aa). Since beta (20261214-114527) 198 zones moved over 20%; 195 of them gained trips to other zones; the other 3
   are Rosenheim (people -12.8%), Melilla and Alentejo Central. Fit board held EE, FI, NO, SE (below). **Riders report (T-6386)**:
   report done 03:43 (31 min, 7 saves): artifacts/trainworld/review/riders-20261215-031052.md; London +4.9%, Berlin -0.7%, Paris +0.1%,
   Madrid -1.8%, her Tallinn save -4.0%, Moscow and St Petersburg unchanged; no line over 20%. Given to her 12-15 ~04:00. Nothing from Europe
   ships before she has looked; then `freeze.py keep 20261214-114527 --off`. Publish skill says about 30 minutes (501371c8d). T-6386 is done in fact, but `tasks.py done` refuses on its old report's "fate: left: the orchestrator's real run" line: close it by hand (orchestrator 8).
   Release 0.5.0.3 is cut from a release branch with freeze 20261214-114527, so master syncs don't touch it.
   **A STOP file does not stop a join** (world_run reads it once, at start): to split a chain, end the @groups step before any join.group-* log exists.
   **`join --reseam` ignores --countries**: it re-solves every unit worldwide whose seamless factor moved (12-15 10:07 the Indonesia
   job took 20 units: Mexico's gud-mx solved and went live, France stopped mid-solve by PID at 10:55, the rest not run). Always pass
   `--ids <a pack of each unit>` and check with `--dry` first. Mexico's re-solve (with its cut, today's seams) rides in the next freeze.
   After T-6640's L-B, seams.py moves every pair to 1.0, so a bare reseam would take the whole world. Fix filed: T-6646 (mine, P2).
2. **Her standing OK for held countries ended 09:00 on 12-14.** Italy accepted on her yes 12-14 19:40 (3.71 commuters to another zone per 100
   people, 1.93x its census, as planned; `fit_board.py yes IT` froze 20261214-193958). Sweden, Norway, Estonia and Finland accepted on her yes 12-15 09:41
   ("fine to ship for now"; last freeze 20261215-094127, publishable). Her question 12-15: should sparser countries sit lower,
   and should reach grow or shrink with sparsity (answered: lower is expected where zones are big; no change made).
3. **Sumatra's census rebuild runs** (t2106-id-sumatra, T-2106): 33 rows on the 2020 census plus acb with Kota Sabang (T-3434, folded
   in), --merged-solve, started 12-15 06:10 on 6 cores, about 3 h. Then Java's (t2106-id-java-plan, -java) and the east's follow in the
   queue, with --merged-solve added 12-15. Jakarta's islands (T-6053) are done:
   Java joined 06:03, freeze 20261215-060355; jak has a top_cell_jobs relax (Sudirman 53,600); Java's zones gained 20-36% trips to
   other zones (told her). Sendai (T-3325) is shipped (06:30): both Senzan patterns stop at Toshogu, nothing else lost; data/work/
   realgraph-lines/ was missing and is rebuilt (all 19 regions); changelog item c678 is in next.json, uncommitted; forwarded with the parked-row group task (P2) to trainworld orchestrator 8 (session ede69081), the main orchestrator since 12-15 01:55.
4. **T-6463 is on master** (575a7abd6): the first rebuild after it recounts every row once, then track changes cause no recount.
6. **T-6502 is on master** (92a865872): in eu-rest seams took 642 s the first time (refill), then 8 s; regions 132 s. Told her 12-14.
   The world before 12-09 is kept for good (her 12-14): `%USERPROFILE%\backups\trainworld\keep\` and gdrive:trainworld-backup/keep/. Windows updates are paused until 01-18.
7. Reports can miss you after the app resumes a session: run `handoff.py status` at each wakeup and read `reports.py list` (T-6435 is the fix).
8. Edits under .claude: the settings changer, session local_d759d2b7-072a-409d-a8c1-4f4b897130a9 (by id); it asks Anita for a yes in its own tab.
9. world-tools: sizes.py (its "own" counts every file under 1 MB, hard links too, so it overstates what a delete frees), drop_backups.py, drop_osm.py, pool_run.py (a hand job inside the world pool), set_hold.py,
   drop_jobs.py, widen_rows.py, stop_at_groups.ps1 (ends a run cleanly before its joint solve, e.g. when a row of the group parked).

## Next

1. Indonesia's census (T-2106): Sumatra passed 07:20 (freeze 20261215-071950), Java 08:09 (20261215-080829). The east's first try
   parked kee (pop_vs_plan 1.57, top_cell_jobs_vs_size 616) and mle (pop_vs_plan 1.52), both census-right island zones: stopped at
   @groups 08:44, relaxed (t2106-kee-relax1/2, t2106-mle-relax), t2106-id-east re-gated on its packs (no --rebuild).
   Done: east passed 09:37 (freeze 20261215-093609), T-2106 and T-3434 closed. Next: the `--merged-solve` one-row rebuilds (Bolivia first).
   Her 12-15 ~09:30: "the northern europe numbers are a bit small yeah" (SE NO FI EE, all at the 10 km default reach; board ratio
   0.41-0.58 of Europe's 1.9 floor): offered raising their reach and re-solving. Mongolia's pre-T4703 deleted on her yes (2.1 GB);
   "Eastern Indonesia and Timor-Leste" OK. Densest-cell jobs limit raised to 80,000 on her word (718063a74). Java's 20-36% rise in
   trips to other zones is NOT explained yet: Indonesia still has the cut (no commute_reach_km), so it isn't the no-cut change. Diagnosed 12-15 10:20 (Opus subagent, outputs in scratchpad javadiag/): Java's last solve before 12-15 was 11-02; since then 21 Java seamless lines (T-1192/T-4053, borders.json) went up to 0.7-1.0, e.g. Jakarta-Karawang 1.0. Packs touching a raised line +26.7% trips to other zones, others +5.6% (census rebuilds), unchanged unseamed ones +1.1%. --merged-solve and c4354dc84 move about 1%, so Europe is unaffected. Her 12-15: keep them ("sure we can keep"). Beta freeze 20261214-114527 released from keep (she saw the riders report). Small-town job-share limit (top_cell_jobs_vs_size) raised 600 -> 800 on her word.
1b. **Her 12-15 ~10:00: no cut by default, 10 km** ("ok yeah no cut 10km is default"). Indonesia switched now: borders.json ID 10,
   with-cut figures measured as the board's before record (trips 2.70, far 18%, between 4.7), t6263-id-nocut (join --reseam
   --countries ID --merged-solve) started 10:07; show her the three numbers' percent change after. **T-6640** (filed by
   orchestrator 8, notes/T-6640.md): the 10 km default everywhere, the board holding countries it can't compare, and percent
   changes on the board. Plan notes/T-6640-plan.md (my calls at its top), Neon check PASS WITH FIXES. Two landings:
   L-A (fit board) landed 6e5f77071 (Neon review fixed first; --skip-checks for test_work_from_home's live-pack test, failing on
   master too, told orchestrator 11). Next: L-B (the default, Rust + Python: plan section L-B; brief.py with --model omitted
   (the "astra" short id fails); its sim part's landing goes to the main orchestrator), then seams.py on main before any solve.
   Her board answers 12-15: default label yes, re-hold at 40% yes, keep x, recent first, ranges 1.93-3.13 / 22-28% / 0.6-10.
   **T-6293** (her "can start now" 12-15 ~11:30): widened to a reach curve by GDP per head; an Opus subagent fits India (B-28)
   and Indonesia (under the 2.7 Sakernas ceiling, staged 4/6/8 km), notes/T-6293.md; Mexico and Brazil next. Her plan for the rest of the world: keep going region by
   region, China next (about 20 China queue jobs waiting on its switch: fold into one no-cut China rebuild; check T-5548's
   measured China reach first). Fit board columns renamed "Trips per day", "Cross zone commutes" (her 12-15).
2. **T-6629** (filed by orchestrator 8, mine, P2): a run whose row parks leaves that row's group unsolved. World-run tooling: Astra
   (codex_agent.py) after a plan, per docs/orchestrator.md. Until it lands, stop such runs with world-tools/stop_at_groups.ps1.
   - **Her standing OK, 12-13 ~13:05 until ~12-14 09:00:** "for the next 20 hours or so just go ahead unless something
     looks clearly wrong AND it needs my input to help resolve it": run `fit_board.py yes <cc>` for a held country
     yourself. After 09:00 a held country waits for her look at http://localhost:8800/twfit/.
   - A row parked on water_points_in_water by a small untagged pond (Ben Gardane, Damavand, Kalymnos): world-tools
     water_at.py to confirm, add_relax_jobs.py to queue relax + gate (+ join only outside Europe; for a European row
     drop the join and point eu-rest's `after` at the gate with swap_after.py), then drop the failed record.
   - OSM cap (15 GB, hers; on disk ~8 GB): if it refuses again, free the gated European rows' extracts with
     drop_osm.py (eu-rest reads no OSM; T-6436 makes the sweep do it). Geofabrik down: pause, wait (geofabrik_up.ps1).
   - After eu-rest: T-5549 (Luxembourg and Swiss cross-border vs published), T-5960's values with the world light
     pass (notes/T-5960-plan.md), T-6294 Italy's reading, T-6307's changelog item and Europe's (draft in
     notes/T-6263-plan.md). Check the BA data licence (Germany's census) before Europe publishes.
2. Tooling after T-6386 and T-6461: T-6435 (re-record the inbox on resume; a .claude hook, through the settings changer), T-6436.
3. Commuting checks once Europe ships: Luxembourg's trips to other zones rose 465% and Geneva's 205% against the beta
   (`freeze.py moved`); T-5549 compares them with published cross-border figures.
4. **China next, then the US** (her 12-13). T-6293: more countries' reach (India census 2011 B-28, South Africa NHTS
   2020 from her, artifacts/trainworld/scratch/t6293/; US only averages, don't chase nhts.ornl.gov). The US loses its
   state lines too (show her NYC before and after).
5. **Res-9 widening, probably not needed:** `--merged-solve` gave the same trips to the person in the Morocco trial (notes/T-6177.md), so add it
   to these jobs' commands instead of widening --rows. After eu-rest, Bolivia (t5571-bo-w1, 30 min) first as the small test, then: t3375-kyi, t5571-in-w1, -in-vns-w1, -bo-w1,
   -pk-w1, t5571-kh-ret + -kh-build (fold with t2107-kh), Seoul, Riyadh (fold with t3033-sa). Method:
   artifacts/trainworld/scratch/resgap/.
6. **Smaller:** T-5865 (maybe delete); T-2108 close after `admin_totals.py jobs NZ`; T-6056 (PH census on new ids);
   t4562-ankara needs its setup_sim.py copy; T-6160 Drive backup restore check. Players' place requests (below).

## Her words, still holding

- Priorities are mine ("theyre mostly just to help you keep track", 12-13).
- An airport's staff figure never rebuilds alone: it rides the area's no-cut switch or a bigger rebuild (12-13,
  DECISIONS). Old-cut rebuilds that are already queued ship with the old cut (her 12-12 OK).
- A country with no survey: inside the five surveyed countries' real range or within 40% of its nearer end; the
  range (pipeline/fit_ranges.json) "shouldn't move from where we have it now unless u confirm with me" (12-13).
- Sanity checks before data reaches the beta: T-6385, T-6386 (her 12-12 yes); saves were my pick.
- Wroclaw car times: ignore. Car speed 0.75x and population 1.25x: no. Airports and tourist spots fold into T-3270.

## From trainworld
Hand-overs from the trainworld orchestrator; delete a line once acted on.
- 12-15 01:05 (orchestrator 0), T-5059's 5 judgment calls (Greater Cairo's new cities, Al-Kharga, Lesosibirsk, Trairao; ask a-2026-12-15-3), her words: "zone pieces: i dont particularly care about these places. we should do them on next rebuild of these regions." T-5059's ask tag comes off; fold each call into that region's next rebuild.
- 12-12 10:10 (orchestrator 9), her answer on players' place requests: "yeah we can add these as build queue, none that high prio": Scranton and Wilkes-Barre (report 1797019689), Palau and Micronesia (1797045625), Sakhalin north of Poronaysk has no trips (1796725019), Chicago's real network in sandbox (1796695391).
- 12-12 09:40 (orchestrator 9), feedback sort's data bugs, yours to file or fold (evidence: artifacts/trainworld/scratch/orchestrator/feedback-sort-2026-12-12.md bugs 11-13): Shanghai and Nanjing real networks differ from the real ones (reports 1796716289, 1796717491; the Shanghai player offers an improved version); Macau's land sits mostly in Zhuhai's zone (1796956127); North Korea's Chagang province shows as Jeogang-do (Discord 1581283195847049350, 1581288029849395261; OSM has it right).

## Only a person knows
- Never run a pipeline script with --help: realms.py has none and started a real run (12-14, stopped before it wrote).
- A shell `cd` into a tree moves the app session's folder there for good; use `git -C` and full paths (12-14).
- start_hidden.ps1 clears STOP only when it starts a new runner; over a live runner the new one exits and STOP stays
  (12-13: lost 20:55-22:22). Always read the runner log's last line after a restart.
- An Astra (codex) agent's report sends no message: watch `reports.py list` while one is out. The app resumes this
  session per message with a new pipe, so queue lines often arrive relayed by the main orch (T-6435 fixes it).
- `tasks.py launch` and the agent start go in separate calls: a refused launch must stop the start (12-13).
- A pipeline data step (realgraph, realauto build, fit_board measure) is ours; workers are refused it. fit_board and
  realauto need plain `python` (no -I: they import their siblings).
- Never `git checkout` a tree's game json or served.json before landing; repoint 8800 pages with serve.py after.
- A failed queue job's one-line reason can be an old parked row's error from the plan listing; read the batch's own
  "parked" lines first.
- A json-only pipeline landing runs no pipeline tests: run the suite after one (test pins break quietly).
- Edit rebuildq.json only as UTF-8 without BOM (the world-tools scripts do).
- Persistent, don't kill: the queue runner and serve.py on 8800 (restart only with tools/ops/restart_serve.py).
- Uncommitted on purpose: `pipeline/{world_plan,borders}.json` and the files runs write in `app/src/game/`.
- A worker refused by its hook: never suggest a route around it; ask her to allow the command.
