# Orchestrator handoff, trainworld world data

Orchestrator: session 73468b2d-f611-44a3-8b3d-30c4db7b0914, name world data orch 11, account 1, since 2026-12-12 11:25
Updated: 2026-12-13 (after T-6326's third review)

Rules: docs/orchestrator-world.md (lasting habits go there, never here). Start: `/takeover trainworld world`. Live state:
`venv\Scripts\python.exe trainworld/tools/handoff.py status` (run once after any resume or takeover so queue and worker
messages reach you), `tools/rebuildq.py status`. Main orchestrator: **trainworld orchestrator 15** (since ~14:45).
Older history: git log of this file (12-11 14:26 to 12-12 15:50 is orch 14's day).

**The plan of record for the commuter cut is `notes/no-cut-plan.md`** (one page, hers; T-6298 made every other
document agree with it on 12-12). Read it before anything about the cut, commute reach, Europe or work from home.
Her 12-12 decisions are in DECISIONS.md Demand (dated 2026-12-12).

## In flight

- **Her 12-13 ~01:00 calls:** priorities are mine ("you can do whtaever you want with priorities. theyre mostly just
  to help you keep track"): T-5933, T-5549, T-5865, T-6293 moved to P2, T-6326 stays P1. Players' demand requests:
  airports and tourist spots folded into T-3270 ("airport: yeah fold"); Wroclaw car times ignored ("i dont think this
  is likely to be real.... lets ignore it"); car speed 0.75x and population 1.25x: no. Long trips (T-5960) and
  Luxembourg (Europe's re-solve) were already covered.

- **Her overnight plan (12-12 ~19:50, told her):** queue runs Ecuador then the 8 airport rebuilds; code chain
  T-6325 -> T-6292 -> T-6326 on Astra, each landed in turn; then paste eu-chlu (after the airport jobs), which ends
  'fit held' for her look at Switzerland and Luxembourg in the morning. Light helper for T-6293 (India, South Africa)
  if cores are free. Check the BA licence (Germany's census) before any publish.
- **Sanity checks before data reaches the beta (her 12-12 ~23:50: "gap 1: yes", "gap 2: ... would also be good to
  have for europe", "idk which save to use"; "twfit seems okay"):** filed T-6385 (each freeze lists zones that moved
  over 20% against the last publish) and T-6386 (real world network starts of the rebuilt European cities plus her
  Tallinn save, run on the last published freeze and the new one). Saves were my pick. Plans written 12-13 ~00:30
  (notes/T-6385-plan.md: deploy records the uploaded prefix in the freeze's manifest, then each freeze compares with
  the published one, 2 landings ~45+75 min; notes/T-6386-plan.md: perf_bench's runner on two builds of one tree, one
  per freeze, ber/lon/mad/par plus her Tallinn day-118 (copied to artifacts/trainworld/scratch/t6386/fetched/),
  2 landings ~40+70 min). Neon check: both VERDICT simplest, fixes folded in (6578b8d9b). On 12-14 (tooling freeze
  over): launch T-6385 L1 on Astra, then T-6386 L1, then each L2 (T-6385 L2 after T-6326, same functions). **v0.5.0.1 beta (12-13, build 11098d8e5, R2 prefix
  2026-12-13) shipped freeze 20261212-230124**, kept at my ask: clear it (`freeze.py keep 20261212-230124 --off`) only
  once T-6385 L1 records published freezes in their manifests.
- **Queue held 20:55 to ~21:50 for orchestrator 19's 0.5.0.1 benchmarks**, then restarted (cmd pid 37524 / python
  37884). Ecuador shipped 23:02 with Guayaquil (freeze 20261212-230124); t4876-amt-ec and t4876-asy-eg failed records
  taken out (1de3d3be2). Airport rebuilds next. Tunisia (t4876-tun-tn, 23:03): xan (Ben Gardane) parked on
  water_points_in_water 0.92, the dry point a 1 ha water=basin at the El Borma oilfield: queued t4876-tn-relax,
  -tn-gate, -tn-join after it (scratchpad add_relax_jobs.py does the three for any parked row); take tun-tn's failed
  record out once tn-join ships. t4876-ec-gate's third try ran first (the second was stopped by the hold; its "park location coverage"
  message was an old parked row's, lel). Freeze 20261212-140543 is kept as "v0.5.0.1" (19's publish, now held on an
  Osaka load stall): leave its keep mark alone.
- **T-6325 census targets raw** landed 20:57 (6537101be), closed; downloads copied to data/raw/census.
- **T-6292 the fit board** landed 22:12 (b69c5d42d), closed; twfit on 8800 now serves trainworld/tools/fitboard (the
  mockup is retired, old scratch targets deleted). France's candidate commuters x1.40 and Italy's x2.01 show as off.
- **T-6434** (Chengdu real-network line 7 ring, P1, from orch 18): code landed 22:10 (b730bce21, left open), waits
  for **T-6451** (orch 21's: realsave lays no turnbacks, so any real pack rebuilt since the 12-06/12-08 routing changes
  loads with 0 lines running; shipped 11-29 packs are fine). After T-6451: rerun
  artifacts/trainworld/scratch/orchestrator/t6434-data.cmd (now from the main tree; drop --nori), the plan's steps 4-6
  (notes/T-6434-plan.md and -check.md; a builder may do 5-6, scratch t6434), back up chg.save to data/work/pre-T6434/,
  REALNET_OUT=<out> realauto.py ship chg, changelog fix item (plan text), tasks.py done.
  T-6451 (main orch's, Neon tree t6451; main is now local_8eab1075, was "trainworld A") needs two Chengdu builds
  from me when the main orch sends the exe path:
  `artifacts\trainworld\scratch\orchestrator\t6451-chg.cmd a <exe>` (expect 0 of 23 running, each NoWayBack), later
  `... b <exe>` (pass: at least 22 running, nothing mended, no legacy ends). Run it hidden via start_hidden.ps1; read
  the first "== realsave" section of t6451/<a|b>/auto_chg.log.
- **T-6326 the hold** landed 12-13 ~10:05 (752b0e14f) after four Opus reviews (last PASS,
  artifacts/trainworld/review/t6326-review4.md; two low residuals named there, accepted). A held run exits 0.
- **Europe queued (b60a5d71e):** eu-chlu and eu-rest at the top; 11 airport jobs and Erding go --no-join after eu-chlu;
  dry jobs and t4876-psh-xk dropped; 23 Chinese holds reworded. Her 12-13: an airport's staff never rebuilds alone (it
  rides the area's no-cut switch or a bigger rebuild); Tasmania, Semporna, Be'er Sheva, Bintulu dropped (841af1dd8).
  Runner restarted ~10:20; **eu-chlu running** (ends 'fit held'; then tell her it is ready to look at, with her
  question: are the five surveyed countries' lowest-to-highest values the range for the 26 unsurveyed ones).
  **Her standing OK, 12-13 ~13:05 until ~12-14 09:00:** "i'd like to not manually approve each country with no cut so
  for the next 20 hours or so just go ahead unless something looks clearly wrong AND it needs my input to help
  resolve it." So run fit_board.py yes <cc> for a held country myself, unless it is clearly wrong and needs her.
  Runner restarted 13:05 after both yeses. 18:15 the 15 GB OSM cap refused Oslo and Prague; paused, freed 8.5 GB by
  hand (Japan's unused regional extracts, Sweden, Italy nord-est/ovest, Greece: gated rows, eu-rest reads no OSM;
  scratchpad drop_osm.py), `again` both, runner restarted ~18:40. If the cap refuses again before eu-rest, free the
  gated rows' extracts the same way (T-6436 makes the sweep do it). Oslo, Prague gated. 20:46 Geofabrik stopped
  answering (t4876-buc-ro refused: size unknown): STOP written, a 5-minute HEAD check runs (scratchpad
  geofabrik_up.ps1); back 20:55, Bucharest requeued and the runner restarted.
  eu-chlu ended 'fit held' 11:29; **her yes on CH and LU 12-13 ~12:55** ("they look o to ship to me"), fit_board yes
  run for both. Her range rule and China before the US are in DECISIONS.md. **T-6425** (the range check,
  pipeline/fit_ranges.json) landed 14:33 (c813f0b86); fit_board.held() is empty.
  All 31 European countries have first fit records (f19815dfe, 62404ed0d); T-6415 (never-joined islands count 0
  commuters) landed and closed.
- **Germany's reach**: 12 km landed (T-6360, a35b56082): 1.02x the full BA count. T-6307 (work from home) landed
  20:00 (63afd5480) with the DE pin fix.
- **Queue runner** (restarted 19:54 via start_hidden.ps1, cmd pid 25032 / python 36676, .cmd
  artifacts/trainworld/scratch/orchestrator/rebuildq-run-bd-1212.cmd, log data/work/rebuildq/runner-stdout.log),
  world_cores 6. t4876-ec-relax done 19:55. -ec-gate failed 20:35: guy's browser check timed out opening a new game
  (240 s twice) on a loaded machine (rates test build 687 s, register 677 s; passed in 37 s at 14:29, Macau control
  passed); `again` 20:36, no relax. If it times out again on a quiet machine, look at the gate's Vite before relaxing.
  Then -ec-join (take t4876-amt-ec's failed record out once
  ec-join ships, her 12-10 rule), then Tunisia, Argentina, Chile, Iran, Malaysia, Israel, Tasmania, Bintulu (old cut,
  her OK). Edit rebuildq.json only as UTF-8 without BOM (PowerShell's Set-Content broke it once, 14:30).
- **Europe (T-6263), her reaches yes 12-12 ~12:45** (NL, FR, DE 16, GB 12, IT 9). Landed: T-6327 sim (c4354dc84),
  T-6328 reach table (eecf7b47f, borders.json committed with it). **T-6329** test small (Sonnet builder t6329, tree
  t6329, started 14:32; dry solves of tyo-jp twice, lum-lu, zur-ch per notes/T-6263-plan.md T0). Then queue eu-chlu
  and eu-rest (~20 h; paste in the plan's appendix), which also wait for T-6307, T-6325, T-6292, T-6326. Her ask at
  the eu-chlu look: are the five surveyed countries' lowest-to-highest values the range for the 26 unsurveyed ones.
- **T-5960** long-trip fit rule landed 14:10 (9bba5d50d). Left: the values, with one world market pass after
  Europe's re-solve (notes/T-5960-plan.md); the two pinned Rust tests need the trainworld orchestrator's OK.
- **T-6307's changelog item** waits for Europe's re-solve.

## Next

1. **Europe (T-6263):** when t5548nc lands, put each surveyed country's no-cut numbers to her (fit board), for her yes
   on the reaches (16 km unless the no-cut runs say otherwise; Italy 9 km from its census, about 1.9x its census
   between zones left in, marked). Then the settings change: Europe's countries switched one by one (admin1_default
   1.0 each, as Japan), their reaches (kernel::flat_near_km: no flat end; sim/ is the main orch's), 0.07 open borders.
   Rewrite T-5548-europe-plan.md's queue paste for `--merged-solve` before any paste (it still describes whole-unit
   rebuilds); 13 held queue jobs cite "T-5548's values commit", now per-country switches. Then the re-solve
   (Switzerland and Luxembourg first), then T-5549's check against published cross-border counts.
2. **Fit board (T-6292):** Neon check 11:55 PASS WITH FIXES (notes/T-6292-check.md: raw census pairs plus
   counts_home_workers read once, measure once before the freeze, her 40% hold wording, tiling and test gaps). Plan
   revised (12:55) and split: T-6325 census targets raw (after T-6307, Opus ~70 min), T-6292 the board (after
   T-6325, Sonnet ~90), T-6326 the hold (after T-6292, Opus ~75, before Europe's re-solve ships). Neon re-check
   running; on "VERDICT: simplest" launch T-6325 once T-6307 lands (code: Astra per Current settings). Her 12-12: the three numbers are right (trips a person a day, share over 10 km, commuters to
   another zone per 100 people), trips over 100 km added once trips abroad are counted apart; an ordinary rebuild is
   held only when a number newly lands more than 40% off. Build per notes/T-6292-plan.md (40% band), with a
   `counts_home_workers` flag per census target (Italy 2011 and England 2011 count only travellers; T-6307's plan).
3. **More countries' reach (T-6293):** India census 2011 B-28 (workers by distance to work, good) and South Africa NHTS
   2020 (PDF from her, artifacts/trainworld/scratch/t6293/fetched/other/za/) into survey rows, then measure. US: only
   averages (2022 NHTS summary); nhts.ornl.gov doesn't answer and she doesn't expect it to ("unfortunate"): don't
   chase it. Sources: artifacts/trainworld/scratch/t6293/sources.md.
4. **Rest of the world**, country by country, each looked at with no cut before it ships (her 12-12 rule); the US
   with its state lines removed (NYC figures will move: show her NYC before and after). Continuous-city list and
   near-line fade stay until the last country with a cut switches (orch 14's call, in no-cut-plan.md).
5. **Res-9 widening (daytime planning):** t2869-jak (png before tak), t3375-kyi, t5571-in-w1, -in-vns-w1, -bo-w1,
   -pk-w1, t5571-kh-ret + -kh-build (fold with t2107-kh), Seoul (hand pack, join --reseam like Japan), Riyadh (fold
   with the t3033-sa waves). Method: artifacts/trainworld/scratch/resgap/ (resgap.py); scratchpad widen.py of orch 14
   did the same for the airport jobs.
6. **Smaller, open:** T-5865 (far_km tests for a solver option nothing uses now: maybe delete); T-2108 close after
   `admin_totals.py jobs NZ`; T-6056 (PH census on new ids); t4562-ankara needs its setup_sim.py copy; T-6033 later;
   Drive backup (T-6160): check the first upload ended, then the restore check.
7. **Standbys:** two `standby: world data` sessions started 12-12 12:50 (local_bbe3a390, local_400d2207).

## Done today (12-12), for reference
Bangladesh (141 rows, freeze 20261212-044218), Peru (26 rows, freeze 20261212-071314, changelog c564), Okinawa with
Naha airport (T-6245, c556), freeze keep mark (T-6255), Europe E2/E3 (notes/T-5548.md L), Italy diagnosis (T-6294,
notes/T-6294.md), fit board design and mockup (T-6292), consistency pass (T-6298), work-from-home plan (T-6307),
T-5960 L1 pair rows. Closed: T-6050, T-1193, T-765, T-6298.

## From trainworld
Hand-overs from the trainworld orchestrator; delete a line once acted on.
- 12-12 10:10 (orchestrator 9), her answer on players' place requests: "yeah we can add these as build queue, none that high prio": Scranton and Wilkes-Barre (report 1797019689), Palau and Micronesia (1797045625), Sakhalin north of Poronaysk has no trips (1796725019), Chicago's real network in sandbox (1796695391).
- 12-12 09:40 (orchestrator 9), feedback sort's data bugs, yours to file or fold (evidence: artifacts/trainworld/scratch/orchestrator/feedback-sort-2026-12-12.md bugs 11-13): Shanghai and Nanjing real networks differ from the real ones (reports 1796716289, 1796717491; the Shanghai player offers an improved version); Macau's land sits mostly in Zhuhai's zone (1796956127); North Korea's Chagang province shows as Jeogang-do (Discord 1581283195847049350, 1581288029849395261; OSM has it right). Also the players' demand-number requests (same file, "For Anita to decide", Demand numbers line: long trips low, airports and tourist spots low, Luxembourg cross-border, Wroclaw car times, car speed and population) are yours to put to her; long trips and Luxembourg are now covered by T-5960 and the Europe re-solve.

## Only a person knows
- start_hidden.ps1 clears rebuildq's STOP only when it starts a new runner; if the old runner is still alive (finishing
  a job), the new one exits and STOP stays. After any restart, read data/work/rebuildq/runner-stdout.log's last line,
  and delete STOP by hand if it says "waits: STOP file" (12-13: lost 20:55-22:22).
- An Astra (codex) agent's report sends no message: it only lands in `reports.py list`. While one is out, run that
  list on every queue message (12-13: t6326's fix report sat unread until morning). After this session is resumed,
  run `handoff.py status` once so the board records its inbox again (12-13: t6425's report went to the main orch).
- Never `git checkout` a tree's game json (registry, market-rows) or served.json to tidy it before landing: the tree's
  copies are the main tree's, and finish then warns they "land with the work" (12-12 t6292: harmless, nothing landed).
  A tree's served.json change for a page lands badly against the main tree's dirty served.json: repoint with
  `serve.py remove/add` in the main tree after the landing.
- A failed queue job's one-line reason is the log's first error-looking line, which can be an old parked row's error
  from the plan listing at the run's end (12-12: lel's park coverage shown for guy's stopped gate). Read the batch's
  own "STOPPED"/"parked" lines before acting.
- A landing that changes only `pipeline/*.json` (T-6360's borders.json, 12-12) runs no pipeline tests, so a test pin
  on the old value breaks master quietly (test_crossunit_borders pinned DE 16; fixed in t6307b). After a json-only
  pipeline landing, run the pipeline suite or brief the worker to update pins.
- Persistent, don't kill: the queue runner (above; restart with start_hidden.ps1 on the same .cmd, which clears STOP)
  and serve.py on 8800 (restart only with tools/ops/restart_serve.py). twfit (the fit board mockup) is registered on 8800.
- Uncommitted on purpose: `pipeline/{world_plan,borders}.json` and the files runs write in `app/src/game/`
  (`local-splits`, `market-rows`, `registry`, `zone-aliases`, `zone-names`.json).
- After any resume, run handoff.py status: sessions get unloaded and miss queue messages.
- A worker refused by its hook: never suggest a route around it (a scratch driver calling the same code); the safety
  check stops that message. Ask her to allow the command instead (as with longtrip_fit.py).
