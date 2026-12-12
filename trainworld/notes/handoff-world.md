# Orchestrator handoff, trainworld world data

Orchestrator: session 73468b2d-f611-44a3-8b3d-30c4db7b0914, name world data orch 11, account 1, since 2026-12-12 11:25
Updated: 2026-12-12 11:25 (local clock, UTC-5)

Rules: docs/orchestrator-world.md (lasting habits go there, never here). Start: `/takeover trainworld world`. Live state:
`venv\Scripts\python.exe trainworld/tools/handoff.py status` (run once after any resume or takeover so queue and worker
messages reach you), `tools/rebuildq.py status`. Main orchestrator: **trainworld orchestrator 10** (session aa8a4638).
Older history: git log of this file (12-11 14:26 to 12-12 15:50 is orch 14's day).

**The plan of record for the commuter cut is `notes/no-cut-plan.md`** (one page, hers; T-6298 made every other
document agree with it on 12-12). Read it before anything about the cut, commute reach, Europe or work from home.
Her 12-12 decisions are in DECISIONS.md Demand (dated 2026-12-12).

## In flight

- **Queue paused** (STOP written 12:10): Egypt's join ended 12:03 done; the runner exits once t4876-alm-kz
  (Kazakhstan, started 12:03) ends, then land t5960f and t6307b and restart the runner (start_hidden.ps1 on the .cmd
  below, which clears STOP).
- **Queue runner** (cmd pid 29892, artifacts/trainworld/scratch/orchestrator/rebuildq-run-bd-1212.cmd, log
  data/work/rebuildq/runner-stdout.log). Running **t4876-eg-join** (Egypt's join after ngh, qia, all were relaxed by
  setbuilt.py and re-gated). Then, already lifted with --rows widened to whole solve units (12-12 07:20, her rule:
  idle cores take whatever is ready): Kazakhstan, Tunisia, Argentina cor-ar, Chile san-cl, Ecuador, Iran, Malaysia
  kta-my, Israel, Tasmania cln, Bintulu. These ship with the old cut (her OK 12-12) and are re-solved later.
- **Europe's reaches: her yes 12-12 ~12:45** (NL, FR, DE 16 km, England 12 km, Italy 9; notes/T-5548.md L2; twfit
  mockup refreshed, artifacts/trainworld/review/twfit-2026-12-12-nocut.png). Plan done and
  checked (notes/T-6263-plan.md, -check.md): T-6327 sim (handed to trainworld orchestrator 11, 13:30), T-6328
  pipeline (after it, no join running), T-6329 test small on lum-lu and zur-ch; then queue eu-chlu and eu-rest (~20 h),
  which also wait for T-6325, T-6292, T-6326 (the hold, with a first-measure bar check). Her ask at the eu-chlu look:
  are the five surveyed countries' lowest-to-highest values the range for the 26 unsurveyed ones.
- **t5960f** (Opus, T-5960 L2, agent ad230d726d1374f00, tree t5960f, **done, ready to land**): her yes 12-12 to
  gamma 0.74 and open_area_border 0.55 with Madrid - Valencia reported unmet. The rule is in: an all-mode row anchors
  only where it gets at least 0.25 of the pull (`MIN_FADE`, about 400 km on the 300-700 km window); --check 1.000 on 23
  rows, --fit 0.74 / 0.55 again; 22 tests, ruff, gates ok; also touches market_zones.py (`Field.with_rule`). Table and
  fit.json copied to artifacts/trainworld/t5960/. **Land after t4876-eg-join ends** (market_zones.py is read by a
  join's market step): `agent-tree.mjs finish t5960f "..." --left T-5960 "<values landing with the world pass>"
  --change feature`. Land code and rule text only. **The values (market_pull.json, longhaul.json, the pinned Python and two
  Rust tests, docs/wiki values) land later, timed with one world market pass** (notes/T-5960-plan.md "Edit time and
  derived state", "Cost of the worldwide market-only pass"); the Rust tests need orchestrator 23's OK. Tables:
  artifacts/trainworld/t5960/table.md. longtrip_fit.py --check/--fit are in worker_allowlist PIPELINE_READS (her yes);
  --write stays the orchestrator's.
- **t6307b** (Sonnet, T-6307 work from home, agent a02699217d9686a0e, tree t6307b, not landed): built; Opus review
  (artifacts/trainworld/review/t6307b-review.md) FAILED on one blocker (scale_pack left gravity unscaled, so the
  --through re-merge's read_pack check refuses the pack); the builder fixed it plus three smaller items, 24 tests and
  gates pass, proved by read_pack.check on a scaled copy of real pack loi. Opus re-review PASSED 12-12 11:50
  (artifacts/trainworld/review/t6307b-rereview.md; only the bare ons.gov.uk url left, a nit). Land **only while no join runs**
  (it changes world_run.solve_staged), and **before Europe's re-solve**. The GB entry's url is the bare ons.gov.uk
  (unverified article link). Changelog item waits for Europe's re-solve.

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
- Persistent, don't kill: the queue runner (above; restart with start_hidden.ps1 on the same .cmd, which clears STOP)
  and serve.py on 8800 (restart only with tools/ops/restart_serve.py). twfit (the fit board mockup) is registered on 8800.
- Uncommitted on purpose: `pipeline/{world_plan,borders}.json` and the files runs write in `app/src/game/`
  (`local-splits`, `market-rows`, `registry`, `zone-aliases`, `zone-names`.json).
- After any resume, run handoff.py status: sessions get unloaded and miss queue messages.
- A worker refused by its hook: never suggest a route around it (a scratch driver calling the same code); the safety
  check stops that message. Ask her to allow the command instead (as with longtrip_fit.py).
