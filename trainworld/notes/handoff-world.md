# Orchestrator handoff, trainworld world data

Orchestrator: session 73468b2d-f611-44a3-8b3d-30c4db7b0914, name world data orch 11, account 1, since 2026-12-12 11:25
Updated: 2026-12-12 11:25 (local clock, UTC-5)

Rules: docs/orchestrator-world.md (lasting habits go there, never here). Start: `/takeover trainworld world`. Live state:
`venv\Scripts\python.exe trainworld/tools/handoff.py status` (run once after any resume or takeover so queue and worker
messages reach you), `tools/rebuildq.py status`. Main orchestrator: **trainworld orchestrator 15** (since ~14:45).
Older history: git log of this file (12-11 14:26 to 12-12 15:50 is orch 14's day).

**The plan of record for the commuter cut is `notes/no-cut-plan.md`** (one page, hers; T-6298 made every other
document agree with it on 12-12). Read it before anything about the cut, commute reach, Europe or work from home.
Her 12-12 decisions are in DECISIONS.md Demand (dated 2026-12-12).

## In flight

- **Her break (12-12 ~15:35, "ok lets just wait for ecuador, then stop after that")**: once Ecuador's job ends the
  runner stops (STOP is in) and stays stopped; t6307b's landing, T-6329's dry solves (builder stopped before any solve,
  no claims; binaries built and scratch roots ready in artifacts/trainworld/scratch/t6329/, run order in its tree's
  notes/T-6263.md T0; resume it by SendMessage, agent a33fe252a6b8b2a05) and every other core user wait until she says she's back. Her later word to trainworld orchestrator 15 (15:45): core cap 10, and once Ecuador
  finishes trainworld may use its freed cores; world data stays stopped.

- **Queue runner** (restarted 14:29, cmd pid 22752 / python 34504, .cmd
  artifacts/trainworld/scratch/orchestrator/rebuildq-run-bd-1212.cmd, log data/work/rebuildq/runner-stdout.log):
  Ecuador (t4876-amt-ec) ended 16:35 "failed" only for guy's park (its other rows shipped); its record leaves the
  queue file once t4876-ec-join ships. Runner stopped for her break. world_cores set to 3 at 14:30 so T-6329 gets 3; set back to 6 when it ends.
  Guayaquil (guy) parked on drive_factor_median 2.02 (near miss; notes/T-4876-guy.md): queued t4876-ec-relax,
  -ec-gate, -ec-join after it. Then Tunisia, Argentina, Chile, Iran, Malaysia, Israel, Tasmania, Bintulu (old cut,
  her OK). If t4876-amt-ec ends failed only for guy, take its record out once ec-join ships (her 12-10 rule). Edit rebuildq.json only
  as UTF-8 without BOM (PowerShell's Set-Content broke it once, 14:30).
- **Europe (T-6263), her reaches yes 12-12 ~12:45** (NL, FR, DE 16, GB 12, IT 9). Landed: T-6327 sim (c4354dc84),
  T-6328 reach table (eecf7b47f, borders.json committed with it). **T-6329** test small (Sonnet builder t6329, tree
  t6329, started 14:32; dry solves of tyo-jp twice, lum-lu, zur-ch per notes/T-6263-plan.md T0). Then queue eu-chlu
  and eu-rest (~20 h; paste in the plan's appendix), which also wait for T-6307, T-6325, T-6292, T-6326. Her ask at
  the eu-chlu look: are the five surveyed countries' lowest-to-highest values the range for the 26 unsurveyed ones.
- **T-5960** long-trip fit rule landed 14:10 (9bba5d50d). Left: the values, with one world market pass after
  Europe's re-solve (notes/T-5960-plan.md); the two pinned Rust tests need the trainworld orchestrator's OK.
- **t6307b** (T-6307 work from home): landing refused 14:13 after the rebase:
  test_presolve_rates_failure_raises_runfault_and_drops_the_stage (work_from_home now fails first on the mocked rates
  timeout). Fixed 14:27 (report r-236ca5f5: the test's mock now times out the rates call itself; 317 pass). STOP
  written 14:45: land t6307b when Ecuador's job ends and the runner stops, then restart the runner. Changelog item waits for
  Europe's re-solve.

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
