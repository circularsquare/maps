# Orchestrator handoff, trainworld world data

Orchestrator: session ff571e64-be24-4ab7-8b2f-0c3b636b9d04, name world data orch 1, account 1, since 2026-12-20 01:35
Updated: 2026-12-20 01:35

State only; rules in docs/orchestrator-world.md. Live: `handoff.py status`, `rebuildq.py status`.

**Now (12-20 06:05):** Brazil (t6996-br) STOPPED 06:00 at wave 5's gated check (exit 4, no solve): rod (Rondonopolis)
parked at jobs_per_resident 0.79. Cause (Opus helper, scratchpad rod-diag): brazil.py plan_jobs adds a municipio's
whole RAIS to any row holding one of its tracts (all Cuiaba's 360k into rod; 23 rows pile sliver jobs on edge cells).
T-7221 filed; the helper writes notes/T-7221-plan.md, then Neon plan check, Astra builds. After landing: rebuild rod +
the 23 inside T-6996, `rebuildq.py again t6996-br` (brazil.ps1 -From solve), runner restarted (it ended 06:01). Old: its runner (`rebuildq.py run`, runner lock pid 40608, log scratch/orchestrator/rq-run-br3.log) lives in orch 0's
tab: if `rebuildq.py status` shows "runner: not running" while t6996-br waits, restart it from here through
start_hidden.ps1 with `--why`. At its end: fit (expect held, between -46%; approve if near scratch 1.25/0.166/1.38, though trips should land
higher since everyday outings now take the 0.4 floor mid-run), close T-6996 and T-3747, delete pre-T6996, run
`everyday_rates.py` over every BR row and Korea's 24 packs (T-7217), `start_difficulty.py --fresh`, c853 add Brazil.
Then Canada (T-6995: t1375-ca-replan first, then its rebuild with t5059-ca-* and t4876-tor-ca folded in), and set up
Indonesia (207 zones still with the cut, reach 5; no task yet). Done 12-19: India, US, Pakistan, Saudi Arabia, Haiti.
Open tasks of mine from 12-19: T-6814 (US code clean-up), T-7111 and T-7178 (no-cut docs), T-7158 (closed or private
attractions drop), T-7201 (natural landmarks), T-7217 (rest: patch packs, outlier check). The t4722-spikes and
t4722-outlines jobs name closed T-4722: decide whether the 115 spiky outlines still need recutting.

## Next (12-18 00:45, times local)

1. **Levant (T-6853) DONE, archived 7c731da43** (23 zones, approved 12-18 at 5 km, freeze 20261218-093247). Leaderboard
   tables: first deploy refused (merged-away ids dropped); T-6985 landed 201f278ae, tables recommitted af1805b in
   shonei-server (Go test ok), orch 9 deploys and pushes (her yes 12-18). Levant docs done (7c731da43). TR, IQ, IL, PS, SA re-measure on their new market files (fit board) when next measured.
2. **Core cap** back to 14 (08:32), after her night-only 16.
3. **Attractions (T-6922) DONE, archived 678123288**: 31,799 -> 50,805 rows (Wikidata 13,302 -> 34,017, OSM 18,497
   -> 16,788), visits 11.2B -> 16.6B a year, SEEN 1.08 (her 12-18: "attractions floor of 5: sounds fine. triple places
   seems fine"). Changelog c793. Follow-ups filed: T-6986 (closed places + check() back to master's line, carried
   done-when 3), T-6987 (Bangkok temples' classes).
4b. **No-cut conversions of countries with held fixes**: status table notes/no-cut-plan.md "Countries with held fixes"; one task per country T-6988..T-6997 (UA, KH,
   TH/MM, TR, IN, PK, SA, CA, BR, HT); held jobs now hold `--until` their country task. Done 12-18: all
   ten measured with cut on the fit board; reaches proposed for all (table; findings in scratch/nocut-reach-a and -b;
   Canada's 2016 flows from her download: stage 2 at 15 km on the Montreal-Ottawa-Quebec set). Ukraine DONE 12-18
   (between 1.73 -> 1.19, approved 796a5269b; docs T-7010). Cambodia solved and shipped 12-18
   (one job, t5571-kh-build; T-2107 closed): between 5.50 -> 4.94 against census about 0.8, flows mostly phn out to
   Samraong Tong, S'ang, Bati. She accepted it ("prob fine to just keep going"); T-6989 closed; T-7040 done (commute length, not phn's zone).
   T-7041 LANDED f959e7cca (her yes, half share, rural by WB rural share): borders.json vulnerable_at_home has TR,
   MM; India to be listed at its solve. Thailand DONE (3.24). Turkey DONE 21:34 (approved, freeze
   20261218-213453: trips 2.55 -> 2.44, far 0.156 -> 0.123, between 1.89 -> 0.77; T-6991, T-4562 closed; docs
   T-7073). Myanmar DONE 22:45 (approved, freeze 20261218-224530: trips 2.21 -> 2.00, far 0.160 -> 0.119, between
   3.00 -> 1.57; T-6990 closed; TH, MM, KH docs T-7074). Backups of approved runs deleted 21:39. Queue idle, runner
   ended. **India DONE 12-19 08:28** (t6992-in, one job for its 12 held fixes; freeze 20261219-082641): trips 2.47 ->
   2.25, far 0.190 -> 0.148, between 5.79 -> 2.93, all 21 units settled (Maharashtra too), fit not held, accepted.
   T-6992, T-6054 closed; T-5571 left with Pakistan's waves; docs T-7111; pre-T6992 deleted (53 GB free).
   **Pakistan DONE 12-19 15:10** (t6993-pk; freeze 20261219-150940, approved 15:11 freeze 20261219-151126): trips
   2.47 -> 2.33, far 0.150 -> 0.122, between 4.20 -> 2.28, as its scratch. Its World Bank rural share was cached from
   the bulk CSV (the API 502s for PK). T-6993, T-6055, T-5571 closed; docs T-7178; pre-T6993 deleted. The world gate
   broke 11:19 on a check fault (T-7154, fixed 13:00). **Saudi Arabia DONE 17:39** (t6994-sa, freeze 20261219-173800): trips 2.82 ->
   2.86, far 0.187 -> 0.174, between 1.41 -> 1.34, unheld; T-6994 closed, docs folded into T-7178, pre-T6994 deleted. **Haiti DONE 18:55** (t6997-ht, freeze 20261219-185414; approved
   20261219-185611): trips 2.45 -> 2.22, far 0.159 -> 0.126, between 3.84 -> 1.87, La Gonave (ase) joined; T-6997
   closed, docs folded into T-7178, pre-T6997 deleted, register row updated. T-3754's checks: stale 0, build_inputs
   0 flags, zone_origins clean for ase; start difficulty measured again (a70a1a91e: 31 starts change label); T-3754 closed. **Brazil stopped 12-20 00:59** at wave 1 for trainworld's P1 T-7209, which landed ca21934d6; resumed 01:03;
   wave 1 built and gated (sudeste, 62 rows) but the kit's gated.py skipped hand-built rows (sao "missing"): fixed
   d389316e4; need_gb 12 -> 8 (pre backup already made; 51 GB free); resumed again (runner bycbct92c, log
   scratch/orchestrator/rq-run-br3.log), waiting for cores. **Brazil QUEUED ~20:10** (t6996-br, scratch/t6996prep; BR 5 and BR
   0.5 in borders.json 2fdf76aa2; t3747-br dropped, its RAIS rows ride along, so close T-3747 with T-6996; 5 build
   waves by region then one solve, est 11 h, need 12 GB; runner b7s08j57w, log scratch/orchestrator/rq-run-br.log).
   Scratch: 1.39/0.230/2.56 -> 1.25/0.166/1.38, expect held (between -46%); trips 7% above the 1.16 bar. Brazil's
   low trips are its own everyday rate (Sao Paulo OD 2017, 0.207 outings a resident a weekday against the 0.832
   median): her 12-19 "floor everything at 0.4 and ceiling at 1.2" landed cab458301 (everyday_rates.BAND), mid-run: the job runs
   pipeline/ live, so later rows take 0.4. After the job: `everyday_rates.py` over every BR row (wave 1 may hold 0.207)
   and Korea's 24 packs, then T-7217's check of other factors. Its five units settle only on T-7110's solver (old: nordeste 5.8% at 100). Then CA; Indonesia
   (207 zones, still with the cut, reach 5) has no task in the held-fixes table yet.
   No-cut changelog item c853 lists every country shipped so far (Pakistan added); widen as more ship.
   **T-7110 verdict sent 12-19 ~13:30: land** (scratch/t7110check results.json): never slower to 0.5%, Japan 110 ->
   72 steps, Maharashtra 57 -> 50 on today's inputs (the 90 was older inputs), per-pack commuters within 9e-5; pairs
   up to 3.4% (Japan). LANDED a874ae3b0 (trainworld orch 14); each country's next solve takes it (SA's job froze sim before it; HT's will have it).
4. **US (T-6814).** 12-19: NYC riders check done by trainworld (review/riders-20261218-224530-nyc.md): rail 12.01M ->
   11.90M (-0.9%, freeze to freeze), PATH +10-32%, NJCL +21%, NEC +7.9% (state-line factor gone, as expected);
   Her answer 12-19 (via trainworld orch 4): "yes NYC rebuild with no cut is ifne though im confused why we didnt have the rest of us rebuilt with it", so NYC ships in 0.5.0.4. Nine metros built, gated, registered (fix 54684467a). Job 2 QUEUED 12-19 08:35 on her "did we do the US
   rebuild? if not, why not" (t6814-us-solve, job file scratch/orchestrator/t6814-us-solve-job.json; dry run gave the
   plan's 10 units, northeast now named hfd-us-northeast); DONE 11:02 (freeze 20261219-110022, 10 units passed): trips 3.152 -> 3.160, far 0.234 -> 0.219,
   between 4.21 -> 3.64 (NHTS 3.13/0.262, ACS 3.31), unheld, accepted. After-checks PASS (scratchpad t6814after): all 237
   headers at 25/1/no flat/1, rebuilt_for on the ten (world_plan.json); airports moved onto terminals (jobs within 3 km
   JFK +6%, IAD +26%, PHL -1%: pulled in from beyond 3 km, totals equal, accepted as the intended move); nine medical
   audits name relations; OSM water with piers on all ten. hospital_beds.py pool NOT run yet (writes
   pipeline/hospital_beds.json): run it after Pakistan's job. T-6814 left as its clean-up (tasks.py left). NYC riders
   check (trainworld, review/riders-20261219-110022.md): rail 11.90M -> 11.87M (-0.3%), nothing over 2%; pre-T6814
   deleted. Gate fix is T-7154, owned by trainworld orch 12 (session a7da1cf4). Told trainworld orch 10 (NYC figure
   diffs; riders check on her NYC save asked). Left after the checks: plan's Deletes (code, docs) as a builder,
   pre-T6814 delete, close T-6814; T-1933, T-203, T-3568 notes. c853 widened to the US. A China pair check (bei-gua,
   sha-gua before/after) runs read-only in a helper (scratchpad cnpairs) for her question. Tell trainworld orch when done. NYC real-save check to her
   before any publish.
5. **T-6950 landed** 8bfbe9cd3 (01:42; Neon review: land). Old kit scratch/t6853kit removed.
6. **Overpass** down all day (23:50 still). Light check, now by hand at wakeups (orch 18's hourly one stopped): artifacts/trainworld/scratch/orchestrator/overpass_ping.py.
   Her "ok can raise to 9, set back to 7 once overpass is back": launches pass `--her-ok "<those words>"`.
   T-6921 (P3): ferries and campus off Overpass, plus a free-slot wait for realnet (her "rate limit ourselves").
7. **T-6730 per-border factors.** L2 T-6846 visitors: read scratch/t6846/visitors-dry.log, then a fresh builder
   fills the hand list (brief notes/T-6846.md); see notes/T-6730.md for L3/L4.
7b. **Attractions T-7070 LANDED d582d2f05** (with T-6986; both archived): country tourist pools, the two mosques at
   half the prayer counts and spared, 617 gone places out, AREA_MAX 21 (Rome's box 169M -> 54M), icon column.
   Read 12-19 on 8800 9943e350e: attractions 1-3% of city trips (Rome 3.0%, Mecca 11.6%; scratch/attrpanel); her
   10% is the city panel's purpose bar, a share of boardings on her lines: Rome 11% on her Friday save (was 25%).
   AREA_MAX stays 21. T-7076
   (attractions halve every 5 km) landed 2acbc500a by trainworld; its NYC figure check owed (US packs offline).
   Trainworld orch 22 messages me when 8800 is up (about 23:45). India prep: Opus helper (scratch/t6992prep).
   T-7077 (P3, after T-6846): far visitors to remote attractions. T-7078 (long trips start 30/35/20/10/5, sim)
   handed to trainworld orch 0. Long trips measured 12-19 (scratch/attrpanel): median 100-150 km about 2.1 h, 43%
   over 3 h; over-1,000 km bands look high (Tokyo 665k a day, Istanbul 403k): told her, no task yet. T-7075 (P3, after T-6846):
   tourists from hotels.
8. **Demand docs (T-6852, T-6870)** when slots allow. Plan ahead: the rest of East and Southeast Asia, Brazil 5.
- **Landed 12-17 evening:** T-6920 (extracts, not Overpass), T-6853 stages (nearest split 284d6e1a6, runbook),
  T-6922 code e1aab8bff, T-6927 zone size from land e349e57fb (new countries only; DECISIONS), US name fix.
- **Filed:** T-6923 (P3, stuck-browser check fails on master), T-6929 (P3, landing lock only for jobs using the
  landed files), T-6950. T-6928 closed declined (her: small shape moves fine).
- **Open with her:** flagship-park pull (parks with 5+ sitelinks draw tourist trips: offered to plan it, an ack);
  retry-limit change for review-fix relaunches (asked, unanswered).
- **Queue:** the rest held until their country's no-cut task.
- **Trees mine:** t6846, t6732 kept. Not mine: t5900, t6366, t6305, t6431, t6438.
- **Uncommitted on purpose:** `pipeline/world_plan.json`, files runs write in `app/src/game/` (see item 1).
- **Standbys:** A used 00:42 (became world data orch 0); B local_c337b49b; A's replacement local_271292cf (started 12-18 on her yes).

## From trainworld

Hand-overs from the trainworld orchestrator; delete a line once acted on.
- 12-18 18:20 (orchestrator 17): every built dist (master and trees) logs a 404 for city pack "nig" at load (bench2,
  artifacts/trainworld/scratch/bmaster/b2/runs). A pack listed but not shipped? Yours if it is in the freeze or registry.
- 12-15 01:05 (orchestrator 0), T-5059's 5 calls (Greater Cairo's new cities, Al-Kharga, Lesosibirsk, Trairao; ask
  a-2026-12-15-3), her words: "zone pieces: i dont particularly care about these places. we should do them on next
  rebuild of these regions." Fold each call into that region's next rebuild.
- 12-12 10:10 (orchestrator 9), players' place requests, her "yeah we can add these as build queue, none that high
  prio": Scranton and Wilkes-Barre (1797019689), Palau and Micronesia (1797045625), Sakhalin north of Poronaysk
  (1796725019), Chicago's real network in sandbox (1796695391).
- 12-12 09:40 (orchestrator 9), data bugs (artifacts/trainworld/scratch/orchestrator/feedback-sort-2026-12-12.md 11-13):
  Shanghai and Nanjing real networks differ (1796716289, 1796717491); Macau's land mostly in Zhuhai's zone (1796956127,
  China's after-check); North Korea's Chagang shows as Jeogang-do (Discord 1581283195847049350).
