# Orchestrator handoff, trainworld world data

Orchestrator: session c49c722f-6e41-4934-88c1-fc9d0ef8eba6, name world data orch 0, account 1, since 2026-12-18 00:42
Updated: 2026-12-19 08:45

State only; rules in docs/orchestrator-world.md. Live: `handoff.py status`, `rebuildq.py status`.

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
   **Pakistan (T-6993) PREPARED 12-19** (helper a373374a5d99b0434): job scratch/t6993prep/t6993-pk-job.json (id
   t6993-pk, kit pakistan.ps1/.cmd), replaces t3033-pk-w1/w2, t4366-mwh-plan, t5571-pk-w1/w2 (drop first); waves
   fai,txl,mwh / sdy,isl / mcf, then solve kar-pk (one unit) and freeze; about 3 h. Scratch fit 2.47/0.150/4.20 ->
   2.33/0.122/2.30 (expect held: between -45%). Settled 141 steps. QUEUED 11:15: the World Bank API still 502s
   for PK, so the cache was written from its bulk CSV (India's values match the API's exactly; PK rural 60.5%, 2025);
   PK 5 and PK 0.5 in borders.json (18f12ff43); five held jobs dropped; runner bvwmjk4s0 (log
   scratch/orchestrator/rq-run-pk.log). STOPPED 11:19 at wave 1's gate: the browser check's "Gate test" addLine
   returns LinePath on every row and on shipped mcu (app or check at fault; a landing between 05:16 and 11:05,
   likely T-7062/T-6972/T-7101/T-7102). Fixed by T-7154 (a check fault, not the app); rerun `-From
   build` (job cmd set) passed wave 1's gate 13:07, told trainworld orch 12. Running waves 2-3 and the solve. After: close T-6055, T-5571's last part. Then SA, BR, HT, CA.
   No-cut changelog item c853 added after 0.5.0.4 went live (12-19 ~09:40); widen its country list as more ship (US next).
   **T-7110 real-unit checks are mine** (trainworld orch 4 lands on my verdict, keeps tree t7110; no rush, after the
   US solve): resume the India-prep helper (a373374a5d99b0434; it knows scratch/t6992prep/mumstage.py) on t7110's
   build against the done-when at the top of notes/T-7110-plan.md. Its agent ended "left" (r-2ddd1e80): demand suite unrun.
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
