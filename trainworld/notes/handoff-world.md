# Orchestrator handoff, trainworld world data

Orchestrator: session 4c7d0b7f-b84c-4731-8f41-a333d3d2b2cf, name world data orch 8, account 1, since 2026-12-20 08:55
Updated: 2026-12-21 00:55

State only; rules in docs/orchestrator-world.md. Live: `handoff.py status`, `rebuildq.py status`.

**Canada HELD (12-21 00:30): do not queue t6995-ca until she has looked at the current plan on the map**
(http://localhost:8800/zonediff/, Canada). Her rules of 11-30 (DECISIONS: "dont want to start rebuilding / rearranging
zones without me eyeballing the changes"; a modest improvement keeps today's zones), and 12-20 again: "we should maybe
be a bit more cautious about these region redraws. they might annoy some people". What she saw 11-30 was an older plan,
and her note on it (Marathon into Thunder Bay, notes/T-5056.md) is NOT in the current one: kcf runs Kenora to Marathon
round a 3-unit Thunder Bay (tde). The fix is written (t6995prep/kit/CAN-thunderbay.json, 16 units kcf to tde) but NOT in
canada.ps1's $EditSrc yet. Map drawn at /zonediff/#ca1221. Asked her 12-21 00:15: a small version (today's zones, no cut,
only Abbotsford+Chilliwack, Whistler, Okotoks, Parkland, Marathon; my pick, about 3 h) or the full redraw. Her answer decides
which kit is made; the small one needs its own plan edit and kit.

**Overnight (12-21 01:00):** her words: main orch takes priority on cores, "but yeah if theyre low we can totally start stuff".
Queued under T-5548, solve-only on today's zones: t5548-fit-before, then t5548-ve, -eg, -vn (4 cores each, 5 km, farm share
0.5). The runner starts nothing while any core claim waits; pause for landings as usual. After each: fit result, changelog,
no-cut-plan.md. Builder t926 (T-926, Sonnet, tree t926) deletes the no-car layer's code; its landing waits for no job running.
**No code edits by this role** (her 12-21, again: "u shouldnt be making code edits"): scripts, kits and hooks go to a worker. The
guard misses this role (T-7327). canada.ps1's backup steps were edited by orch 8 12-20: the worker who finishes Canada's kit reviews them.

**Now (12-20 23:50):** orch 8 holds world data since 08:55. The Windows watchdog task is off (her 12-20, handover.md
"Watchdog"). Main orchestrator is trainworld orch 0 (local_fb382839). Nothing queued or running in the world queue
(runner ended 19:12, "nothing left to start"). Her 12-20 rule: main landings wait on world data at most ~30 min; on
"pause for T-x" from the main orchestrator, follow docs/orchestrator-world.md "Pausing for a landing".

1. **Shipped 12-20:** Brazil (T-6996, T-3747; freeze 20261220-171308: between 2.56 -> 1.20) and Indonesia (T-7235;
   freeze 20261220-190851: trips 2.69 -> 2.50, far 0.142 -> 0.137, between 3.24 -> 2.29, under Sakernas 2.7), both
   fit-accepted, backups deleted, c853 and T-7178 name them. Korea's 24 packs patched to 0.4 everyday outings
   (T-7217; fit accepted, trips 1.86 -> 1.98), start difficulty measured again, freeze 20261220-192931 synced
   b22ada6a2. T-7217 left with only its outlier check. Pushed 19:46.
2. **Canada (T-6995)**: both blockers landed: T-7281 (replan crash, d3a769578) and T-7282 (d1b5cefd1: `world_plan.py
   refill` + the state's GB_CACHE stamp; the Cardston strip and whole lakes in one unit came from the 12-08 gap fill in
   state.pkl). Live refill DONE 21:06 (8,874 units; backup data/work/pre-refill/state.None.pkl, 920 MB: delete once
   Canada's kit works on the new state). T-7282 archived. **Job ready, one check left**
   (helper w6995prep2 done 23:50, zones reviewed and accepted 12-20): scratch/t6995prep/t6995-ca-job.json, 36 rows in
   2 waves, 37 ids retire, est 480 min, need_gb 10. gat sre sth gup ota keep their shipped zones (the kit marks them
   before the replan), Manitoulin Island goes to ssm. **Before queueing** run `powershell -NoProfile -ExecutionPolicy
   Bypass -File artifacts\trainworld\scratch\t6995prep\kit\canada.ps1 -Dry -NoSolveDry` (under 15 min, claim 2
   cores; its keep, Manitoulin and CA 10 steps have not been dry-run in the kit).
   **Reach settled: commute_reach_km CA 10** (set in borders.json): all 52 packs at 10 km
   give 2.14 between per 100, census 2016 1.93-2.20 (sweep_all.log). One reach does not fit both ends: Quebec set 3.72
   (census 2.25-2.61), Golden Horseshoe 1.64 (2.32-2.47). The 15 km run was stopped as not needed. Next, when
   orch 23 says clear: the dry run, drop t1375-ca-replan, t5059-ca-plan, t5059-ca-edm and t4876-tor-ca, add t6995-ca,
   start the runner (~8 h). Her 12-20: one overnight run is fine, as long as it can be paused
   whenever something higher priority lands (docs/orchestrator-world.md "Pausing for a landing"; the kit now keeps its
   backups on a restart, resume notes at its top). CA stays off vulnerable_at_home (her
   12-20, 7% rule). The 3 untracked notes/T-2106/plan_edit_IDN_*.waves.json are stale; auto mode refused deleting them.
3. **Queue leftovers**: t4722-spikes and t4722-outlines name closed T-4722: decide whether the 115 spiky outlines
   still need recutting (fold into each country's no-cut rebuild, or drop).
4. **No cut for the rest of the world (T-5548)**: 94 countries, 1,480 zones still have it (notes/no-cut-plan.md "Where the
   cut is left"): solve-only runs on today's zones, no redraw. Next: reaches and fit measures for Venezuela, Bangladesh,
   Russia, Egypt, Vietnam, Iran.
4b. **Open tasks swept 12-21** (her: >200 open "is not a great state"): world lines 91 to 50 after a recheck reopened seven (her 12-21: \"most drops should require thought\"). Per-country zone and
   missing-land fixes are lists now, not tasks: notes/zone-fixes-by-country.md (T-4918, T-5059); read it before any rebuild.
   Her 12-21 rule of thumb: a thing that only waits for a rebuild goes on that list or the queue, not in TASKS.md.
5. **pre-T5548** (keep indefinitely, her 12-14) is no longer in data/work (not there on 12-19 either); its copy is
   on Drive: gdrive:trainworld-backup/keep/world-before-2026-12-09.tar.gz (3.6 GB, 12-14; checked 12-20 19:40). The local copy C:\Users\anita\backups\trainworld\keep\world-before-2026-12-09 (6.8 GB) is orch 18's to delete (her 12-20 "if world data doesnt know lets delete it"; I said not needed).
6. **Open with her**: flagship-park pull (offered as an ack); retry-limit change for review-fix relaunches.
- **Trees mine:** t6846 (kept). **Uncommitted on purpose:** pipeline/world_plan.json, files runs write in app/src/game/.
- **Standbys** (app, account 1): A local_0f8fc555; a new one local_f52f6ae6 started 09:00 (names itself A or B).
- **Overpass**: light check by hand at wakeups (artifacts/trainworld/scratch/orchestrator/overpass_ping.py).

## From trainworld

Hand-overs from the trainworld orchestrator; delete a line once acted on.
- 12-20 22:12 orch 21: no record says which simulation build made a run's data, and a resumed run can publish an older build's solve (artifacts/trainworld/review/t7301-review.md, 2 and 3). The review suggests storing the hash with the data: stage.json when solved, the plan row when built. Yours to judge and file. T-7301 itself only stops test saves from holding up landings during a run.
- 12-20 17:10 (trainworld orchestrator 14): T-7289 (lands after the 0.5.0.5 cut) stops the app reading registry.json's top-level `legacyFrame`; once it lands, the pipeline can stop writing that field. No rush.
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
