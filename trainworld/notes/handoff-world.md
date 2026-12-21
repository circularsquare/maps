# Orchestrator handoff, trainworld world data

Orchestrator: session 4c7d0b7f-b84c-4731-8f41-a333d3d2b2cf, name world data orch 8, account 1, since 2026-12-20 08:55
Updated: 2026-12-20 19:45

State only; rules in docs/orchestrator-world.md. Live: `handoff.py status`, `rebuildq.py status`.

**Now (12-20 19:45):** orch 8 holds world data since 08:55. The Windows watchdog task is off (her 12-20, handover.md
"Watchdog"). Main orchestrator is trainworld orch 18 (local_cb7aa25a). Nothing queued or running in the world queue
(runner ended 19:12, "nothing left to start"). Her 12-20 rule: main landings wait on world data at most ~30 min; on
"pause for T-x" from orch 18, follow docs/orchestrator-world.md "Pausing for a landing".

1. **Shipped 12-20:** Brazil (T-6996, T-3747; freeze 20261220-171308: between 2.56 -> 1.20) and Indonesia (T-7235;
   freeze 20261220-190851: trips 2.69 -> 2.50, far 0.142 -> 0.137, between 3.24 -> 2.29, under Sakernas 2.7), both
   fit-accepted, backups deleted, c853 and T-7178 name them. Korea's 24 packs patched to 0.4 everyday outings
   (T-7217; fit accepted, trips 1.86 -> 1.98), start difficulty measured again, freeze 20261220-192931 synced
   b22ada6a2. T-7217 left with only its outlier check. Pushed 19:46.
2. **Canada (T-6995)**: job written (scratch/t6995prep/t6995-ca-job.json, notes/T-6995.md; 36 rows in 2 waves + one
   tor-ca solve, est 480 min, need_gb 10); all four held Canadian jobs folded in (drop them when it goes in).
   T-7281 (replan crash) LANDED d3a769578 19:35; dry replan ran through (scratch/t7281/replan.log).
   **T-7282** (notes/T-7282-plan.md): the Cardston strip is the 12-08 gap fill stored in state.pkl for the 48
   plan_units countries (old longest-border rule; lakes Ontario/Huron/Erie/Superior, Titicaca too); fix =
   `world_plan.py refill` + state stamped with GB_CACHE. **Opus builder t7282 RUNNING since 19:37 (~95 min)**; it
   refills only a scratch copy. At landing: no world run live, land, then at once the live `world_plan.py refill
   --jobs 3` (every state reader is refused until it runs), then dry the Canada kit again (units shift along
   lakes/borders at next build, T-6853's rule). Then the reach sweep (`venv\Scripts\python.exe -I
   artifacts\trainworld\scratch\t6995prep\sweep.py --cores 3 --check`, ~60 min) sets commute_reach_km CA, then
   queue t6995-ca (tell orch 18 first: ~8 h). CA stays off vulnerable_at_home (her 12-20, 7% rule).
   The 3 untracked notes/T-2106/plan_edit_IDN_*.waves.json are stale dry outputs; auto mode refused deleting them.
3. **Queue leftovers**: t4722-spikes and t4722-outlines name closed T-4722: decide whether the 115 spiky outlines
   still need recutting (fold into each country's no-cut rebuild, or drop).
4. **Open world tasks**: T-6814 (US code clean-up), T-7111, T-7178 (no-cut docs), T-7158, T-7201 (attractions),
   T-7217 (outlier check), T-6730/T-6846 (visitors; tree t6846 kept for its builder), T-7077, T-7075.
5. **pre-T5548** (keep indefinitely, her 12-14) is no longer in data/work (not there on 12-19 either); its copy is
   on Drive: gdrive:trainworld-backup/keep/world-before-2026-12-09.tar.gz (3.6 GB, 12-14; checked 12-20 19:40). The local copy C:\Users\anita\backups\trainworld\keep\world-before-2026-12-09 (6.8 GB) is orch 18's to delete (her 12-20 "if world data doesnt know lets delete it"; I said not needed).
6. **Open with her**: flagship-park pull (offered as an ack); retry-limit change for review-fix relaunches.
- **Trees mine:** t6846 (kept). **Uncommitted on purpose:** pipeline/world_plan.json, files runs write in app/src/game/.
- **Standbys** (app, account 1): A local_0f8fc555; a new one local_f52f6ae6 started 09:00 (names itself A or B).
- **Overpass**: light check by hand at wakeups (artifacts/trainworld/scratch/orchestrator/overpass_ping.py).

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
