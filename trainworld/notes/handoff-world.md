# Orchestrator handoff, trainworld world data

Orchestrator: session 4c7d0b7f-b84c-4731-8f41-a333d3d2b2cf, name world data orch 8, account 1, since 2026-12-20 08:55
Updated: 2026-12-20 17:35

State only; rules in docs/orchestrator-world.md. Live: `handoff.py status`, `rebuildq.py status`.

**Now (12-20 17:35):** orch 8 holds world data since 08:55 (the account-2 terminal session handed over at 08:57). The
Windows watchdog task is off (her 12-20, handover.md "Watchdog").

1. **Brazil shipped (T-6996, T-3747 archived).** t6996-br done 17:14 (freeze 20261220-171308, json synced 09036bcb7);
   fit board accepted it on its own: trips 1.39 -> 1.59, far 0.230 -> 0.149, between 2.56 -> 1.20. rod/soc/itb check
   at ratio 1.00. pre-T6996 deleted; c853 names Brazil; Brazil added to T-7178 (no-cut docs). trainworld orch 14 told
   the Sao Paulo save should load. **Left, after Indonesia's freeze** (so Korea isn't remeasured mid-run): patch
   Korea's 24 packs (all at 0.343 outings, Brazil's 178 already right; check script
   artifacts/trainworld/scratch/t7217/everyday_check.py, ids in everyday_check.txt), `everyday_rates.py <24 ids>`,
   then `start_difficulty.py --fresh`, then the fit board will want Korea remeasured (T-7217).
2. **Indonesia (T-7235, P2): RUNNING since 17:15 as t7235-id** (6 cores, est 120 min; kit log
   artifacts/trainworld/t7235-run.log; backup pre-T7235 made, plan edit done 17:15, wave 1 ktt,yog building). Prep in
   notes/T-7235.md: T-5059's IDN plan edit (Tana Tidung to ktt, Salatiga yog -> sem), rows ktt yog then sem kuu grg,
   then one solve of all 8 ID units (Papua's koy, missed on 12-15, included). borders.json vulnerable_at_home ID 0.5
   added 09:30 (uncommitted). T-5275 closed (done by T-6053). Board before: the 12-17 live row (trips 2.69, far
   0.142, between 3.24; Sakernas ceiling 2.7); the with-cut game of 12-15: 2.70 / 0.180 / 4.70. Expect between down
   25-35%; far may dip under its miss line 0.132, which would hold it for her look. Scratch sweep skipped (the job is
   the answer and backs up first). The 3 untracked notes/T-2106/plan_edit_IDN_*.waves.json are stale dry outputs
   (specs applied); deleting them was refused by auto mode, so they stay until she allows it.
3. **Canada (T-6995)**: job written (scratch/t6995prep/t6995-ca-job.json, notes/T-6995.md; 36 rows in 2 waves + one
   tor-ca solve, est 480 min, need_gb 10); all four held Canadian jobs folded in (drop them when it goes in). Blocked
   on two pipeline fixes, filed: T-7281 (replan crash in plan_zones.lost_cover, patch in run_replan.py) and T-7282
   (Cardston County outline strip along the US border). Then the reach sweep (`venv\Scripts\python.exe -I
   artifacts\trainworld\scratch\t6995prep\sweep.py --cores 3 --check`, ~60 min) sets commute_reach_km CA. Ask
   a-2026-12-20-31 to her: leave CA off vulnerable_at_home (my pick). Launch T-7281/T-7282 when agent slots free.
4. **Queue leftovers**: t4722-spikes and t4722-outlines name closed T-4722: decide whether the 115 spiky outlines
   still need recutting (fold into each country's no-cut rebuild, or drop).
5. **Open world tasks**: T-6814 (US code clean-up), T-7111, T-7178 (no-cut docs), T-7158, T-7201 (attractions),
   T-7217 (rest after Brazil), T-6730/T-6846 (visitors; tree t6846 kept for its builder), T-7077, T-7075.
6. **pre-T5548** (keep indefinitely, her 12-14) is no longer in data/work (not there on 12-19 either); its copy is
   on Drive: gdrive:trainworld-backup/keep/world-before-2026-12-09.tar.gz (3.6 GB, 12-14).
7. **Open with her**: flagship-park pull (offered as an ack); retry-limit change for review-fix relaunches.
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
