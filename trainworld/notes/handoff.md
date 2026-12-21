# Orchestrator handoff, trainworld

Orchestrator: session b31cf639-c487-425b-8589-068151b0864a, name trainworld orchestrator 8, account 1 (app), since 2026-12-21 08:40
Updated: 2026-12-21 09:55

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap: `cores.py list` (14).** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.5, live 0.4.7.4; no hotfixes unless she calls one. Keep 5-7 slots full (the launch refuses an eighth), one always a simplification. Her words today: scratch/orchestrator/her-words-orch{3,8}-2026-12-21.md. World data (world data orch 0) has 4 cores by day, 6 at night: Venezuela at 7 km, then Canada's full redraw (about 8 h); message it "pause for T-x", then "landed".
**1. Next update: 0.5.1, the merged beta**, in a few days: notes/plan-0.5.1.md. Read new beta complaints daily (next scan 12-22). Smoke to fix: the Kansas line gets 0.0001 riders where it wants exactly 0 (round it); the same Tokyo line reads 122,188 riders in the smoke and 109,442 alone, unexplained. T-7325 closes once the smoke gets past the readdir import.
**2. Landing now (orchestrator 8's): t7341**, log scratch/orchestrator/land-t7349-t7341.log; T-7349 landed 09:52. **Once it is in:** start T-7347 with scratch/orchestrator/launch-t7347.ps1 (plan, check and brief ready; her most wanted), then T-7345 (Neon, plan and check ready); rebuild 8800 (about 70 commits behind) and push (over 50 unpushed). T-7346 (outdated checks) and T-4486's landing B, monorail's tools (reopen it or land under T-4335, after T-7299), are free then too.
**3. Running:**
- **t7329** (blueprint stations, resumed 09:50): rewriting one test to the scene in review/t7329-fix1.md, to be shown failing without Fix 1. READ ITS REPORT'S FIRST LINE before landing. Its finish command is in land-t7329-t7341.log's history: `finish t7329 ... --change fix`. Track rules 5,156 to 5,174 words, tell her at landing. It frees T-7227 (plan section 5 of T-7227-plan.md, tree t7227, 100 min), T-7299 (brief-t7299b.md, new tree t7299b, --trivial "second landing of notes/T-4485-plan.md", Helium: its fifth trial task, then compare with Neon and tell her), T-7342 and T-7344 (planned, checked), and with t7334 T-7339.
- **t7334** (resumed 09:40 with review/t7334-opus-review.md's findings 1-5): then the closing steps and land with --change fix. T-7352 follows it.
- **t7316** done, waits for **t7316bench** (Helium's first speed test, master m-1221f against the tree): land it if nothing is twice as slow, with T-7267 closed by it. Then T-7343 (planned, checked, Neon, 75 min). Owed: one New York figure diff for T-7202, T-7237, T-7326 and T-7316 together (pattern scratch/fdtrack/run1221c.sh).
- **t6558c** (the save-size guard's worker side): answered 09:52, refreshes both lists; read its ten worst new pairs.
- **t7350** (0.4 saves where single turns into double; P1 for 0.5.1): probing HER two saves first (scratch/t7350/fetched/), then writes notes/T-7350-plan.md; needs a plan check, then the fix.
- **T-7348** (one name per complex): planned and checked, brief ready; scratch/orchestrator/launch-t7348.ps1 was refused only for the 7-agent limit, run it at the next free slot. T-7353 and T-7354 (her yes: + on a box with a crossover) follow T-7348 and T-7345 and need short plans.
**4. Line drawing:** she said the two things she asked for "should not require an entire rework": T-7347 is that smaller fix, on 8800 only. The full redraw (T-7302, notes/T-7302-build-plan.md) waits until she has seen it; a-2026-12-21-7 and -8 stay open for then. She is fine in principle with trains drawn beside their track. Show her the before and after pictures and ask about the angles at Woodside, zoom 14. Turning 8800's drawing on for players is a step of its own (45 min, and 7-9 s against 5 on New York).
**5. Model settings changed 12-21:** Helium does what Sonnet did, Astra does the close check on Neon's builds, plans stay with Opus. Command output is cut at 8,000 characters (a trial): compare how long the next two or three orchestrators last (scratch/orchestrator/fill/, `orchfill.py`; before: about 1 h from 200k to 500k, used to be 2-3) and tell her.
**6. Speed for 0.5.1:** no fair pair against 0.4.7 exists (review/speed-051-stock-1221.md). Re-save New York and Tokyo by notes/T-6596-plan.md's steps, then one paired session of master against v0.4.7.4: perf_bench on nyc, tokyo, belgrade and edit_bench on New York; it settles T-6260, T-6804, T-6805 and what is left of T-6807 and T-6596.
**7. Held:** T-7311, T-7231 until placing a blueprint station on built track is timed on a big save. T-7287 stays open for old saves' last node stations: converting them moves platforms by up to half a length, against goal Track 1, so ask her first (not filed). T-7324's trial of landing groups runs to 12-24. T-7323: plan reads 12 of 20; code reads are done (10 of 10, 3 sent back). Reports g361 fits T-6903 and T-5456; g363 needs a save. 995 growing groups found by T-6558 have no owner task.
**Still owed to her:** Helium against Neon after T-7299; a daily summary with the net lines of game code and track-rules growth; whether panning on her Asia save still stutters on 8800.
**Waits on her:** `asks.py list`. Server deploy of shonei-server ee93493 (T-7293) and 7d8eb48 (T-7296), no migration, before or with the 0.5 live publish.
**Server:** leaderboard account uc342fbceb991cf93 hidden 12-19 (lift on her word). Backup sign-in may expire around 12-26 (notes/backup-403-2026-12-20.md).
**Unchecked:** "I6 off-track pairs [(30048, 30050)]" on asianita; "I5 parted rails, 4 places, Line 1a" on caracas-day-45; Vicar Lane grey wedge z16.4 Leeds.
**Paused:** T-6838, T-6275 (NYC packs).
**Trees kept, no agent:** t6366 paused (hers). t5900 holds the 0.4.7.4 backport (goes when 0.5.1 replaces it). t6846 world data's. Empty tree folders holding only artifacts/trainworld/check-cores.json keep coming back after a removal: find what writes them (told her).
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Standbys:** after this handover one is left (B); start the replacement on her next turn (`next_orchestrator.py trainworld --standby` prints the call). **Task ids:** next free after T-7354 (world data shares the range).

## From the questions tab
(Her read-only questions tab writes her decisions here, one line each; the orchestrator acts on each at its next wakeup and deletes it.)

## From world data
Hand-overs from the world-data orchestrator (8800 or WASM rebuild needed, a sim/ or app/ change, a board answer to pass back); delete a line once acted on.
- 12-15 18:30 world data orch 16: T-6694 (P3, after T-6656) is a sim/ task for you: joint_gravity.rs stops reading
  the seamless list (Rust part of notes/T-6656-plan.md). No rush: a missing list already reads as empty.
- 12-21 02:55 world data orch 0: for a publish, pick the newest publishable freeze (`freeze.py list`): **20261220-192931** now.
  Later ones aren't publishable until Anita has settled Venezuela's commute reach. Her call on Bangladesh: "im fine shipping with a 130k hole here".
- 12-10 17:55 world data orch 17: T-5885 is an app/ change, so yours (artifacts/trainworld/t5885/opus-review.md finding 1;
  Neon's start artifacts/trainworld/t5885/diff.patch). Not urgent.
