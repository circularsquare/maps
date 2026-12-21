# Orchestrator handoff, trainworld

Orchestrator: session 2ada3cae-ae4a-427f-9263-af36ecf73c41, name trainworld orchestrator 0, account 1 (app), since 2026-12-21 00:09
Updated: 2026-12-21 01:14

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap: `cores.py list` (14).** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.5, live 0.4.7.4; no hotfixes unless she calls one. Keep 5-7 slots full, one always a simplification (her 12-20 trial). Her words: scratch/orchestrator/her-words-orch{18,20,21,23}-2026-12-20.md and her-words-orch0-2026-12-21.md. World data (world data orch 0) runs Venezuela, Egypt and Vietnam solves tonight, 4 cores one at a time; ours come first: message it "pause for T-x", then "landed".
**1. Next update: 0.5.1, the merged beta, with the new line drawing in it**, in a few days (her 12-21): notes/plan-0.5.1.md. Main gap to the beta exit list: NYC and Tokyo load and edits within 20% of 0.4.7 (T-6260, T-6596), re-measure with both builds side by side. Read new beta complaints daily. Smoke to fix: the Kansas line gets 0.0001 riders where it wants exactly 0 (round it); the same Tokyo line reads 122,188 riders in the smoke and 109,442 alone (cut-0505/far_probe.mjs), unexplained. T-7325 (smoke) failed on the missing readdir import, fixed by T-7309's landing: close it once the smoke gets past that.
**2. 8800** is being rebuilt at 71bc34da9 (orch 0's job, log scratch/orchestrator/snapbuild-71bc.log). She was told she'd hear what's new on it: T-7292 (new track across built track leaves no broken-off rails), T-7060 and T-7289 (map drawing clean-ups, nothing to see), T-7307, T-7309, T-7318 (a second quick click no longer loses a line's new train count), T-7286 (Left/Right joins gone).
**3. Landing now** (orch 0's job, log scratch/orchestrator/land-round1.log): t7290, then t7287, then t4335 (T-4483), each tested at its turn with the new landing step (T-7322, live since 00:36; its first real landing, t7286, went right). After t7290 lands: update the 10-30 T-1859 line in DECISIONS.md (complexes join only by platforms as drawn, within 50 m; old saves lose the joins only the straight segment made) and run its NYC figure diff (pattern scratch/fdtrack/run5.sh). `finish` options for each tree: its report.
**4. Then, in this order** (they share files): t7319, t7238, t7288, t7294 (rebases after both), t7243, t7305, then t4484, t4485, t7299, t7192b (NYC figure diff beside it; then remove t7192 after reading its diff), t7219 (rerun held saves), t6694 (message world data first), t6558.
- t7319 (T-7319, blueprint stations): done, 1,209 tests and 40 held saves pass. Two Helium code reads are running (review/t7319-helium-{leftovers,readers}.md), then the Opus review: `claude_audit.py --model opus --brief scratch/orchestrator/brief-review-t7319.md --diff scratch/orchestrator/t7319.diff --out review/t7319-opus-review.md`. Its changelog item is only suggested in its report: add it (`changelog.py add`, track, `--fix`).
- t7238: Astra is rebasing it; then its NYC edit bench (builder, `edit_bench.mjs`, one run), then land.
- t7288, t7294: Neon is settling their rebases. Files master deleted that a worker can't delete: use the guard's allow-code file for that file only and tell her (told 12-21); lasting fix T-7328.
- t7243 (T-7243, no automatic shift past midnight): Neon is fixing its Opus review; then full tests, land with the NYC figure diff.
- t7305 (T-7305): done; builder t7305bench (orch 0's, reports to orch 0, who passes it on) compares Tokyo and Belgrade, dists m7305 and t7305. Land if memory and CPU drop and nothing is worse. Then T-7309's second pass (Helium), T-7080, T-7265.
**5. Line drawing (T-7302):** round G is done and good (review/line-mockup-g-zoom.png, -nyc-g.png, -warsaw-g.png; notes/T-7302-mockup.md "Round G"); a-2026-12-21-4 asks her whether to build it. An Opus planner (orch 0's, board plan7302) writes notes/T-7302-build-plan.md: then a Neon check, a Fable read (major design), and show her with the pictures. No code before her yes.
**6. Blueprint crossovers:** notes/T-7227-plan.md, checked: T-7326 (Neon, about 115 min) once t7319 lands, then T-7227 (tree t7227 holds 10c's code, about 100 min more). In both, new and planned lines use automatic crossovers right away (her 12-20 23:54). T-7311, T-7231 held until placing a blueprint station on built track is timed on a big save. T-7237 chain after t7192b and t4485.
**7. Overnight, a builder's with the core hold:** T-7306 (0.5.0.5 against itself for the normal range). Check the 04:00 Drive backup and tell her. T-7324 (three-day trial of landing groups) can start now that T-7322 is in. Trials on the tally: notes/T-7323.md (plan reads 3 of 20; code reads 1 of 10).
**Owed to her in the morning:** what's new on 8800; the task count (339, from 431) and the list of 34 (a-2026-12-21-3); round G; T-7305's result; the backup; a daily summary with the net lines of game code and track-rules growth (T-7286: +2 words). T-7106's two DECISIONS entries (report r-62dd283c). 995 growing groups found by T-6558 have no owner task.
**Waits on her:** `asks.py list`. Server deploy of shonei-server ee93493 (T-7293) and 7d8eb48 (T-7296), no migration, before or with the 0.5 live publish.
**Server:** leaderboard account uc342fbceb991cf93 hidden 12-19 (lift on her word). Backup sign-in may expire around 12-26 (notes/backup-403-2026-12-20.md).
**Unchecked:** "I6 off-track pairs [(30048, 30050)]" on asianita; "I5 parted rails, 4 places, Line 1a" on caracas-day-45; Vicar Lane grey wedge z16.4 Leeds.
**Paused:** T-6838, T-6275 (NYC packs). T-7011 held.
**Trees kept, no agent:** t7011 held. t6366 paused (hers). t5900 holds the 0.4.7.4 backport (goes when 0.5.1 replaces it). t6846 world data's. t7080 unverified. Empty tree folders holding only artifacts/trainworld/check-cores.json keep coming back after a removal: find what writes them (told her).
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Standbys:** B and C are left once A takes over; start A's replacement on her next turn. **Task ids:** next free after T-7328 (world data shares the range).

## From the questions tab
(Her read-only questions tab writes her decisions here, one line each; the orchestrator acts on each at its next wakeup and deletes it.)

## From world data
Hand-overs from the world-data orchestrator (8800 or WASM rebuild needed, a sim/ or app/ change, a board answer to pass back); delete a line once acted on.
- 12-15 18:30 world data orch 16: T-6694 (P3, after T-6656) is a sim/ task for you: joint_gravity.rs stops reading
  the seamless list (Rust part of notes/T-6656-plan.md). No rush: a missing list already reads as empty.
- 12-11 09:20 world data orch 17: for a publish, freeze **20261211-090028** was publishable then; pick the newest
  publishable (`freeze.py list`) now. Her call on Bangladesh: "im fine shipping with a 130k hole here".
- 12-10 17:55 world data orch 17: T-5885 is an app/ change, so yours (artifacts/trainworld/t5885/opus-review.md finding 1;
  Neon's start artifacts/trainworld/t5885/diff.patch). Not urgent.
