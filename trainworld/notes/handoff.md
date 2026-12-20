# Orchestrator handoff, trainworld

Orchestrator: session 5d47c888-454e-449b-a426-3c6a8fecc919, name trainworld orchestrator 10, account 1 (app), since 2026-12-20 10:19; handing over 12:16 at 500k
Updated: 2026-12-20 12:16

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap: `cores.py list` (14).** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.4, live 0.4.7.4; no hotfixes unless she calls one. Keep 5-7 slots full (world data shares them). Her words 12-20: artifacts/trainworld/scratch/orchestrator/her-words-orch8-2026-12-20.md and her-words-orch10-2026-12-20.md.
**0.5.0.5 (proposed to her 12:15, no answer yet):** cut this evening once T-6566, T-7264 and T-7263 land; publish tomorrow morning after her 8800 playtest. Leave out T-6532 (fare limit, building) and T-7261. Then release prep per docs/orchestrator/publish.md; rewrite notes/plan-0.5.0.5.md first (stale since 06:20). 8800 = 08c05d819, far behind master. Release figure diffs of 12-19 done (scratch/figdiff1219/report.md).
**Landing in orch 10's tab (bg):** t7258 (T-7258 bundles, visual PASS, review fixes done; log %TEMP%\tw-land-t7258.txt) and t7260 (T-7260 delete past a platform; %TEMP%\tw-land-t7260.txt). Orch 10 tells you when both are in.
**Building (board):** t6566 (Astra, T-6566: visual PASS; resumed 12:08 with Neon review FIX 4, notes/T-6566-review.md). t7271 (Astra, T-7271 daily disk prune: dry run 38 GB; resumed 12:15 with Neon review FIX 4, notes/T-7271-review.md; it deletes files: land only after a clean review of the fixes). t7263 (Astra, T-7263 waiting room one size, trivial; retaking its screenshot). t6532 (Astra, T-6532 fare limit, started 12:11). world's t7262.
**Ready to start:** T-7264 (walking dots, plan + Opus check passed, Up next; Astra). t4335 (monorail: tree + brief ready, scratch/orchestrator/brief-t4335.md, launch line in brief-t4335-launch.txt; refused until t6566 lands, net.rs). T-7192 (whole gaps, her yes; tree t7192; also waits on t6566's net.rs). T-7252 (loading: a save keeps costs only from a whole solve; needs a plan). T-7265 (Auto never shares the biggest zone; measure first). T-7272 (resume notes get closing steps from the tool), T-7273 (asks.py add stops on a matching ask): both her yes, need plans. T-7268 (standing checks on master on a schedule). T-7274 (gates read the tree's own check files).
**Diagnosing:** T-7261 (impossibly tight curves on her Sao Paulo save): Neon audit running in orch 10's tab, out notes/T-7261.md.
**Disk:** C: about 35-50 GB free. Real sizes from the fixed diskmap (counts hard links once, Neon 12-20): .tw-trees 50 GB, perfbench 2.8 GB, maps 264 GB. World data's Brazil rerun needs 44 GB: T-7271's first run frees about 38. figdiff-t5668 deleted (her yes).
**Owed:** T-7106's two DECISIONS entries (timetables), from its report r-62dd283c. T-7080 (Astra tree t7080, code done, unverified: needs a save or steps that reach fillNewZones). T-7258's I5 drawn gap on her Warsaw save, Line 1 piece 449 at z12 (pre-existing, no task yet). Push maps master (50+ unpushed).
**Write-ups for her today:** artifacts/trainworld/review/{timetables-explained,calc-time-beta-vs-live,broken-lines}-2026-12-20.md (calc-time corrected 12-20).
**Passing tracks:** her hold of 12-19 lifted only for T-7192. T-7193 draft plan waits (its 3 questions not asked).
**Server:** leaderboard account uc342fbceb991cf93 hidden 12-19 (lift on her word). Backup: Drive purge 403 (notes/backup-403-2026-12-20.md).
**Unchecked:** "I6 off-track pairs [(30048, 30050)]" on asianita; "I5 parted rails, 4 places, Line 1a" on caracas-day-45; Vicar Lane grey wedge z16.4 Leeds.
**Paused for NYC packs (back since 12-19 11:02, can resume):** T-6837 (its parked work: scratch/orchestrator/t6837-*-2026-12-20.patch), T-6838, T-6275, T-5954. T-7011 held.
**Trees kept, no agent:** t7011 held. t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6846 world data's. t7192 (ready). t7080 (above). t4335 (ready). t6305/t6431/t6438: data junctions inside, never delete recursively.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Standbys (account 1 app):** B local_cb7aa25a; a new one local_a934b2a0 (started 11:15). Settings changer: local_d759d2b7 (12-17, may be stale). **Task ids:** tasks.py add needs an explicit id; next free after T-7274 (world data shares the range).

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
