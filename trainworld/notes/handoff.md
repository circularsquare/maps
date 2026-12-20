# Orchestrator handoff, trainworld

Orchestrator: session 2fdd1313-9e5d-4a7a-bd74-311eb35532ee, name trainworld orchestrator 12, account 1 (app), since 2026-12-20 12:18; handing over 14:55 at 500k
Updated: 2026-12-20 14:55

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap: `cores.py list` (14).** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.4, live 0.4.7.4; no hotfixes unless she calls one. Keep 5-7 slots full, one always a simplification (her 12-20 trial, docs/orchestrator.md). Her words 12-20: scratch/orchestrator/her-words-orch{8,10,12}-2026-12-20.md. She is away from ~14:20; next from her: the 8800 playtest tomorrow morning.
**0.5.0.5 = last before the merge, only game-breaking fixes (her yes, a-2026-12-20-36).** On master: T-7258, T-7260, T-6566, T-7263, T-7264, T-7283, T-7261 (R108 in her wording), T-7245. Left: **T-7253** (tree t7253, done, close check passed) lands once world data's rq-t6996-br Brazil solve ends (sim code is refused mid-run; don't pause it): `agent-tree.mjs finish t7253 ... --task T-7253 --change fix`, no --pin. Then wait for world data's Brazil sync message (Sao Paulo saves don't load until then), then release prep per docs/orchestrator/publish.md: rewrite notes/plan-0.5.0.5.md first (stale since 06:20); add the 0.4-conversion count on the held 0.4 saves (lines not running, lines >5% longer); check her Sao Paulo saves for T-7264 (walking dots) and T-7253 (Line 2), pinning held save trainsworld-sao-paulo-day-925 line 17 if the 40-save check flags it; rebuild 8800 with the cut. Publish after her playtest; merge a few days later as 0.5.1 (her 12-20).
**Held until after the cut (done, trees kept, released from the board):** t6532 (T-6532 fare limit, Neon review PASS), t7226 (T-7226, Opus PASS), t7198 (T-7198, Neon PASS incl. its string). t7255 (T-7255 reach tool, built track only per her; review fixes in) still owes an Opus visual review and a master-vs-tree timing run of its ignored test t7255_reach_time_real_saves (Sonnet builder, copy the test into a fresh master tree; stop rule >2x master ms/row), then delete that test and add the DECISIONS line from report r-bf4ec318. Land t7255 before t7286 (both touch net.rs use lines).
**Building:** t7286 (Neon, simplification slot: delete the old join model; answered 14:55: keep joins on reverse per R12, drop the plan's way_conns in oneway_plan). Planners (Opus subagents of orch 12, adopt their output files): T-7192 plan rewrite to stored end waits (her 12-20 ok, a-2026-12-20-43; out notes/T-7192-plan.md; then plan check, then resume tree t7192), T-7289 and T-7290 deletion plans (out notes/T-7289-plan.md, T-7290-plan.md; plan checks next).
**Next starts after the cut:** T-7287, T-7288 (old-model deletions, need plans; check each one's history first: her 0.4 stations and old time-speed controls stay), monorail t4335 (brief ready, scratch/orchestrator/brief-t4335.md), T-7292 (I5 parted rails after two across edits, diagnosis first), T-7291 (shrink the copied NYC fixture), T-7252, T-7265, T-7272, T-7273, T-7268, T-7274. Code health section has 54 open tasks: the simplification slot drains them.
**Owed:** T-7106's two DECISIONS entries (report r-62dd283c). T-7080 (tree t7080, unverified). T-7258's I5 drawn gap on her Warsaw save, Line 1 piece 449 at z12 (no task yet).
**Server:** leaderboard account uc342fbceb991cf93 hidden 12-19 (lift on her word). Backup: Drive purge 403 (notes/backup-403-2026-12-20.md).
**Unchecked:** "I6 off-track pairs [(30048, 30050)]" on asianita; "I5 parted rails, 4 places, Line 1a" on caracas-day-45; Vicar Lane grey wedge z16.4 Leeds.
**Paused for NYC packs (can resume):** T-6837 (parked work: scratch/orchestrator/t6837-*-2026-12-20.patch), T-6838, T-6275, T-5954. T-7011 held.
**Trees kept, no agent:** t7011 held. t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6846 world data's. t7080. t4335. t7192 (plan rewrite pending). t6305/t6431/t6438: data junctions inside, never delete recursively.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Standbys:** see `list_sessions`. **Task ids:** next free after T-7292 (world data shares the range).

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
