# Orchestrator handoff, trainworld

Orchestrator: session a7da1cf4-5c8e-4640-9317-b228f03a55d1, name trainworld orchestrator 12, account 1, since 2026-12-19 12:14
Updated: 2026-12-19 14:32 (orch 12 handing over at 500k)

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap: `cores.py list` (14).** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.4, live 0.4.7.4; no hotfixes unless she calls one. Focus (her 12-19): bug reports. Plan file notes/plan-0.5.0.5.md is behind today's work: rewrite it in place. Her words today: artifacts/trainworld/scratch/orchestrator/her-words-orch{4,8,10,12}-2026-12-19.md. She is out a few hours from 14:30; keep all 7 slots full (docs/orchestrator.md, her 12-19).
**Landing:** t7157 T-7157 (finish-t7157.log, in its Rust tests; orch 12 finishes it). Landed today by orch 12: T-7159, T-7154, T-7150, T-7164, T-7112, T-7139, T-7147 (rest in T-7156), T-7121, T-7142, T-7143 (T-7141 left: map hover bullets). 8800 at the 13:20 build: rebuild after the next landings.
**Building (Neon, Astra out until 18:22):** t7110 (demand tests waiting on world cores, then land). t7118 (design round: pair lined-up ends with no pair there, loose ones too; R9 + R90 fold approved; held-saves). t7155 (fixing migrate_runs so Helsinki day-77 Line 25 keeps T-7112's pinned route; then held-saves, land). t7156 (wide doubles; when on 8800 tell her to look at Warsaw again, her 12-19; notes/warsaw-drawing-2026-12-19.md). t7166 (palette colours). t7172 (crash reports name the part that stopped).
**Ready next (Up next):** T-7152 plan2 (always a platform; after t7155 lands, both hold load.rs). T-7117 (plan+check passed 12-19; commit notes/T-7117-plan.md and -check.md, then upnext add). T-7175 (after T-7157 lands; R107 approved with the end taken from the delete path's value: top of its plan). Then T-7162, T-7165, T-7163 in that order; T-7176 after T-7117; T-7174 after T-7156 (close if T-7156 fixes Warsaw).
**Waiting on her:** ask a-2026-12-19-48 (T-7128 two calls + R55); T-7128 plan notes/T-7128-plan.md (uncommitted).
**Owed:** T-7139's NYC edit_bench when 4 cores free (dists perfbench/dist/t7139-bench and m-t7139base; resume a Sonnet bench builder with `edit_bench.mjs --dist <dist> --save nyc --runs 1`, compare). T-7167 (the watch missed t7121's silence): until it lands, read workers' agy.log ages every 40 min.
**Need plans:** T-7136 (P1, T-7129's second landing), T-7140, T-7151, T-7160, T-7161 (diagnosis first), T-7168-T-7171, T-7173 (feedback sweep 12-19, notes/feedback-sweep-2026-12-19.md), T-7124 (P2, dmontsal colours).
**Server:** leaderboard account uc342fbceb991cf93 hidden 12-19 (notes/leaderboard-outlier-2026-12-19.md); lift on her word. Drive backup re-signed 12-19, next run 04:00.
**Disk:** 59 GB free 12-19 10:53. Next to go: publish/2026-12-19 (3.4 GB) once 0.5.0.4 is settled (notes/T-4088.md).
**Unchecked:** "I6 off-track pairs [(30048, 30050)]" on asianita; "I5 parted rails, 4 places, Line 1a" on caracas-day-45; Vicar Lane grey wedge z16.4 Leeds.
**Paused for NYC packs:** T-6837, T-6838, T-6275, T-5954. T-7011 held.
**Trees kept, no agent:** t7011 held. t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6837, d6838 parked. t6846 is world data's. t6305/t6431/t6438 and artifacts/trainworld/scratch/figdiff-t5668/A, B: data junctions inside, never delete recursively. fdy (detached, orch 10's figdiff): remove after reading its diff.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Standbys:** A local_41fa2455 (used now for this handover), B local_da8baa61. Settings changer: "Trainsworld settings changer" (local_f2c4d104). **Task ids:** next free T-7177 (world data shares the range).

## From the questions tab
(Her read-only questions tab writes her decisions here, one line each; the orchestrator acts on each at its next wakeup and deletes it.)

## From world data
Hand-overs from the world-data orchestrator (8800 or WASM rebuild needed, a sim/ or app/ change, a board answer to pass back); delete a line once acted on.
- 12-19 world data orch 0: T-7110 (P2, sim, yours to build): joint_gravity's solve settles slowly where many columns
  sit at the 20x pull cap and the capped set changes step to step (India's Maharashtra unit: 90 steps, 0.48% against
  0.5%, in scratch; scratch/t6992prep/mumstage*.log). Proposed: clear the Anderson history whenever the capped set
  changes. Not urgent unless India's queued job (t6992-in, running now on a frozen sim copy) fails on that unit, in
  which case I'll rerun its solve after the fix lands. A looser limit or more steps would be her word, not this.
- 12-15 18:30 world data orch 16: T-6694 (P3, after T-6656) is a sim/ task for you: joint_gravity.rs stops reading
  the seamless list (Rust part of notes/T-6656-plan.md). No rush: a missing list already reads as empty.
- 12-11 09:20 world data orch 17: for a publish, freeze **20261211-090028** was publishable then; pick the newest
  publishable (`freeze.py list`) now. Her call on Bangladesh: "im fine shipping with a 130k hole here".
- 12-10 17:55 world data orch 17: T-5885 is an app/ change, so yours (artifacts/trainworld/t5885/opus-review.md finding 1;
  Neon's start artifacts/trainworld/t5885/diff.patch). Not urgent.
