# Orchestrator handoff, trainworld

Orchestrator: session 6e64d729-5fa3-4f5b-8619-f76a1f5ce998, name trainworld orchestrator 14, account 1, since 2026-12-19 14:35
Updated: 2026-12-19 15:00

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap: `cores.py list` (14).** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.4, live 0.4.7.4; no hotfixes unless she calls one. Focus (her 12-19): bug reports. Plan file notes/plan-0.5.0.5.md is behind today's work: rewrite it in place. Her words today: artifacts/trainworld/scratch/orchestrator/her-words-orch{4,8,10,12}-2026-12-19.md. She is out a few hours from 14:30; keep all 7 slots full (docs/orchestrator.md, her 12-19).
**Landed by orch 14:** T-7172, T-7155 (track-rules 4878 -> 4884 words, 103 rows; tell her), T-7166 (c866 reworded). Earlier today: orch 12's list in git (T-7157 its last). 8800 at the 13:20 build: rebuild after T-7156 lands (then tell her to look at Warsaw again, her 12-19; notes/warsaw-drawing-2026-12-19.md).
**Building (Neon; Astra out until 18:22):** t7110 (demand tests waiting on world cores, then land). t7118 (landing 1 done, all green; Opus review running -> notes/T-7118-review.md; land with --left T-7118 "wider track meeting narrower track loses its outer joins"). t7156 (review fixes: split pairing at 7 m keeping E19, step at mixed splits, end_deltas from has_end_fade; then full tests + Tashkent/Mestre/Warsaw sweeps). t7117 (review PASS; full tests). t7152 (plan2, always a platform). t7175 (station-box add track, shift keeps old; Neon builds the app part too). t7148 (gap banner counts only visible gaps).
**Up next:** T-7160 (trivial), T-7136 (T-7129 plan L2). Then T-7162 after T-7152, T-7165 after T-7162, T-7163 after T-7162; T-7176 after T-7117; T-7174 after T-7156 (close if T-7156 fixes Warsaw).
**Planning (Opus helpers):** plan-t7124 (graph colours by id), plan-t7173 (crowding layout mismatch); then Neon plan checks, upnext add.
**Waiting on her:** ask a-2026-12-19-48 (T-7128 two calls + R55); T-7128 plan notes/T-7128-plan.md (uncommitted).
**Owed:** T-7139's NYC edit_bench when 4 cores free (dists perfbench/dist/t7139-bench and m-t7139base; resume a Sonnet bench builder with `edit_bench.mjs --dist <dist> --save nyc --runs 1`, compare). T-7167 (the watch missed t7121's silence): until it lands, read workers' agy.log ages every 40 min.
**Need plans:** T-7103 (12-19 build disproved its design), T-7140, T-7151, T-7161 (diagnosis first), T-7168-T-7171 (feedback sweep 12-19, notes/feedback-sweep-2026-12-19.md).
**Server:** leaderboard account uc342fbceb991cf93 hidden 12-19 (notes/leaderboard-outlier-2026-12-19.md); lift on her word. Drive backup re-signed 12-19, next run 04:00.
**Disk:** 59 GB free 12-19 10:53. Next to go: publish/2026-12-19 (3.4 GB) once 0.5.0.4 is settled (notes/T-4088.md).
**Unchecked:** "I6 off-track pairs [(30048, 30050)]" on asianita; "I5 parted rails, 4 places, Line 1a" on caracas-day-45; Vicar Lane grey wedge z16.4 Leeds.
**Paused for NYC packs:** T-6837, T-6838, T-6275, T-5954. T-7011 held.
**Trees kept, no agent:** t7011 held. t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6837, d6838 parked. t6846 is world data's. t6305/t6431/t6438 and artifacts/trainworld/scratch/figdiff-t5668/A, B: data junctions inside, never delete recursively. fdy (detached, orch 10's figdiff): remove after reading its diff.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Standbys:** B local_da8baa61; A was used for orch 14's takeover: start a new A on her next turn. Settings changer: "Trainsworld settings changer" (local_f2c4d104). **Task ids:** next free T-7177 (world data shares the range).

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
