# Orchestrator handoff, trainworld

Orchestrator: session d4dfe521-ebfd-4225-b90d-c8909328bb25, name trainworld orchestrator 22, account 1, since 2026-12-19 22:12
Updated: 2026-12-20 00:24

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap: `cores.py list` (14).** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.4, live 0.4.7.4; no hotfixes unless she calls one. Focus (her 12-19): bug reports; keep all 7 slots full. Plan file notes/plan-0.5.0.5.md is behind: rewrite it in place. Her words 12-19: artifacts/trainworld/scratch/orchestrator/her-words-orch{4,8,10,12,17,20}-2026-12-19.md, plus orch 22's (all applied: T-7128 b and T-7168 A in their plans; T-685 closed; T-6411 pick; a-55 -> T-7216; Warsaw: green under yellow fine, red 1-2x thick while diverging fine, "keep it shelved and revisit after i test"; overnight: refresh this file every ~30 min, a 17/47 timer in orch 22 does it). She went to bed ~00:00 12-20; usage may run out overnight.
**Landed by orch 22:** T-7196, T-7188, T-7191, T-7185, T-7210, T-7165 (changelog c887 T-7210, c888 T-7165 added by hand). NYC figure diff across T-7191+T-7185: identical, 12945328; one owed across T-7165+T-7190 (scratch/fdtrack/run7185.sh pattern, base 1ea60acc9). track-rules 4964 -> 4989 words, 86 rows. 8800 = 27f55a354 on freeze 20261219-185611 (master's game json matches no freeze; a world run holds the newest batch): rebuild after this round. Stale scan: 8 P4s closed.
**Landing:** t7190 + t7174 (T-7174, T-7204) round, rerun after a track-rules R35 conflict resolved by hand (scratchpad land4.log). T-7174/T-7204 are dev/8800 only (packing off in published builds): no changelog item. **Then land:** t7216 (notes only; T-7216 outcome "no lower cap reaches 99% on Seoul: 100k keeps 66% identical and saves no time; 200k stays; cheaper searches are T-7103"), --change docs.
**Building:** t7209 (Neon; review PASS; full tests + held-saves + Warsaw game run). t7192 (Neon; code written; its count-line end_wait/headway loop doesn't reach a fixed point; Opus review running: artifacts/trainworld/review/t7192-review.md -> resume with findings; no looser test or wider keep band).
**Up next:** T-7146, T-7026, T-7205 (Astra, 2 landings). Then T-7200, T-7202, T-7203. T-7195 after T-7190. T-7198, T-7199. Need plans: T-7206, T-7207, T-7208, T-7211..T-7215, T-7197, T-7194, T-6411 (her pick: constructing builds the busway), T-7218 (7 held-save failures on master, outside the --landing set). T-7193 ON HOLD (her). T-7128 needs its plan revised (her answer at its top).
**Owed to her:** T-7216's table (told her 00:10). Not yet told her: T-7176 changes her T-5348 Layout 4 (told 18:45).
**Passing tracks:** notes/passing-tracks-sweep-2026-12-19.md is the picture of player complaints and what's left.
**Server:** leaderboard account uc342fbceb991cf93 hidden 12-19 (notes/leaderboard-outlier-2026-12-19.md); lift on her word. Drive backup failed at 04:00 12-19 (root directory ID); re-signed 12-19, check the next 04:00 run.
**Disk:** 59 GB free 12-19 10:53. Next to go: publish/2026-12-19 (3.4 GB) once 0.5.0.4 is settled (notes/T-4088.md).
**Unchecked:** "I6 off-track pairs [(30048, 30050)]" on asianita; "I5 parted rails, 4 places, Line 1a" on caracas-day-45; Vicar Lane grey wedge z16.4 Leeds.
**Paused for NYC packs:** T-6837, T-6838, T-6275, T-5954. T-7011 held.
**Trees kept, no agent:** t7011 held. t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6837, d6838 parked. t6846 is world data's. t6305/t6431/t6438 and artifacts/trainworld/scratch/figdiff-t5668/A, B: data junctions inside, never delete recursively.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Standbys:** A local_cda13745 (started 12-19 ~23:15 to replace the one used at 22:12); B local_9acdbb5b. Settings changer: "Trainsworld settings changer" (local_f2c4d104). **Task ids:** next free T-7217 (world data shares the range).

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
