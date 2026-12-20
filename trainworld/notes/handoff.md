# Orchestrator handoff, trainworld

Orchestrator: session c25b79bf-b928-4220-bf01-7cacc4b7c236, name trainworld orchestrator 6, account 1, since 2026-12-20 06:13
Updated: 2026-12-20 06:17

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap: `cores.py list` (14).** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.4, live 0.4.7.4; no hotfixes unless she calls one. Focus (her 12-19): bug reports; keep all 7 slots full. Plan file notes/plan-0.5.0.5.md rewritten 12-20 06:17. Her words 12-19: artifacts/trainworld/scratch/orchestrator/her-words-orch{4,8,10,12,17,20,22}-2026-12-19.md (orch 1 got none: she slept). Overnight (her 12-20 ~00:05): usage may run out; refresh this file every ~30 min (not overdone).
**Landed 12-20 by orch 1 (01:55-06:15):** T-7026, T-7212 (c894), T-7194 (save level 104, c895), T-7197 (c896), T-7213 (c897), T-7208+T-7215 (c898, c899), T-7156 (notes only: fixed by T-7183/T-7188), T-7214 (c900; rest T-7220), T-7163 (c901). NYC figure diffs identical (12945328) through T-7214 (pattern: scratch/fdtrack/run7190.sh <post> <base>). Closed as already done: T-6909, T-6497, T-6938, T-6345, and 8 from notes/stale-sweep-2026-12-20.md (T-6310 and T-7103 refused: reports say left). 8800 = a240ae192 (through T-7213, level 104): rebuild after t7128 lands (level 105: tell her a save there may not load if reverted).
**T-7128 stage 1 landed** 6526d3297 (no changelog item: its one player-visible piece, a single set two-way staying set, may deserve one). T-7219 (stage 2) waits on her R55 OK, a-2026-12-20-4.
**8800:** snap8800 30adbf3df started 06:17 by orch 6 (log in orch 6's scratchpad snapbuild.log); level 105 once up.
**Planning (Opus helpers, orch 6):** p7106 (T-7106 diagnosis + plan, notes/T-7106-plan.md), p6806 (T-6806, notes/T-6806-plan.md); each needs a Neon plan check after.
**Building (Astra, trivial, orch 6):** t6140 (T-6140, t1826 save check wait), t5977 (T-5977, held-count check rows).
**Building (Astra):** t6492 (review calls in; Niigata run passed, retaking its screenshot; then report: land with --change feature, changelog drafted). t7205 (diagnosis: its own test's premise was wrong; resumed to rewrite it, add track-rules check refs, finish with a Warsaw screenshot; holds app i18n).
**Up next (planned + checked, briefs in artifacts/trainworld/scratch/orchestrator/):** T-7211 (Astra; after t7205 frees en.json; needs brief.py), T-6513 (Astra ~30 min; brief-t6513.md; after t7205 and t6492 free protocolEdits.ts/protocolState.ts), T-6479 (Astra ~70 min; after t6492; needs brief.py). The sweep's READY list (45 tasks) is in notes/stale-sweep-2026-12-20.md for the next plans.
**For her (filed asks):** a-2026-12-20-4 (R55 wording), -5 (timetable ideas), -6 (T-7197 ideas), -7 (T-7194 card), -8 (T-7220 worth it?), -9 (T-6513/T-6479 ideas); earlier: -1 (T-7192), -2 (T-7206 Not asked), -3 (T-7198 wording). Tell her in the morning: the retry-limit launch of T-7156 (RECONSIDER WORKFLOW: count only failed runs? my lean: file leftover pieces as new tasks); end_wait jumps a whole headway when a train is moved earlier (T-3346 rule, odd in play?); track rules 104 rows, 5004 -> 5008 words tonight (check cells only).
**Waiting on her:** a-2026-12-20-1 (T-7192 whole gaps; tree t7192 kept). a-2026-12-20-3 (T-7198 E32/R52 wording; plan + check done). a-2026-12-20-2 (T-7206 plan's "Not asked for"). Not asked: T-7206's and T-7199's "Not asked for" questions, to put to her with pictures.
**Passing tracks:** notes/passing-tracks-sweep-2026-12-19.md is the picture of player complaints and what's left.
**Server:** leaderboard account uc342fbceb991cf93 hidden 12-19 (notes/leaderboard-outlier-2026-12-19.md); lift on her word. Drive backup failed at 04:00 12-19 (root directory ID); re-signed 12-19, check the next 04:00 run.
**Disk:** 59 GB free 12-19 10:53. Next to go: publish/2026-12-19 (3.4 GB) once 0.5.0.4 is settled (notes/T-4088.md).
**Unchecked:** "I6 off-track pairs [(30048, 30050)]" on asianita; "I5 parted rails, 4 places, Line 1a" on caracas-day-45; Vicar Lane grey wedge z16.4 Leeds.
**Paused for NYC packs:** T-6837, T-6838, T-6275, T-5954. T-7011 held.
**Trees kept, no agent:** t7011 held. t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6837, d6838 parked. t6846 is world data's. t6305/t6431/t6438 and artifacts/trainworld/scratch/figdiff-t5668/A, B: data junctions inside, never delete recursively.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Standbys:** B local_9acdbb5b (A used at 01:55 by orch 1; A's replacement still owed on her next turn: next_orchestrator.py trainworld --standby). Settings changer: "Trainsworld settings changer" (local_f2c4d104). **Task ids:** tasks.py add picks the next free one (world data shares the range).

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
