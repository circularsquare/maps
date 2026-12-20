# Orchestrator handoff, trainworld

Orchestrator: session 5f772e10-64a5-4948-b2b7-ab8519b9d2fb, name trainworld orchestrator 1, account 1, since 2026-12-20 01:55
Updated: 2026-12-20 05:30

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap: `cores.py list` (14).** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.4, live 0.4.7.4; no hotfixes unless she calls one. Focus (her 12-19): bug reports; keep all 7 slots full. Plan file notes/plan-0.5.0.5.md is behind: rewrite it in place. Her words 12-19: artifacts/trainworld/scratch/orchestrator/her-words-orch{4,8,10,12,17,20,22}-2026-12-19.md. Overnight (her 12-20 ~00:05): usage may run out; refresh this file every ~30 min (not overdone). She went to bed ~00:00 12-20.
**Landed 12-19/20:** orch 22's through T-7206, then T-7218, T-7199 (c892), T-7207 (a21fdc921, c893). NYC figure diffs identical (12945328) through T-7207 (pattern: scratch/fdtrack/run7190.sh <post> <base>). Held saves: all 7 of T-7218 pinned as T-7112's intended change.
**Landed by orch 1:** T-7026 (372ffe5fb), T-7212 (ab5694480, c894), T-7194 (2b2b54743, save level 104, c895), T-7197 (49b2289fa, c896), T-7213 (094a6eb36, c897 reworded). NYC figure diffs identical (12945328) through T-7212. 8800 = a240ae192 (rebuilt ~04:20; through T-7213, save level 104). Track rules: rows unchanged, words 5004 -> 5006 (R16 check cell: tell her).
**Held:** t7128 stage 1 passed tests, held saves and close check, but finish refused: it changes pipeline/readsave.py and world data's rebuildq job t6996-br (Brazil, since 01:31) is running. Finish again once that job ends (don't pause world data's queue). Then 8800 again (save level 105).
**Landed:** T-7208 + T-7215 (639d9417d, c898, c899). **Building (Neon):** t7163 (04:43; plan notes/T-7152-plan.md section C; holds app i18n). T-7156 landed 5cc12001b (already fixed by T-7183 and T-7188; sweep clean; launched past the retry limit, told her). T-6909 closed (done by T-6998). T-6492 planned and checked (Astra, ~95 min; brief-t6492.md ready; launch refused while t7163 holds protocolState.ts: launch after t7163 lands, add wasm/stations.rs#check_node to --files; her Not-asked on dragging a station past the split: my default, stays refused). t7214: the plan's one-word fix is right but floor drops the variant on the first +60 s step (plan gaps 1+3), so the test can't pass; design done (notes/T-7214-design.md: floor and rule 1 share LineSvc::stand_left on the real stand; trips change on lines with moves, NYC diff at landing; 60-80 min; resume the same worker in t7214 with it); checked simplest (2 small fixes); worker resumed on it ~04:25. Its question: gap 1 confirmed (a +60 s step catches a new express, +428 s waits). My call: land the design (floor and rule 1 share the real stand) with the test re-premised, Fate left: gap 1 (needs a trial retime per step); file the rest at landing (finish --left), judge its worth, tell her. LANDED 7151c67e2 (c900 reworded; rest is T-7220, asked her if worth it); NYC figure diff identical (12945328).
T-7163 landed 1dab8078b (c901; track rules 104 rows, words 5006 -> 5008, E25's code/test columns only: told her). **Building (Astra):** t6492 (05:33), t7205 (05:33; holds app i18n). **Ready after t7205 lands:** T-7211 (Astra; needs brief). T-7219 = T-7128 stage 2, waits on her R55 OK (a-2026-12-20-4). Her Not-asked ideas: a-2026-12-20-5 (timetables), -6 (T-7197), -7 (T-7194). Plan checks: `gemini_audit.py --brief artifacts/trainworld/gemini/plan-check-generic.md --out notes/T-x-check.md "..."`.
**Waiting on her:** a-2026-12-20-1 (T-7192 whole gaps; tree t7192 kept). a-2026-12-20-3 (T-7198 E32/R52 wording; plan + check done). a-2026-12-20-2 (T-7206 plan's "Not asked for"). Not asked: T-7206's and T-7199's "Not asked for" questions, to put to her with pictures.
**Passing tracks:** notes/passing-tracks-sweep-2026-12-19.md is the picture of player complaints and what's left.
**Server:** leaderboard account uc342fbceb991cf93 hidden 12-19 (notes/leaderboard-outlier-2026-12-19.md); lift on her word. Drive backup failed at 04:00 12-19 (root directory ID); re-signed 12-19, check the next 04:00 run.
**Disk:** 59 GB free 12-19 10:53. Next to go: publish/2026-12-19 (3.4 GB) once 0.5.0.4 is settled (notes/T-4088.md).
**Unchecked:** "I6 off-track pairs [(30048, 30050)]" on asianita; "I5 parted rails, 4 places, Line 1a" on caracas-day-45; Vicar Lane grey wedge z16.4 Leeds.
**Paused for NYC packs:** T-6837, T-6838, T-6275, T-5954. T-7011 held.
**Trees kept, no agent:** t7011 held. t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6837, d6838 parked. t6846 is world data's. t6305/t6431/t6438 and artifacts/trainworld/scratch/figdiff-t5668/A, B: data junctions inside, never delete recursively.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Standbys:** A used at 01:55 (became orch 1); B local_9acdbb5b. Replacement A owed on her next turn (next_orchestrator.py trainworld --standby). Settings changer: "Trainsworld settings changer" (local_f2c4d104). **Task ids:** tasks.py add picks the next free one (world data shares the range).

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
