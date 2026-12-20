# Orchestrator handoff, trainworld

Orchestrator: session e919d5fa-0e47-45d9-98ab-a78bc2789039, name trainworld orchestrator 20, account 1, since 2026-12-19 20:12
Updated: 2026-12-19 20:12

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap: `cores.py list` (14).** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.4, live 0.4.7.4; no hotfixes unless she calls one. Focus (her 12-19): bug reports; keep all 7 slots full. Plan file notes/plan-0.5.0.5.md is behind today's work: rewrite it in place. Her words today: artifacts/trainworld/scratch/orchestrator/her-words-orch{4,8,10,12,17}-2026-12-19.md. She is home since ~20:00.
**Landed today since 17:23:** T-7053 (orch 20), T-7167, T-7141, T-7149 (rest T-7182), T-7170, T-7118 L2, T-7120 (rest T-7180/T-7181), T-7122 (rest T-7184), T-7169, T-7119 (rest T-7185/T-7186), T-7051, T-7187; T-7177 closed. NYC figure diffs across T-7118 and T-7119: unchanged. 8800 = 1d08e64c4 on freeze 20261219-185611 (master's game json matched no freeze); rebuild after the next round.
**Building:** t7162 (Neon; close check refused: wrong-way refusal must be up front on every line, resumed; land --task T-7162 --change feature), t7183 (Neon, L1 redone after review; land --rest T-7188,T-7189), t7180 (Neon, riders obey edge uses; fixing review finding: return-only stops; then full tests), t7186 (Neon, one-way passing tracks; context.json held by t7162, told to edit last), t7161 (Neon), t7185 (Neon, overtakes; test change approved at its plan top; ack a-62 yes). Slot 7 free: nothing planned is startable until t7162 lands; planners (Opus helpers) running for T-7190, T-7192, T-7191.
**Up next:** T-7165, T-7146, T-7026 (all wait on t7162's stop-click and i18n files). T-7188 after T-7183 (plan: T-7183-plan.md L2, checked). After T-7185: T-7192 (train-count lines overtake both ways), T-7193 (ON HOLD: her 20:15 doubt, "it seems hard"; orch 17 recommended waiting for T-7185 and asked her hold or close; no plan until she answers), T-7194 (re-route old saves at load, only if cheap: her words), all need plans.
**Need plans:** T-7191 (busway upkeep share + bus tool, her yes), T-7190 (delete leaves path-edge-missing), T-7189, T-7182 (after T-7183). T-7184 and T-7181 need the reporters' saves. T-7171, T-7125 need saves.
**Waiting on her:** asks.py list (a-48..a-56 from orch 12/14). T-7140 waits a-52; T-7174 waits a-53 and T-7188; T-7168 waits a-56. Not yet told her: T-7176 changes her T-5348 Layout 4 (told 18:45).
**Passing tracks:** notes/passing-tracks-sweep-2026-12-19.md is the picture of player complaints and what's left.
**Server:** leaderboard account uc342fbceb991cf93 hidden 12-19 (notes/leaderboard-outlier-2026-12-19.md); lift on her word. Drive backup failed at 04:00 12-19 (root directory ID); re-signed 12-19, check the next 04:00 run.
**Disk:** 59 GB free 12-19 10:53. Next to go: publish/2026-12-19 (3.4 GB) once 0.5.0.4 is settled (notes/T-4088.md).
**Unchecked:** "I6 off-track pairs [(30048, 30050)]" on asianita; "I5 parted rails, 4 places, Line 1a" on caracas-day-45; Vicar Lane grey wedge z16.4 Leeds.
**Paused for NYC packs:** T-6837, T-6838, T-6275, T-5954. T-7011 held.
**Trees kept, no agent:** t7011 held. t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6837, d6838 parked. t6846 is world data's. t6305/t6431/t6438 and artifacts/trainworld/scratch/figdiff-t5668/A, B: data junctions inside, never delete recursively.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Standbys:** A used by orch 20 at 20:12; B is local_9acdbb5b. Start a new A on her next turn (next_orchestrator.py trainworld --standby). Settings changer: "Trainsworld settings changer" (local_f2c4d104). **Task ids:** next free T-7195 (world data shares the range).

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
