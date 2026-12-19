# Orchestrator handoff, trainworld

Orchestrator: session 68255df1-ed88-43a3-86cf-ca21cefed90d, name trainworld orchestrator 17, account 1, since 2026-12-19 17:23
Updated: 2026-12-19 17:23

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap: `cores.py list` (14).** **Goals: trainworld/GOALS.md.** Live: beta 0.5.0.4, live 0.4.7.4; no hotfixes unless she calls one. Focus (her 12-19): bug reports. Plan file notes/plan-0.5.0.5.md is behind today's work: rewrite it in place. Her words today: artifacts/trainworld/scratch/orchestrator/her-words-orch{4,8,10,12}-2026-12-19.md. She is out a few hours from 14:30; keep all 7 slots full (docs/orchestrator.md, her 12-19).
**Landed by orch 14:** T-7172, T-7155, T-7166, T-7117, T-7118 (L1; left: wider meets narrower), T-7148, T-7136 (NYC bench clean: trips -10%, bytes -10%), T-7156 (left: two small Tashkent banners; Warsaw unchanged, T-7174's), T-7124, T-7175 (R107 added, 104 rows). 8800 at the 13:20 build: rebuild now (many landings); her Warsaw look-again waits for T-7174, not T-7156.
**Also landed by orch 14 after 16:29:** T-7110, T-7173 (L1; left: fix the source twstats names), T-7176, T-7152, T-7160. 8800 still at the 13:20 build: rebuild once these finishes are in (publish.md).
**Landing (background, orch 14 started them; the successor checks each log and re-runs a refused one):** t7177 (left: T-7139 timing run), t7151, t7179, t7156c (left: Tashkent z15-16 drawn gaps, for T-7174) in artifacts/trainworld/scratch/orchestrator/finish-<tree>.log.
**Building (Neon; Astra back 18:22):** t7162 (an exact stop click never refused for no route; flips the tests her rule changes); t7170 and t7141 (orch 17, trivial UI). T-7146 briefed (brief-t7146.md/.launch.txt), launch refused until t7151 lands (en.json, context.json).
**Planning (orch 17, Opus helpers, then a Neon plan check each):** T-7165, T-7119, T-7120, T-7122, T-7149, T-7167, T-7118 L2 (notes/T-7118-L2-plan.md). Watch's chain heads T-4335, T-2714, T-3850 left unplanned: P3, held or world data's, while bug reports are the focus.
**Up next:** T-7165 and T-7163 after T-7162. T-7140 planned + checked, waits on her a-2026-12-19-52. T-7174 L2 waits on her a-2026-12-19-53 (its L1 is T-7179, landing). T-7168 planned (notes/T-7168-plan.md), waits on her a-2026-12-19-56 (A or B; first look at the report's picture with tools/ops/feedback.py 1797591059-b06e3a0e --shot). After T-7177 lands: a Sonnet bench builder runs T-7139's NYC edit_bench (dists m-t7139base, t7139-bench).
**Waiting on her:** a-2026-12-19-48 (T-7128 + R55); a-49 (T-7151 extras); a-50 (weekday move past midnight bug: refuse or keep clear); a-53 (T-7174 R39 + look); a-52 (T-7140 shared set); a-55 (Seoul search cap; T-7103 open only for it, close if she keeps the cap); a-56 (T-7168 A or B). Not yet told her (in no message she saw while out): T-7176 changes her T-5348 Layout 4 (tails two-way now also make the middle two-way; one step restores it).
**Owed:** T-7139's NYC edit timing: T-7177 (edit_bench can't open its own line EB1; maybe T-7142's 50-line cap) needs a diagnosis/fix first. T-7167: until it lands, read workers' agy.log ages every 40 min. A T-7176 follow-up to file: scissors crossovers on doubles still stop a set way (notes/T-7176-plan.md "Not asked for").
**Need plans:** T-7161 (diagnosis first), T-7168-T-7171 (feedback sweep 12-19, notes/feedback-sweep-2026-12-19.md), T-7156 rest (check banners on master first), T-7118 L2.
**Server:** leaderboard account uc342fbceb991cf93 hidden 12-19 (notes/leaderboard-outlier-2026-12-19.md); lift on her word. Drive backup re-signed 12-19, next run 04:00.
**Disk:** 59 GB free 12-19 10:53. Next to go: publish/2026-12-19 (3.4 GB) once 0.5.0.4 is settled (notes/T-4088.md).
**Unchecked:** "I6 off-track pairs [(30048, 30050)]" on asianita; "I5 parted rails, 4 places, Line 1a" on caracas-day-45; Vicar Lane grey wedge z16.4 Leeds.
**Paused for NYC packs:** T-6837, T-6838, T-6275, T-5954. T-7011 held.
**Trees kept, no agent:** t7011 held. t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6837, d6838 parked. t6846 is world data's. t6305/t6431/t6438 and artifacts/trainworld/scratch/figdiff-t5668/A, B: data junctions inside, never delete recursively. fdy (detached, orch 10's figdiff): remove after reading its diff.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Standbys:** none left after this handover (A used by orch 14, B by its successor): start two on her next turn (next_orchestrator.py trainworld --standby). Settings changer: "Trainsworld settings changer" (local_f2c4d104). **Task ids:** next free T-7178 (world data shares the range).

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
