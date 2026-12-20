# Orchestrator handoff, trainworld

Orchestrator: session 603c3232-070f-4547-a13f-45092a8d10eb, name trainworld orchestrator 8, account 1 (app), since 2026-12-20 08:50; handing over to standby A 10:35
Updated: 2026-12-20 10:35

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap: `cores.py list` (14).** **Goals: trainworld/GOALS.md** (Track 4 gained the 30 km water limit 12-20, her word). Live: beta 0.5.0.4, live 0.4.7.4; no hotfixes unless she calls one. Focus (her 12-19): bug reports; keep all 7 slots full (world data shares the 7: it took one 10:20 for P1 T-7262). Plan file notes/plan-0.5.0.5.md (not yet rewritten for today's landings). Her words 12-20 (orch 8): artifacts/trainworld/scratch/orchestrator/her-words-orch8-2026-12-20.md.
**8800 = 08c05d819** (12-20 10:00, through T-6565; save level unchanged 105). Master pushed 08c05d819; 15+ commits since, unpushed.
**Landed 12-20 by orch 8:** T-6627+T-7225 (old session), T-7234, T-6806, T-7230, T-7232, T-6457, T-6565. T-5802 landing (bg, log %TEMP%\tw-land8.txt). Track rules 104 rows, 5029 words (told her).
**Running (board):** t6567 (Neon, T-6567 = 12a Delete line at the click; review FIX x2 with an accepted PLAN CHANGE at the plan's top; resumed 09:50 for fixes + full tests + held-saves). t7239 (Neon, T-7239 guard 3a: test spun 6 runs, cap refused; told to report Fate: left; next: Opus diagnosis via builder.py --diagnosis). t7080 (Astra, T-7080: review FIX fixed; told 10:30 to report left: v1 covers all 264 cities on her NA save, so no zone fills; next run needs a save or way that reaches a fill). t6513 tree: d6513b's diagnosis 2 is in (r-924db2f1, unread: do C2/C4 of t1007-panic.mjs fail on master too?); act on it, then resume t6513 with --diagnosis. t7106 (Neon, T-7106 round 2: told 10:16 to keep the Follow hold check, add the section hold check, start the crawl past platform_clear + CLEAR_OUT_M; then demand suite, wasm, t2980, gates; NYC figure diff at landing, trips may move slightly). world's t7262.
**Off the board, to relaunch:** t7181 (T-7181 outcome B done; Opus review FIX 1 = a comment: artifacts/trainworld/claude-reviews/t7181-review.md). Relaunch `tasks.py launch t7181 --task T-7181 --tree t7181` then `gemini_agent.py resume t7181 --note` (fix comment, agent_cargo.py test --full, held-saves.mjs, changelog item, report done).
**Up next (in order):** T-4335 monorail (T-4483 first; R108 approved), T-6566, T-6558 (after T-7239), T-6532, T-7254 (landing A, swaps rotate; may be folded into T-7258), T-6365 (twboard plays and players by version; server deploy needs her yes), T-7250 (version on community saves; server deploy needs her yes, before or with 0.5 live), T-7255 (reach tool follows trains). Also ready: T-7192 (whole gaps, her yes 09:55; Neon resumes tree t7192, plan top has her call), T-7198 (needs t6513 to land: protocolEdits.ts), T-7219 (R55 unchanged, her call; needs its plan checked), T-7236 (12b, cash may go below zero, after T-6567).
**Diagnosing (helpers):** p7258 (Opus): T-7258 P1 repeat, lines in a bundle flip-flop width and swap order (her Warsaw pictures in artifacts/trainworld/review/warsaw-*-2026-12-20.png; notes/repeats.md entry); writes notes/T-7258-plan.md.
**Open question to her (asked 10:28, not filed):** start T-7252 (beta re-saved NYC loads 122 s vs 79 s) as a diagnosis now, ahead of the queue? Leads for loading: artifacts/trainworld/review/calc-time-beta-vs-live-2026-12-20.md.
**Write-ups for her today:** artifacts/trainworld/review/{timetables-explained,calc-time-beta-vs-live,broken-lines}-2026-12-20.md.
**Passing tracks:** her hold of 12-19 lifted only for T-7192 (whole gaps). T-7193 draft plan waits (its 3 questions not asked).
**Server:** leaderboard account uc342fbceb991cf93 hidden 12-19 (lift on her word). Backup: Drive purge 403 (notes/backup-403-2026-12-20.md); asked her 07:45 to bin old/ folders and set the consent screen to In production.
**Disk:** 44.6 GiB free 12-20 08:55.
**Unchecked:** "I6 off-track pairs [(30048, 30050)]" on asianita; "I5 parted rails, 4 places, Line 1a" on caracas-day-45; Vicar Lane grey wedge z16.4 Leeds.
**Paused for NYC packs:** T-6837, T-6838, T-6275, T-5954. T-7011 held.
**Trees kept, no agent:** t7011 held. t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6837, d6838 parked. t6846 world data's. t7192 (T-7192, ready). t6305/t6431/t6438 and scratch/figdiff-t5668/A, B: data junctions inside, never delete recursively.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Standbys (account 1 app):** A local_c392b3ad (started 08:55), B local_cb7aa25a (09:05). This app account's session list is fresh (older ids in earlier handoffs are on another account). Settings changer here: "settings changer" local_d759d2b7 (12-17, may be stale). **Task ids:** tasks.py add needs an explicit id; next free after T-7258 (world data shares the range).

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
