# Orchestrator handoff, trainworld

Orchestrator: session 33f17184-6eac-4b40-a30c-11cb1b495549, name trainworld orchestrator 8, account 1, since 2026-12-19 08:42
Updated: 2026-12-19 09:35

## Next (one block, rewritten in place; whole file at most 70 lines; history is in git; state only: lessons and rules go in docs/orchestrator/, never here)
**Core cap: `cores.py list` (14).** **Goals: trainworld/GOALS.md.** Live: **beta 0.5.0.4 (published 12-19 ~09:34, R2 prefix 2026-12-19, freeze 20261218-224530, keep released)**, live 0.4.7.4; no hotfixes unless she calls one. tw/rel0504 merged back (5281302fa), tree removed, open-source synced and pushed, `perf_bench published` done, timings row written. next.json holds only next-release items (c842-c850, c852, world data's c853). Plan file for 0.5.0.5: plan0505 helper writing notes/plan-0.5.0.5.md and clearing release-findings.md into tasks (T-7131+).
**Landed 12-19 (orch 8):** T-7113 (bar as narrow as its widest row; rest T-7115), T-6477 (stopped trains lie on their track; c852; R37 words 4839 -> 4840, told her). Earlier today (orch 0 and 4): see git log.
**Running:** t7112 (Neon, T-7112 P1 Berlin turnback repeat, started 09:26, plan notes/T-7112-plan.md + check notes/T-7112-check.md; her day-55/56 saves go into checks/fixtures as stored; held-saves required; then Opus code review at "Code written"). 8800 rebuild on 5281302fa running (snap8800, log scratch snapbuild.log). Helpers: p7114 (Opus plan, T-7114 sharp station at a split: limit, message, rule row to her before build), d7103 (Opus design, T-7103 unroutable slots without a capped search, picks stay master's), d7129 (Opus diagnosis, T-7129 game slower after years of game time), plan0505 (Sonnet). t7110 (Neon, joint_gravity): keep tree until world data's real-unit verdict after the US solve (started 09:23 on her word, ~4.5 h, 6 cores; world data tells us when done).
**Next:** T-7112's review and landing. T-7114 and T-7103 from their plans (Up next is short: plan T-4335, T-2714, T-3850 too). T-7106 (Y terminus holds) diagnosis. T-6959 2b waits on T-7112 (both hold stubturn.rs). T-7117, T-7128 after T-7112. New player bugs from her sweep: T-7118 (P1, joined track says no route, a repeat: needs a player's save), T-7121 (P1, save returns to menu), T-7119, T-7120, T-7122, T-7124 (P2), T-7123, T-7125-T-7127 (P3). T-6365 (plays by version on twstats; her 12-19 again, not urgent; needs a server deploy). NYC figure diffs owed when the US solve ends: T-7005, T-6488, T-7076, T-7078, T-6545.
**Disk:** 61 GB free after disk1219 (builds and scratch pack copies are mostly hard links; notes/T-4088.md). Ask a-2026-12-19-6 (hiberfil/caches) open.
**8800:** rebuilding on 5281302fa (master after the 0.5.0.4 merge): tell her when ready, with what to try (narrower bar, stopped trains at a terminus).
**Model split:** sim/ to Neon; app to Astra (its 5-hour window was 93% at 08:50, resets 18:22: app work to Neon until then).
**Her open asks:** a-48, a-49 (T-7067 menus), a-2026-12-19-3 (T-7087 crossover Traffic width), a-2026-12-19-4 (R17 one platform on a two-way track), a-2026-12-19-5 (t6979 views), a-2026-12-19-6 (disk). The 04:00 backup failed at the Drive step (rclone can't reach gdrive: likely her login; told her).
**Master findings:** Vicar Lane grey wedge z16.4 Leeds (scratch/t6998/crop-vicar-16.4.png), recheck on the new 8800.
**Unchecked:** "I6 off-track pairs [(30048, 30050)]" on asianita; "I5 parted rails, 4 places, Line 1a" on caracas-day-45. Old saves: chase only if a current-build save shows them.
**Worth filing:** perf_bench build of a commit copies the main tree's uncommitted game json (+main-json).
**PRs (her 12-17: no added complexity, no design changes):** #57's parts close at the next sync with a link (synced 12-19: close them).
**Paused for NYC packs:** T-6837, T-6838, T-6275, T-5954. T-7011 held.
**Trees kept, no agent:** t7011 held. t6366 paused (hers). t5900 holds the 0.4.7.4 backport. t6837, d6838 parked. t6846 is world data's. t6305/t6431/t6438 and artifacts/trainworld/scratch/figdiff-t5668/A, B: data junctions inside, never delete recursively.
**Never kill:** serve.py (8800), rebuildq.py run. **Uncommitted on purpose:** TODO.md (hers), notes/asks-log.jsonl, notes/board-live.json, notes/orch-messages.jsonl, notes/agent-rounds.json, changelog/roadmap.json, .claude/settings.json, app/src/game/{local-splits,market-rows,registry,zone-aliases,zone-names}.json, pipeline/{world_plan,borders}.json, notes/T-4214.md.
**Standbys:** local_2e2b2a86 (B), local_43914db0 (started 09:10, takes A). Message by id; check `list_sessions` titles. Settings changer: session titled "Trainsworld settings changer" (local_f2c4d104). **Task ids:** next free T-7141 (world data shares the range).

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
