# Orchestrator handoff, trainworld world data

Orchestrator: session 3b9043a9-338c-4af7-b7b3-2cb49e191d2c, name world data orch 23, account 1, since 2026-12-09 23:45
Updated: 2026-12-10 17:20 (local clock, UTC-5)

The world-data orchestrator's file (her 12-07 21:16). What it owns: docs/orchestrator.md "World-data orchestrator" and
docs/orchestrator-world.md. Start: `/takeover trainworld world`. Live state: `venv\Scripts\python.exe trainworld/tools/handoff.py status`
(run it once after any resume or takeover so queue and worker messages reach you), `tools/rebuildq.py status`.
Main orchestrator now: **trainworld orchestrator 16** (local_12494a31-66d9-4c14-a354-c3bf0ea09be2).
Older history: git log of this file; 12-09 entries in notes/archive/handoff-world-to-2026-12-09-2340.md.

## Next
1. **Queue (running).** t5609-iq started 16:43 (Iraq + all of Australia, 67 rows: widened 16:45 by cis cln daw lnc mck per
   roc, the AU packs whose res-9 copies the 12-07 wipe took; the 15:41 rerun faulted at Cairns-Mackay-Townsville's undo;
   Iraq's join already passed then). Retries Whyalla (why) under the new 2 km commute floor. When it ships: drop
   t4876-mel (folded into it); T-4686 can close (Australia shipped). After it, in file order: t4823-kg, t3033-bd-plan and
   the bd waves (T-6050), t2869-jak, then the Dagestan waves (t3033-ru-plan, -w1, -w1b, -w2) and t2297-ru-plan, t2297-ru
   (Russia's 61-row census rebuild, about 5 h, its join is Russia's one join; iss and okt should gate under 0.35).
   Look at every run at about 5 min and 2 h; diagnose any step over an hour (orchestrator-world.md Runs).
2. **Cores.** `world_cores` in notes/rebuildq.json is **4** since 16:55 (her rule: 6 when nothing of mine runs beside the
   queue, 4 when builders or reviews need 2). Set it back to 6 before Russia once T-5885, T-5779 and T-5933 have landed:
   `venv\Scripts\python.exe -I artifacts/trainworld/scratch/orchestrator/world_cores.py set 6`, then `rebuildq.py check`.
   Jobs with {cores} and no own "cores" take it; a running job keeps what it claimed.
3. **Builders (Neon, world-tooling; her 16:38 "if any would benefit what we're doing now substantially we can start them").**
   Each: read the report (reports.py), Opus review (Agent tool, read-only, like artifacts/trainworld/t5725/opus-review.md),
   fixes by `gemini_agent.py resume`, ruff, then `agent-tree.mjs finish <tree> ... --change tooling` BETWEEN queue jobs
   (all three change files the live run uses: `rebuildq.py stop`, wait for the job's end, land, restart the runner).
   - **t5885** (T-5885, gate's browser check needs nothing from 8800; city-browser.mjs). Told to wait inside the world
     pool for 2 cores; if still waiting at 17:45 it stops and leaves its mcu browser run for the orchestrator.
   - **t5779** (T-5779 with T-943, T-968: register's zone_summary and market_zones over the job's cores; ~25 min off
     every join). Plan notes/T-5779-plan.md + its check. The watch flagged edits to zones.py and market_zones.py outside
     its declared functions: expected (the pool rule); its report owes one line on why. After landing, time the next
     join's join.market.log against 36.6 and 40.2 min.
   - **T-5933** (P1, res-9 and pair files to data/built/res9 and data/built/pairs behind pipeline/built_dirs.py): plan
     notes/T-5933-plan.md + check, brief artifacts/trainworld/t5933/brief.md. **Launch after t5779 lands** (both touch
     light_pass.py and market_zones.py): `tasks.py launch t5933 --task T-5933 --tree t5933 --model gemini-4-neon-medium
     --files <the plan's 25 files, light_pass.py#id_lists#__init__#backup>` then `gemini_agent.py start t5933 --brief ...
     --task T-5933 --tree t5933 --new-tree`. Landing order (plan's check section): rebuildq stop, land (code refuses to run
     until moved), clear T-5933's taking mark, queue job t5933-move at the top under the packs lock, restart the runner.
     Expect one board "missing: data/work lost about 2 GB" line after the move (planned).
4. **Res-9 widening holds (daytime planning).** First builds after released plan edits are held until widened to their
   whole solve units: t5571-in-w1, t5571-in-vns-w1, t5571-bo-w1, t5571-pk-w1, t5571-kh-build (fold with t2107-kh),
   t3375-kyi (29 members), t4687-pe-build (widen to every PE row, --rebuild). Same for every t4876-* and T-6051..T-6055
   wave whose hold names res9. Rule: a rebuild takes every row of its solve unit that has no res-9 copy
   (au_gap.py-style check: registry country packs vs data/work/res9).
5. **Smaller, open:** T-2108 close after `admin_totals.py jobs NZ` vs notes/T-2108.md's dry table; T-6056 (PH census
   redo on the new PH row ids, t2106-ph-plan / t2106-ph held); szo's WARN pop_vs_ghsl_other 1.78 (did it predate the
   rebuild?); t4562-ankara needs its setup_sim.py copy before lifting; t4876-bit's hold is stale (plan lock free since
   12-08: check its unit for res-9 before lifting); T-6033 (worldwide exclaves) plan later; T-6047 after release work.
6. **Freeze:** each freeze carries rows still rebuilding (freeze.py list): not publishable until they ship. Deploy is
   hers ("not today probably" 12-10 09:20).

## Her words (12-10, standing; older ones live in DECISIONS, docs and tasks)
- 16:40 "relax this check from 3km to 2km so we stop running into it" -> pack_gate mean_commute_km floor 2 (DECISIONS).
- 16:05 "make this a more dynamic process ... 6 if u dont think ull want to run anything else in parallel, and 4 if u think
  u might want to use the 2 for something else" -> T-6083 world_cores (orchestrator-world.md "6 cores").
- 16:05 "start 8800 through the same launcher the queu uses" -> T-6084: tools/ops/restart_serve.py is the way (WMI,
  outside any session; log artifacts/trainworld/ops/serve-8800.log). 8800 died at ~15:29 because an earlier restart was
  tied to a session the app unloaded.
- 16:38 (via orch 16) prune and start world-tooling work: done 16:45 (review
  artifacts/trainworld/review/world-tooling-review-2026-12-10.md; 13 closed, 3 started, kept T-5712, T-5767, T-5810, T-6012).
- 14:30 resort towns' weekend lift: "cool" (every resort zone at the touristiness cap; my call to keep it).
- 11:15 OSM download cap 15 GB; a failed queue job whose rows shipped another way leaves the queue (orchestrator-world.md).
- 09:00 top_zone_jobs_share fails over 0.35 (DECISIONS); Russia census "looks fine", runs tonight; runs get looks at
  5 min and 2 h; split umbrella tasks per country.
- 12-09 16:00 "you're supposed to not automatically file tooling tasks without confirming with me." Her asks lift it.
- 12-09 Tooling freeze to 12-14 except what she asks for or what closes a real data-loss risk.

## From trainworld
Hand-overs from the trainworld orchestrator; delete a line once acted on.

## Only a person knows
- Persistent, don't kill: the queue runner (`rebuildq.py run`, started 16:42 via start_hidden on
  artifacts/trainworld/scratch/orchestrator/rebuildq-run-8800.cmd, cmd pid 15172; restart the same way, which clears
  STOP) and serve.py on 8800 (pid 28960 under WmiPrvSE; restart only with tools/ops/restart_serve.py).
- Scratch scripts for successors in artifacts/trainworld/scratch/orchestrator/: world_cores.py (`set N`; `strip` was the
  one-time switch, done), stage_blocks.py / stage_archive.py (commit only your own TASKS.md and ARCHIVE.md lines when
  others' are uncommitted: they read the working copy with universal newlines; then a plain `git commit`, never
  `git commit -- <paths>`, which takes the whole working file).
- Uncommitted on purpose: `pipeline/{world_plan,borders}.json` and the files runs write in `app/src/game/`
  (`local-splits`, `market-rows`, `registry`, `zone-aliases`, `zone-names`.json).
- The joint-file rebuild scripts and pristine staged copy (1.1 GB): artifacts/trainworld/scratch/orchestrator/
  (`rebuild_joint_files.py`, `dry_check.py`, `staging/`).
- World standbys: A local_76145ea6 asked to take over 17:20 (so it is the new orchestrator); B local_326a8e1e-219c-41c3-baad-abc877b7856d remains; a replacement standby is a card for her (task_bca94c9d: the app refused to start it on a queue-message turn). Message by
  session id; idle ones are unloaded and wake on a message).
