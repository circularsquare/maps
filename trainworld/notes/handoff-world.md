# Orchestrator handoff, trainworld world data

Orchestrator: session 7923f3b7-720e-45d4-b548-ba5bac2bffb0, name world data orch 17, account 1, since 2026-12-10 17:01
Updated: 2026-12-10 18:10 (local clock, UTC-5)

Rules: docs/orchestrator-world.md (lasting habits go there, never here). Start: `/takeover trainworld world`. Live state:
`venv\Scripts\python.exe trainworld/tools/handoff.py status` (run once after any resume or takeover so queue and worker
messages reach you), `tools/rebuildq.py status`. Main orchestrator: **trainworld orchestrator 18** (local_a3f2ed25).
Older history: git log of this file.

## Running workers (one line each)
- t5779 (T-5779, Neon, off the board): code done and reviewed (artifacts/trainworld/t5779/opus-review.md, fixes in).
  Left: `artifacts/trainworld/scratch/t5779/check_local_trips.py` on 6 world cores, then land between queue jobs.

## Next
1. **Queue (running).** t5609-iq since 16:43 (Iraq + all of Australia, 67 rows; retries Whyalla under the 2 km commute
   floor). Look at 18:45 (2 h; a wakeup is set). When it ships: drop t4876-mel (folded in); close T-4686 (Australia
   shipped). Then in file order: t4823-kg, t3033-bd-plan and the bd waves (T-6050), t2869-jak, the Dagestan waves
   (t3033-ru-plan, -w1, -w1b, -w2), t2297-ru-plan, t2297-ru (Russia's 61-row census rebuild, about 5 h; iss and okt
   should gate under 0.35).
2. **Between t5609-iq and t4823-kg:** `rebuildq.py stop`, run t5779's check (claim 6 `--pool world`), land T-5779
   (`agent-tree.mjs finish t5779 ... --change tooling`), restart the runner. Then time the next join's join.market.log
   against 36.6 and 40.2 min.
3. **T-5933** (P1, res-9 and pair files to data/built/ behind pipeline/built_dirs.py): launch after T-5779 lands (both
   touch light_pass.py and market_zones.py). Plan notes/T-5933-plan.md + check, brief artifacts/trainworld/t5933/brief.md.
   `tasks.py launch t5933 --task T-5933 --tree t5933 --model gemini-4-neon-medium --files <the plan's 25 files,
   light_pass.py#id_lists#__init__#backup>`, then `gemini_agent.py start t5933 --brief ... --task T-5933 --tree t5933
   --new-tree`. Landing (plan's check section): rebuildq stop, land, clear its taking mark, queue t5933-move at the top
   under the packs lock, restart the runner. One board "missing: data/work lost about 2 GB" line after is planned.
4. **Cores.** `world_cores` is 4 (notes/rebuildq.json). Back to 6 before Russia once T-5779 and T-5933 have landed:
   `venv\Scripts\python.exe -I artifacts/trainworld/scratch/orchestrator/world_cores.py set 6`, then `rebuildq.py check`.
5. **Res-9 widening holds (daytime planning).** Held until widened to their whole solve units: t5571-in-w1,
   t5571-in-vns-w1, t5571-bo-w1, t5571-pk-w1, t5571-kh-build (fold with t2107-kh), t3375-kyi (29 members),
   t4687-pe-build (every PE row, --rebuild), and every t4876-* and T-6051..T-6055 wave whose hold names res9.
6. **Smaller, open:** T-2108 close after `admin_totals.py jobs NZ` vs notes/T-2108.md's dry table; T-6056 (PH census
   redo on the new PH row ids); szo's WARN pop_vs_ghsl_other 1.78 (did it predate the rebuild?); t4562-ankara needs its
   setup_sim.py copy before lifting; t4876-bit's hold is stale (check its unit for res-9 before lifting); T-6033
   (worldwide exclaves) plan later; T-6047 after release work.
7. **Freeze:** each freeze carries rows still rebuilding (freeze.py list): not publishable until they ship. Deploy is hers.
8. **Standby:** world data B (local_326a8e1e-219c-41c3-baad-abc877b7856d) is the only one. Her card task_bca94c9d
   proposes a replacement (not re-asked); on a turn she begins, start one (`next_orchestrator.py trainworld --role world
   --standby`) if `list_sessions` still shows fewer than two.

## From trainworld
Hand-overs from the trainworld orchestrator; delete a line once acted on.

## Only a person knows
- Persistent, don't kill: the queue runner (`rebuildq.py run`, started 16:42 via start_hidden on
  artifacts/trainworld/scratch/orchestrator/rebuildq-run-8800.cmd, cmd pid 15172; restart the same way, which clears
  STOP) and serve.py on 8800 (pid 28960 under WmiPrvSE; restart only with tools/ops/restart_serve.py).
- Uncommitted on purpose: `pipeline/{world_plan,borders}.json` and the files runs write in `app/src/game/`
  (`local-splits`, `market-rows`, `registry`, `zone-aliases`, `zone-names`.json).
- Scratch for successors in artifacts/trainworld/scratch/orchestrator/: world_cores.py, stage_blocks.py /
  stage_archive.py, the joint-file rebuild scripts and pristine staged copy (`rebuild_joint_files.py`, `dry_check.py`,
  `staging/`, 1.1 GB).
