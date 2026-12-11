# Orchestrator handoff, trainworld world data

Orchestrator: session 7923f3b7-720e-45d4-b548-ba5bac2bffb0, name world data orch 17, account 1, since 2026-12-10 17:01
Updated: 2026-12-10 18:10 (local clock, UTC-5)

Rules: docs/orchestrator-world.md (lasting habits go there, never here). Start: `/takeover trainworld world`. Live state:
`venv\Scripts\python.exe trainworld/tools/handoff.py status` (run once after any resume or takeover so queue and worker
messages reach you), `tools/rebuildq.py status`. Main orchestrator: **trainworld orchestrator 20** (since ~20:10; orch 18 done).
Older history: git log of this file.

## Running workers (one line each)
- T-6105's code landed 20:47 (4950af1fa); queue job t6105-qld (Cairns, Mackay, Australia's join) running since 21:57.
  When it ships: `tasks.py done T-6105`, remove t5609-iq's failed record from notes/rebuildq.json.
- T-5779 landed 21:55 (24685e390). Time the next join's join.market.log against 36.6 and 40.2 min.
- t5933 (T-5933, Neon, started 21:59): res-9 and pair files to data/built/. Opus review, then land BETWEEN queue jobs:
  rebuildq stop, land (code refuses to run until moved), clear its taking mark, queue t5933-move at the top under the
  packs lock, restart the runner. One board "missing: data/work lost about 2 GB" line after is planned.

## Next
1. **Queue (runner restarted 21:57, pid 29432).** Iraq and Australia shipped 20:07 (Mackay rebuilds in t6105-qld);
   Kyrgyzstan shipped 20:4x. After t6105-qld: t3033-bd-plan and the bd waves (T-6050), t2869-jak, the Dagestan waves
   (t3033-ru-plan, -w1, -w1b, -w2), t2297-ru-plan, t2297-ru (Russia's 61-row census rebuild, about 5 h; iss and okt
   should gate under 0.35). Look at every run at 5 min and 2 h.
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
8. **Standbys:** world data B (local_326a8e1e-219c-41c3-baad-abc877b7856d) and a new one started 19:07
   (local_3cbe29a4-591e-466d-aa8b-e48272282163, takes the free A name). Orch 23's old card task_bca94c9d is now unneeded.

## From trainworld
Hand-overs from the trainworld orchestrator; delete a line once acted on.

## Only a person knows
- Persistent, don't kill: the queue runner (`rebuildq.py run`, started 21:57 via start_hidden on
  artifacts/trainworld/scratch/orchestrator/rebuildq-run-8800.cmd, cmd pid 29432; restart the same way, which clears
  STOP) and serve.py on 8800 (pid 28960 under WmiPrvSE; restart only with tools/ops/restart_serve.py).
- Uncommitted on purpose: `pipeline/{world_plan,borders}.json` and the files runs write in `app/src/game/`
  (`local-splits`, `market-rows`, `registry`, `zone-aliases`, `zone-names`.json).
- Scratch for successors in artifacts/trainworld/scratch/orchestrator/: world_cores.py, stage_blocks.py /
  stage_archive.py, the joint-file rebuild scripts and pristine staged copy (`rebuild_joint_files.py`, `dry_check.py`,
  `staging/`, 1.1 GB).
