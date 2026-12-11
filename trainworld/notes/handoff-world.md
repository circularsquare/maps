# Orchestrator handoff, trainworld world data

Orchestrator: session 7923f3b7-720e-45d4-b548-ba5bac2bffb0, name world data orch 17, account 1, since 2026-12-10 17:01
Updated: 2026-12-10 18:10 (local clock, UTC-5)

Rules: docs/orchestrator-world.md (lasting habits go there, never here). Start: `/takeover trainworld world`. Live state:
`venv\Scripts\python.exe trainworld/tools/handoff.py status` (run once after any resume or takeover so queue and worker
messages reach you), `tools/rebuildq.py status`. Main orchestrator: **trainworld orchestrator 8** (since ~08:00 12-11; was standby A).
Older history: git log of this file.

## Running workers (one line each)
- T-6105 done: Cairns and Mackay shipped 23:08 (t6105-qld); t5609-iq's record removed. T-5779's first join: 30.8 min
  join and market on 4 cores (36.6 and 40.2 before).
- T-5933 landed 00:15 (dab7d95f3); t5933-move ran 00:16 (live res9 1,530 files, pairs 424, 0 left in data/work).
  Left (T-5933 open): closure deletes the guard in built_dirs.py and notes/T-5933/move.py; Russia's solve_region job.
- world_cores 6 since 00:18. Her 12-11: no night rule. Every job "when": "any"; t4823-th and t4823-vn run after t2297-ru.
- T-6125 landed 00:49 (184bf8e3c): no night rule in rebuildq.py, "when" keys stripped, DECISIONS updated. Runner
  restarted on it 00:57 (cmd pid 14372).
- 02:08 t2297-ru-plan failed: urb, khy, boy are Dagestan-wave rows (gated, no join) AND census rows; plan_edit and
  --rebuild refuse gated rows. Added t3033-ru-join (Russia's join now, ~1 h), t2297-ru-plan after it (forgotten, so
  it reruns), then t2297-ru (~5 h). Cost: one extra Russia join. Tell her (her 12-10 fold rule missed this overlap).
- 03:16 t3033-bd-w2 (Cumilla) faulted at cha-bd's join: members without res-9 copies (missed widening). Held; runner
  restarted 03:17 (cmd pid 9100), t3033-ru-join running. Res-9 gaps (artifacts/trainworld/scratch/resgap/
  resgap-2026-12-11.md): ru-join, t2297-ru, th, vn clean; bd-w2 widened to all 141 BD rows, after t2297-ru (~10 h);
  t2869-jak held (143 missing; widening needs png before tak, daytime planning); t4687-pe-build widens to every PE row
  after its replan (ids change).
- 04:50 t3033-ru-join: Dagestan rows SHIPPED, but market_drives build failed (IndexError 153 in write_table): routed
  drives table not rebuilt, new zones use the drive rule. Record removed, t2297-ru-plan now after t3033-ru-w2 and
  running. Cause: ksu's cached search of jac holds detours for jac's old zones; stale() skips pairs past 400 km
  (diagnosis artifacts/t6130/T-6130-diagnosis.md). t2297-ru WILL hit it at its end. T-6130 landed 05:02 (a3fd07fc0,
  mid-run on purpose: t2297-ru's market_drives step at its end runs as a fresh python and takes the fix). If that step
  fails anyway: `world_run.py step market_drives build`.
- 09:02 Russia's census rebuild SHIPPED (61 rows, iss and okt too; drives table ok with T-6130). T-2297 and T-3033
  closed. Thailand next (~5.5 h), then Vietnam (~7.5 h), then Bangladesh (141 rows, ~10 h).
- Her 09:15: publish maybe this evening; she accepts Bangladesh's Feni Sadar hole ("im fine shipping with a 130k
  hole"), no restore. Told orch 8: publish from freeze 20261211-090028.
- 05:05 t4687-pe-replan ran (no night rule now): it retired 22 of Peru's shipped zones, the dry run said 8. Nothing
  shipped; t4687-pe-build held with the details. Daytime: read-only diagnosis of why, then her call if it stands.
- 05:07 t3375-ua-plan done; t3375-kyi stays held (widen to Ukraine's unit, 29 without res-9).
- 00:18 t3033-ru-w1 (Dagestan wave 1) running; look at 5 min and 2 h.
- t5933 (T-5933, Neon, started 21:59): res-9 and pair files to data/built/. Reported 22:4x (r-53a0ac64: 280 tests ok,
  move.py --dry clean). Opus review: fix then land (artifacts/trainworld/t5933/opus-review.md); findings 1-4 fixed
  (r-11d34eb5, 281 tests, crash-rerun rehearsed). READY. Runner STOP set 22:30; t5933-move queued at the top (blocked
  on T-5933's taking mark). When t6105-qld ends: `agent-tree.mjs finish t5933 ... --left T-5933 "<closure: delete the
  guard and move.py; Russia's solve_region job>" --change tooling` (clears the mark), restart the runner (t5933-move
  runs first). One board "missing: data/work lost about 2 GB" line after is planned.

## Next
1. **Queue (runner restarted 21:57, pid 29432).** Iraq and Australia shipped 20:07 (Mackay rebuilds in t6105-qld);
   Kyrgyzstan shipped 20:4x. After t6105-qld: t3033-bd-plan and the bd waves (T-6050), t2869-jak, the Dagestan waves
   (-w1, -w1b, -w2; ru-plan done), t2297-ru-plan, t2297-ru (Russia's 61-row census rebuild, about 5 h; iss and okt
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
- Persistent, don't kill: the queue runner (`rebuildq.py run`, started 00:57 via start_hidden on
  artifacts/trainworld/scratch/orchestrator/rebuildq-run-8800.cmd, cmd pid 14372; restart the same way, which clears
  STOP) and serve.py on 8800 (pid 28960 under WmiPrvSE; restart only with tools/ops/restart_serve.py).
- Uncommitted on purpose: `pipeline/{world_plan,borders}.json` and the files runs write in `app/src/game/`
  (`local-splits`, `market-rows`, `registry`, `zone-aliases`, `zone-names`.json).
- Scratch for successors in artifacts/trainworld/scratch/orchestrator/: world_cores.py, stage_blocks.py /
  stage_archive.py, the joint-file rebuild scripts and pristine staged copy (`rebuild_joint_files.py`, `dry_check.py`,
  `staging/`, 1.1 GB).
