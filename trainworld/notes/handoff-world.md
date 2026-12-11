# Orchestrator handoff, trainworld world data

Orchestrator: session 7923f3b7-720e-45d4-b548-ba5bac2bffb0, name world data orch 17, account 1, since 2026-12-10 17:01
Updated: 2026-12-11 09:50 (local clock, UTC-5); orch 17 is past 500k and handing over now.

Rules: docs/orchestrator-world.md (lasting habits go there, never here). Start: `/takeover trainworld world`. Live state:
`venv\Scripts\python.exe trainworld/tools/handoff.py status` (run once after any resume or takeover so queue and worker
messages reach you), `tools/rebuildq.py status`. Main orchestrator: **trainworld orchestrator 8** (since ~08:00 12-11).
Older history: git log of this file (12-10 17:01 to 12-11 09:50: orch 17's night).

## Running workers (one line each)
- None. Queue: t4823-th (Thailand, 67 rows on the 2010 census, ~5.5 h) started ~09:05.

## Next
1. **Queue order:** t4823-th, t4823-vn (Vietnam, ~7.5 h), t3033-bd-w2 (Bangladesh, all 141 rows, ~10 h, after
   t2297-ru which shipped). Look at each run at 5 min and 2 h; any step over an hour gets a read-only diagnosis.
2. **T-6160 (P1, her 12-11 ~09:40 "ok, lets do drive backup"):** nightly hard-link snapshot of data/packs, data/built
   (minus data/built/solve), hand-fetched raw sources and the uncommitted run files (pipeline/world_plan.json,
   borders.json), keep 7, newest synced to her Google Drive by rclone. Needs a plan + Neon check, then a Neon build
   (tooling) with an Opus review. She does rclone's one-time Google sign-in: give her the exact command when ready.
   She asked "we dont need to back up any code things cuz those are on github right?": orch 17 answered yes for
   committed code, but the run-written files kept uncommitted (list below) are not on GitHub, so they are in the backup.
3. **Publish maybe this evening (her 09:15):** told orch 8 to use freeze 20261211-090028 (publishable). She accepts
   Bangladesh's Feni Sadar hole (in no zone until t3033-bd-w2 ships). Later freezes carry TH/VN/BD rows.
4. **Peru (held):** t4687-pe-replan ran 05:05 and retired 22 shipped zones (its dry run said 8). Read-only diagnosis
   of why first; if it stands, a retire job (notes/T-4686/kit/retire.py, 22 old ids with successors) then the build
   in the form written in t4687-pe-build's hold. Bring it to her if anything looks off.
5. **Res-9 widening (daytime planning):** t2869-jak (sur-id, 143 without copies; png must build before tak),
   t3375-kyi (29), t5571-in-w1, t5571-in-vns-w1, t5571-bo-w1, t5571-pk-w1, t5571-kh-ret + t5571-kh-build (fold with
   t2107-kh; ret held so knd's land isn't out while phn waits), every t4876-* and T-6051..T-6055 wave whose hold
   names res9. Method and checker: artifacts/trainworld/scratch/resgap/ (resgap.py, resgap-2026-12-11.md).
6. **T-5933 closure:** delete the unmoved-data/work guard in pipeline/built_dirs.py and notes/T-5933/move.py; queue
   Russia's solve_region job (notes/T-5933.md).
7. **Her open question (asked 12-11 ~03:00, unanswered):** should the queue refuse two jobs that rebuild the same rows
   unless one says it folds into the other? (Tonight the Dagestan waves and Russia's census both held urb, khy, boy.)
8. **Smaller, open:** T-2108 close after `admin_totals.py jobs NZ` vs notes/T-2108.md's dry table; T-6056 (PH census on
   the new PH ids); szo's WARN pop_vs_ghsl_other 1.78; t4562-ankara needs its setup_sim.py copy before lifting; T-6033
   (worldwide exclaves) plan later; T-6047 after release work.
9. **Standbys:** world data A local_3cbe29a4-591e-466d-aa8b-e48272282163, B local_326a8e1e-219c-41c3-baad-abc877b7856d
   (one of them takes over from orch 17); start a replacement on her next turn if list_sessions shows fewer than two.

## From trainworld
Hand-overs from the trainworld orchestrator; delete a line once acted on.

## Only a person knows
- Persistent, don't kill: the queue runner (`rebuildq.py run`, started 03:17 via start_hidden on
  artifacts/trainworld/scratch/orchestrator/rebuildq-run-8800.cmd, cmd pid 9100; restart the same way, which clears
  STOP) and serve.py on 8800 (restart only with tools/ops/restart_serve.py).
- Uncommitted on purpose: `pipeline/{world_plan,borders}.json` and the files runs write in `app/src/game/`
  (`local-splits`, `market-rows`, `registry`, `zone-aliases`, `zone-names`.json).
- Main-orch handovers leave reports in the old inbox: a `[report, automatic] ... inbox did not answer` for a track
  task goes to the newest trainworld orchestrator (ListAgents), asking it to run handoff.py status.
- My own session was unloaded twice and missed queue messages (23:08, 02:xx): after any resume, run handoff.py status.
- Scratch for successors in artifacts/trainworld/scratch/orchestrator/: world_cores.py, stage_blocks.py /
  stage_archive.py, joint-file rebuild scripts and staged copy (`rebuild_joint_files.py`, `dry_check.py`, `staging/`).
