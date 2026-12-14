# Orchestrator handoff, trainworld world data

Orchestrator: session 83738d23-e0d0-44d7-b4ad-bce94ea06f8e, name world data orch 23, account 1, since 2026-12-14 00:00
Updated: 2026-12-14 01:20 (taken over from world data orch 11, session 73468b2d, after her reboot; nothing of theirs was in flight)

Rules: docs/orchestrator-world.md (lasting habits go there, never here). Start: `/takeover trainworld world`. Live state:
`venv\Scripts\python.exe trainworld/tools/handoff.py status` (run it after any resume too, so queue messages reach
you), `tools/rebuildq.py status`. Main orchestrator: the session that was "standby: trainworld A" (local_8eab1075...),
see notes/handoff.md's Orchestrator line. The plan of record for the commuter cut is `notes/no-cut-plan.md`.
My helper scripts (queue edits, relax jobs, OSM frees, water lookups): artifacts/trainworld/scratch/orchestrator/world-tools/
(each says its usage at the top).

## Running now (12-14 01:20)

1. **The rebuild queue**, runner restarted 12-13 23:59: northern Spain now, then Mongolia. Start it again with `powershell -NoProfile
   -ExecutionPolicy Bypass -File trainworld\tools\country\start_hidden.ps1
   C:\Users\anita\projects\maps\artifacts\trainworld\scratch\orchestrator\rebuildq-run-bd-1212.cmd`, then read
   data/work/rebuildq/runner-stdout.log's last line.
2. **Chengdu (T-6434):** T-6451 is on master (105b6e7fe). The new save is checked (scratch/t6434/new/chg.save, built by
   phase b: same 23 lines and stops, line 7 a closed ring, loads in the browser). The ship gate can't read it until
   readsave.py takes body level 15 (Astra, tree t6434r, started 01:24). Then: copy data/packs/real/chg.save to
   data/work/pre-T6434/, `REALNET_OUT=<scratch>/t6451/b realauto.py ship chg`, changelog fix item, done.
3. **T-6386 landing 1** on Astra (agent and tree t6386, started 01:10): when it reports, a Neon review (pattern:
   artifacts/trainworld/gemini/t6385/review-l2-brief.md), land with --left, then landing 2.
4. **T-6385 is done.** For edits under .claude: the settings changer, session local_d759d2b7-072a-409d-a8c1-4f4b897130a9 (by
   id; its name only works while loaded); it asks Anita for a yes in its own tab.
5. **Mongolia (T-4703):** the build covers all 11 zones (the two new ones touch shipped ones with no res-9 copies). Close
   the task once bdy and yeb ship.
6. **8 world cores until about 08:00** (her 12-14: "u can use 8 cores overnight, up frm 6. until like 8am"). Set with
   world-tools/world_cores.py (cores.py POOLS, uncommitted on purpose, and world_cores). Back to 6 at 07:33 by a timer in
   this session; if this session is gone, run `world_cores.py . 6 "her 12-09: world data always gets its 6 cores"`. The
   runner reads the limit only at its start, so STOP was written 01:25: restart it when northern Spain ends (line 1).
   eu-rest has its own `cores` 6, since it runs into the day. Split is folded into Katowice's run.
7. **Disk:** 11 finished rebuilds' backups deleted 12-14 on her yes (world-tools/drop_backups.py). sizes.py measures folders;
   drop_osm.py frees gated European rows' downloads.

8. **T-6461 (rebuild speedup, her ask 12-14):** an Opus helper is writing notes/T-6461-plan.md. Her OK ~01:35: "if 6461
   seems clear you can feel free to start that tonight and try out using it. just like try to safety test it maybe before
   unleashing it". Then: "actually probably doesnt need a safety test. but yeah can do it overnight". So: Neon plan check,
   build, review, one comparison of kept rows against a full recompute in the done step, land, use it. Plan not clear: wait
   and give her the choices. Either way tell her in
   the morning what it does and saves. She went to bed ~01:30: "in general can just keep proceeding as planned."

## Next

1. **Europe's no-cut re-solve (T-6263), in the queue.** Left before eu-rest: Gran Canaria, northern Spain (mad-es),
   Katowice, Split, then Erding's plan edit and Munich's two rebuilds (each --no-join, gated, 35-60 min). Done and
   gated: Milan/Venice, Athens/Irakleio/Kalymnos (pond relax), Stockholm, Oslo, Prague, Bristol/Belfast. Then eu-rest
   (~11 h: DE GB IT ES PL RO GR SE NO CZ HR join, then the other 18 countries' --reseam, each with a freeze).
   - **Her standing OK, 12-13 ~13:05 until ~12-14 09:00:** "for the next 20 hours or so just go ahead unless something
     looks clearly wrong AND it needs my input to help resolve it": run `fit_board.py yes <cc>` for a held country
     yourself. After 09:00 a held country waits for her look at http://localhost:8800/twfit/.
   - A row parked on water_points_in_water by a small untagged pond (Ben Gardane, Damavand, Kalymnos): world-tools
     water_at.py to confirm, add_relax_jobs.py to queue relax + gate (+ join only outside Europe; for a European row
     drop the join and point eu-rest's `after` at the gate with swap_after.py), then drop the failed record.
   - OSM cap (15 GB, hers; on disk ~8 GB): if it refuses again, free the gated European rows' extracts with
     drop_osm.py (eu-rest reads no OSM; T-6436 makes the sweep do it). Geofabrik down: pause, wait (geofabrik_up.ps1).
   - After eu-rest: T-5549 (Luxembourg and Swiss cross-border vs published), T-5960's values with the world light
     pass (notes/T-5960-plan.md), T-6294 Italy's reading, T-6307's changelog item and Europe's (draft in
     notes/T-6263-plan.md). Check the BA data licence (Germany's census) before Europe publishes.
2. **Tooling freeze over:** T-6385, then T-6386 (above). Then T-6435 (re-record the inbox on resume; .claude hook, through the settings changer) and T-6436.
3. **T-6434 (Chengdu line 7 ring, P1):** code landed (b730bce21); waits for the main orch's T-6451 (realsave lays no
   turnbacks, so any real pack rebuilt now loads with 0 lines running; shipped 11-29 packs are fine). T-6451 needs two
   Chengdu builds from us. **Phase a is ready, run it first thing after the reboot and send the main orch the result:**
   exe C:/Users/anita/projects/maps/.tw-trees/t6451/trainworld/sim/target/agent/realsave.exe (its not-running lines
   now print check_line / way-back / constructed state):
   `artifacts\trainworld\scratch\orchestrator\t6451-chg.cmd a <exe>` (expect 0 of 23 running, NoWayBack), later
   `... b <exe>` (pass: at least 22 running, nothing mended, no legacy ends); run via start_hidden.ps1, read the first
   "== realsave" section of scratch/t6451/<a|b>/auto_chg.log. After T-6451 lands: the plan's data steps
   (notes/T-6434-plan.md, -check.md; t6434-data.cmd needs its `cd` changed to the main tree and --nori dropped), back
   up chg.save to data/work/pre-T6434/, `REALNET_OUT=<out> realauto.py ship chg`, changelog fix item, done.
4. **China next, then the US** (her 12-13). T-6293: more countries' reach (India census 2011 B-28, South Africa NHTS
   2020 from her, artifacts/trainworld/scratch/t6293/; US only averages, don't chase nhts.ornl.gov). The US loses its
   state lines too (show her NYC before and after).
5. **Res-9 widening (daytime planning):** t2869-jak (png before tak), t3375-kyi, t5571-in-w1, -in-vns-w1, -bo-w1,
   -pk-w1, t5571-kh-ret + -kh-build (fold with t2107-kh), Seoul, Riyadh (fold with t3033-sa). Method:
   artifacts/trainworld/scratch/resgap/.
6. **Smaller:** T-5865 (maybe delete); T-2108 close after `admin_totals.py jobs NZ`; T-6056 (PH census on new ids);
   t4562-ankara needs its setup_sim.py copy; T-6160 Drive backup restore check. Players' place requests (below).

## Her words, still holding

- Priorities are mine ("theyre mostly just to help you keep track", 12-13).
- An airport's staff figure never rebuilds alone: it rides the area's no-cut switch or a bigger rebuild (12-13,
  DECISIONS). Old-cut rebuilds that are already queued ship with the old cut (her 12-12 OK).
- A country with no survey: inside the five surveyed countries' real range or within 40% of its nearer end; the
  range (pipeline/fit_ranges.json) "shouldn't move from where we have it now unless u confirm with me" (12-13).
- Sanity checks before data reaches the beta: T-6385, T-6386 (her 12-12 yes); saves were my pick.
- Wroclaw car times: ignore. Car speed 0.75x and population 1.25x: no. Airports and tourist spots fold into T-3270.

## From trainworld
Hand-overs from the trainworld orchestrator; delete a line once acted on.
- 12-12 10:10 (orchestrator 9), her answer on players' place requests: "yeah we can add these as build queue, none that high prio": Scranton and Wilkes-Barre (report 1797019689), Palau and Micronesia (1797045625), Sakhalin north of Poronaysk has no trips (1796725019), Chicago's real network in sandbox (1796695391).
- 12-12 09:40 (orchestrator 9), feedback sort's data bugs, yours to file or fold (evidence: artifacts/trainworld/scratch/orchestrator/feedback-sort-2026-12-12.md bugs 11-13): Shanghai and Nanjing real networks differ from the real ones (reports 1796716289, 1796717491; the Shanghai player offers an improved version); Macau's land sits mostly in Zhuhai's zone (1796956127); North Korea's Chagang province shows as Jeogang-do (Discord 1581283195847049350, 1581288029849395261; OSM has it right).

## Only a person knows
- start_hidden.ps1 clears STOP only when it starts a new runner; over a live runner the new one exits and STOP stays
  (12-13: lost 20:55-22:22). Always read the runner log's last line after a restart.
- An Astra (codex) agent's report sends no message: watch `reports.py list` while one is out. The app resumes this
  session per message with a new pipe, so queue lines often arrive relayed by the main orch (T-6435 fixes it).
- `tasks.py launch` and the agent start go in separate calls: a refused launch must stop the start (12-13).
- A pipeline data step (realgraph, realauto build, fit_board measure) is ours; workers are refused it. fit_board and
  realauto need plain `python` (no -I: they import their siblings).
- Never `git checkout` a tree's game json or served.json before landing; repoint 8800 pages with serve.py after.
- A failed queue job's one-line reason can be an old parked row's error from the plan listing; read the batch's own
  "parked" lines first.
- A json-only pipeline landing runs no pipeline tests: run the suite after one (test pins break quietly).
- Edit rebuildq.json only as UTF-8 without BOM (the world-tools scripts do).
- Persistent, don't kill: the queue runner and serve.py on 8800 (restart only with tools/ops/restart_serve.py).
- Uncommitted on purpose: `pipeline/{world_plan,borders}.json` and the files runs write in `app/src/game/`.
- A worker refused by its hook: never suggest a route around it; ask her to allow the command.
