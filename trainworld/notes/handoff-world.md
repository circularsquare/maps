# Orchestrator handoff, trainworld world data

Orchestrator: session 83738d23-e0d0-44d7-b4ad-bce94ea06f8e, name world data orch 23, account 1, since 2026-12-14 00:00
Updated: 2026-12-14 01:55 (orch 23 past 500k tokens, handing over)

Rules: docs/orchestrator-world.md (lasting habits go there, never here). Start: `/takeover trainworld world`. Live state:
`venv\Scripts\python.exe trainworld/tools/handoff.py status` (run it after any resume too, so queue messages reach
you), `tools/rebuildq.py status`. Main orchestrator: the session that was "standby: trainworld A" (local_8eab1075...),
see notes/handoff.md's Orchestrator line. The plan of record for the commuter cut is `notes/no-cut-plan.md`.
My helper scripts (queue edits, relax jobs, OSM frees, water lookups): artifacts/trainworld/scratch/orchestrator/world-tools/
(each says its usage at the top).

## Running now (12-14 01:55)

1. **The rebuild queue.** Northern Spain is running (started 00:54; A Coruna, Asturias, Murcia). A STOP file is there on purpose
   (01:25): **when it ends, restart the runner**, so it reads the 8-core limit: `powershell -NoProfile -ExecutionPolicy Bypass
   -File trainworld\tools\country\start_hidden.ps1
   C:\Users\anita\projects\maps\artifacts\trainworld\scratch\orchestrator\rebuildq-run-bd-1212.cmd`, then read
   data/work/rebuildq/runner-stdout.log's last line. Order after it: Mongolia (all 11 zones; close T-4703 once bdy and yeb
   ship), Katowice with Split, Erding's plan edit, Munich's two, eu-rest.
2. **8 world cores until about 08:00** (her 12-14: "u can use 8 cores overnight, up frm 6. until like 8am"). Set with
   world-tools/world_cores.py (cores.py POOLS, uncommitted on purpose, and world_cores). **Set your own timer for about
   07:33** (orch 23's goes with its session): `world_cores.py . 6 "her 12-09: world data always gets its 6 cores"`, check
   `git diff cores.py` is empty, then restart the runner between jobs. eu-rest has its own `cores` 6.
3. **Chengdu (T-6434), ready to ship:** T-6451 and the save reader are on master (105b6e7fe, ce4dec4ac). The new save is
   checked (scratch/t6434/new/chg.save: same 23 lines and stops, line 7 a closed ring, loads in the browser). Left: copy
   data/packs/real/chg.save to data/work/pre-T6434/; from the maps root with
   REALNET_OUT=C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t6451/b run `venv\Scripts\python.exe
   trainworld/pipeline/realauto.py ship chg` (no -I: it imports its siblings); changelog fix item ("Chengdu's real world
   network: line 7 runs as a ring again", `--fix`, `--note "T-6434"`); `tasks.py done T-6434`; tell the main orchestrator.
4. **T-6386 landing 1, ready to land** (tree t6386, reviewed: artifacts/trainworld/gemini/t6386/review.md, VERDICT land, one
   note that can go into landing 2). `agent-tree.mjs finish t6386 "..." --left T-6386 "..." --change tooling`, then landing 2
   on Astra (its done run needs `--against` when the newest freeze is the published one).
5. **T-6461 landing 1 (rebuild speedup)** on Astra (agent and tree t6461, started 01:45). Plan and Neon's check are committed
   with the settled calls on top. Her OK: "if 6461 seems clear you can feel free to start that tonight and try out using
   it", then "actually probably doesnt need a safety test. but yeah can do it overnight". When it reports: the 32-pack comparison
   if its sandbox refused it (scratch/t6461-plan/cmp_rates.py), a Neon review, land with --left, and look at the first queue job after.
   Then file landing 2 (sim/, skips the 6 min trip recount) as its own task for the main orchestrator.
   **Tell her in the morning** what it does and saves ("wod like to hear about potential speedups int he morning"): landing 1
   takes 11-16 min off most jobs, about 28% of Gran Canaria's 53; landing 2 about 6 min more.
6. **Reports can miss you:** the app gives a resumed session a new pipe, so run `handoff.py status` at each wakeup and read
   `reports.py list` (T-6386's report sat 30 min; T-6435 is the fix).
7. Edits under .claude: the settings changer, session local_d759d2b7-072a-409d-a8c1-4f4b897130a9 (by id; its name only works
   while loaded); it asks Anita for a yes in its own tab.
8. Disk 85 GB free; 11 old rebuild backups deleted 12-14 on her yes. world-tools: sizes.py, drop_backups.py, drop_osm.py,
   pool_run.py (a hand job inside the world pool), set_hold.py, widen_rows.py.

She went to bed ~01:30: "in general can just keep proceeding as planned."

## Next

1. **Europe's no-cut re-solve (T-6263), in the queue.** Left before eu-rest: northern Spain (mad-es),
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
2. Tooling after T-6386 and T-6461: T-6435 (re-record the inbox on resume; a .claude hook, through the settings changer), T-6436.
3. Commuting checks once Europe ships: Luxembourg's trips to other zones rose 465% and Geneva's 205% against the beta
   (`freeze.py moved`); T-5549 compares them with published cross-border figures.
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
