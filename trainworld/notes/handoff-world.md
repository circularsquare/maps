# Orchestrator handoff, trainworld world data

Orchestrator: session 5a7b655f-c314-4215-8612-3fe39e1fb60e, name world data orch 10, account 1, since 2026-12-14 10:59
Updated: 2026-12-14 11:00

Rules: docs/orchestrator-world.md (lasting habits go there, never here). Start: `/takeover trainworld world`. Live state:
`venv\Scripts\python.exe trainworld/tools/handoff.py status` (run it after any resume too, so queue messages reach
you), `tools/rebuildq.py status`. Main orchestrator:
see notes/handoff.md's Orchestrator line. The plan of record for the commuter cut is `notes/no-cut-plan.md`.
My helper scripts (queue edits, relax jobs, OSM frees, water lookups): artifacts/trainworld/scratch/orchestrator/world-tools/
(each says its usage at the top).

## Running now (12-14 11:00)

1. **The rebuild queue**, 6 cores. Katowice and Split gated at 10:34. Next is t5277-realms (four region merges, 10 min, writes a freeze and syncs; then
   `tasks.py done T-5277`; check realms.json has 88 regions). **Then a gap on purpose:** t5571-de-plan is held for the nightly backup the 04:17
   restart cut off. Trainworld orchestrator 10 runs it once you tell it the region job has ended; when it says done, lift the hold
   (world-tools/set_hold.py ... --off). Then Erding's plan edit, Munich's two, eu-rest (~11 h; wants to start this afternoon).
2. **Her standing OK for held countries ended 09:00 on 12-14**: a held country now waits for her look at http://localhost:8800/twfit/.
3. **T-6498, Indonesia's commuting split by island group** (her idea 12-14: java with Bali, sumatra, borneo, the rest). Astra, tree and agent t6498, started
   10:39. When it reports: check that every one of the 207 rows gets a region and nothing else changes, a Neon review, land, run its script with
   --go, then T-6053: png first, then tak and jak, with --merged-solve (no other row is rebuilt), and Kepulauan Seribu added to jak's units. Her "ok
   shore" to running it after Europe (I told her 2-3 h). Tell her if the split shifts any trips much. Lift the holds on t3033-id-w1 and t2869-jak then.
4. **T-6463 (second half of the rebuild speedup) passed my comparison at 10:54** (keys and every market row identical); trainworld orchestrator 10
   lands it and messages you. The first rebuild job after it recounts every row once. First half measured on Katowice: the rates step 4.8 min against
   11.3, so 6.5 min off a 75 min job, probably about 10 (told her).
5. **T-6386 (riders on real networks, two freezes)**: the tool works (9 min for two saves; unchanged data moves totals by 0.02%). Left: the Europe run
   on eu-rest's freeze, its report to her before anything ships. If the time differs much from 45 min, tell the settings changer the new wording.
6. **T-6502, joins skip the seams, outlines and regions steps when their inputs haven't changed** (her yes 12-14). Opus planner t6502p writes
   notes/T-6502-plan.md; then a Neon plan check, then Astra builds. Windows updates are paused until 01-18.
7. Reports can miss you after the app resumes a session: run `handoff.py status` at each wakeup and read `reports.py list` (T-6435 is the fix).
8. Edits under .claude: the settings changer, session local_d759d2b7-072a-409d-a8c1-4f4b897130a9 (by id); it asks Anita for a yes in its own tab.
9. Disk 70 GB free (12-14 08:35). world-tools: sizes.py, drop_backups.py, drop_osm.py, pool_run.py (a hand job inside the world pool), set_hold.py,
   drop_jobs.py, widen_rows.py.

## Next

1. **Europe's no-cut re-solve (T-6263), in the queue.** Left before eu-rest: Erding's plan edit and Munich's two rebuilds (each --no-join, gated, 35-60 min). Done and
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
5. **Res-9 widening, probably not needed:** `--merged-solve` gave the same trips to the person in the Morocco trial (notes/T-6177.md), so add it
   to these jobs' commands instead of widening --rows. After eu-rest, Bolivia (t5571-bo-w1, 30 min) first as the small test, then: t3375-kyi, t5571-in-w1, -in-vns-w1, -bo-w1,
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
- Never run a pipeline script with --help: realms.py has none and started a real run (12-14, stopped before it wrote).
- A shell `cd` into a tree moves the app session's folder there for good; use `git -C` and full paths (12-14).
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
