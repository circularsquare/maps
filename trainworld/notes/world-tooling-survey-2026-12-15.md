# World-data consistency survey, 12-15 (read-only) — evidence

Scripts (read-only): q_survey.py / q_survey.txt (queue file shape), q_state.py / q_state.txt (queue file joined with
data/work/rebuildq/state.json and TASKS.md). Line numbers are master 12-15.

## 1. Stopping a run has no clean point inside a join
- world_run.py `stop_asked()` (468) is checked in the build loop (1031-1152) and once before the join (823). `join()`
  (1574-1638) and `resolve()` (1640-1653, the reseam solve) loop over units with no check. `reseam_only`/`join_only`
  call `may_start()` (734), which reads STOP only at start. So: STOP stops builds and the step into a run's join, never a
  join already going, nor any `join`-mode queue job after its start.
- The handoff's wording ("world_run reads it once, at start") is itself wrong; the docstring at world_run.py:74-76 says the
  opposite ("the city under way finishes its steps first").
- Workarounds outside the project: world-tools/stop_at_groups.ps1 (walks the process tree, kills the @groups python by
  PID; the run then raises RunFault), world-tools/stop_after_step1.py (writes world_run's STOP at a chain seam).
- Incidents: 12-15 10:55 France's unit stopped mid-solve by PID (T-6646 diagnosis); 12-15 twice T-6629 (Jakarta; Sangihe
  and Maluku Tenggara) stopped with stop_at_groups.ps1; 12-14 18:00 a false "faulted" queue message after ending eu-rest's
  second step by hand (handoff_edit.py in scratchpad 920405391677, line 23).
- Two STOP files with different meanings: data/work/rebuildq/STOP (the queue: a person's pause, a run fault, a refused
  queue check all write it) and data/work/world_run/STOP (world_run). A world_run STOP left behind makes the next queue
  job exit via `may_start` SystemExit "exists: delete it to run"; that text does not match rebuildq's FAULT regex
  (rebuildq.py:101), so the job is recorded *failed*, not faulted, and blocks everything `after` it.
- Fix: check `stop_asked()` between units in join()/resolve() (a unit is the safe boundary: solve_stage keeps live packs
  unchanged until a unit passes), end like a stop (no freeze, rows stay gated); world_run's STOP read as "stop at the next
  unit". Deletes stop_at_groups.ps1, stop_after_step1.py, the handoff warning. Same function T-6629 edits.

## 2. `--merged-solve` is a "trial switch, off by default" that every job now needs
- world_run.py:46, 1910-1911; docs/world-run.md:298 "a trial switch off by default (T-6177)". T-6177 closed 12-11
  ("Morocco dry trial identical (15.8M commuters, every pack pair)"; her 12-11 "sure").
- Since then every new solve job carries it by hand (t6263-id-nocut, eu-chlu, the T-2106 Indonesia jobs, 8 jobs).
- The queue holds 29 held jobs whose hold still says "widen --rows to every row of the unit before lifting (notes/T-5725.md)"
  (12-07/12-10 text, T-5725 archived 12-10); none of the 29 has --merged-solve. The handoff (Next 5) says add
  --merged-solve instead. widen_rows.py (world-tools) still implements the old fix. Checklist item (1) in
  orchestrator-world.md "Before a region's run" asks the orchestrator to check for it.
- Incident it prevents: cha-bd's join faulted 12-11 03:16 (140 members without res-9 copies; queue note on t3033-bd-w2).
- Fix: on by default, flag removed (a member with no res-9 copy is always solved on its merged pack); then the 29 holds
  are rewritten to their real reason (most also say "China's switch (T-5548)").

## 3. The queue file: hand-edited by scripts outside the project; holds are free text that go stale
- notes/rebuildq.json: 210 jobs, 8,131 lines; 145 are done (oldest 11-28), 49 held, 13 waiting, 2 failed, 1 running.
  Done jobs stay because `after` must name a job in the file (rebuildq.py:1036-1038).
- 24 unfinished jobs belong to archived tasks (21 of T-4876, closed 11-30; T-1933, T-4065, T-4366, T-4722): nothing on
  the board shows them waiting. Holds name archived tasks (T-5725) as their reason.
- Holds are one free-text field; two reasons are joined with " | " (e.g. "T-5548 ... | T-5725 ..."). Nothing re-checks a
  hold when the task it names closes.
- Edits go through world-tools scripts (set_hold, drop_jobs, swap_after, drop_first_step, add_relax_jobs, widen_rows,
  eu_queue, world_cores): each does its own json load and dump, no lock, no `check` after. Hence the written rules
  "Edit rebuildq.json only as UTF-8 without BOM" (handoff) and "find a job by its id ... then rebuildq.py check"
  (orchestrator-world.md:88). The BOM rule exists only because shared_lock.read_json decodes "utf-8", not "utf-8-sig"
  (shared_lock.py:276-278).
- add_relax_jobs.py writes `join --countries CC` jobs: fine for a plain join today, but it is exactly the flag/mode pair
  T-6646 is about.
- Fix: `rebuildq.py add <file> [--after id] | hold <id> --until T-x|--her "words" | lift <id> | drop <id..>`: one writer,
  under a lock, refusing a write that makes `check` fail. A hold names open task ids (status shows "hold's tasks all
  closed: lift or re-hold") or her words. Done jobs leave the file (`after` also accepts a done record in state.json).
  `check` refuses an unfinished job whose task is archived. read_json accepts a BOM. Deletes 6-7 outside scripts and the
  two written rules.

## 4. One wakeup = four commands; the handoff carries live state instead
- orchestrator-world.md:91-94: handoff.py status, rebuildq.py status, world_run.py status (while live), stalled.py.
- handoff.py status is the main orchestrator's: trees, board agents, landing, 8800; its world_run section prints only STOP
  and locks (handoff.py:406-430); no queue, no stalled asks, no fit-board holds. Its docstring (line 10-11) says stalled
  asks are not listed; stalled.py's docstring (line 2) says "handoff.py status (both modes) prints these lines". The two
  disagree.
- Because no one command shows world state, handoff-world.md carries it and drifts: "Running now (12-15 06:35)" still says
  Sumatra runs (it passed 07:20); item 1 says release beta freeze 20261214-114527 after her look, Next 1 says it was
  released; item 1 says the Indonesia job "took 20 units", the groups log has 11.
- Fix: `handoff.py status --world` (or picked from the session's role): queue (running, top ready and why, failed, holds
  whose tasks closed), stalled asks, world_run locks/STOP, fit-board held countries, inbox record. Then "Running now"
  shrinks to judgement. Near T-6435 (also the wakeup path).

## 5. The queue runner's STOP and a second runner
- rebuildq.py run (569-580): over a live runner it prints "already running" and exits before clearing STOP; the live
  runner keeps STOP and ends when its job does. Handoff "Only a person knows": 12-13 20:55-22:22 lost.
- Fix: `run` over a live runner clears STOP (with the same --why rule) and says the running runner carries on. ~5 lines.

## 6. fit_board measure refuses older data
- fit_board.py:316-318: with --root (a "candidate"), it refuses packs whose curves do not match borders.json's chosen
  reach. Measuring a freeze from before a switch is exactly that case; any country on the cut has reach None, so
  `uses_reach` is always False. 12-15: Mexico's "before" needed scratchpad mx_before.py, which monkeypatches
  `fit_board.uses_reach = lambda ...: True`. measure26.cmd (world-tools) is a .cmd wrapper for a plain measure.
- The reach a solve used is in the packs' headers (gravity.decay_km); borders.json holds the reach chosen now. Two
  places; the check compares them and refuses instead of recording.
- Fix: record the reach the packs used (read from the headers) and drop the refusal; a row whose packs don't use the
  chosen reach is labelled so. Also fit_board.default_reach reads `commute_reach_default_km`, absent from borders.json
  until T-6640 L-B, so the board's "default 10" label and the actual rule (no reach = cut) disagree today: folds into L-B.

## 7. After T-6640 L-B the seamless machinery is dead, and no task deletes it
- notes/T-6640-plan.md:113-118: "Dead after L-B, left for the later cleanup task: the seamless list and seams.py ...".
  No such task in TASKS.md.
- borders.json mixes settings people pick (commute_reach_km, national factors, a 4,163-character note) with the
  `seamless` list seams.py rewrites on every join (365 pairs). So it is "uncommitted on purpose" mid-run, and T-6640 L-B's
  launch was refused 12-15 11:20 for that reason (handoff First). seam_record and the bare `--reseam` sweep exist to chase
  that list.
- Fix: file the cleanup now: delete seams.py, seam_record, the seamless list, the join's seams step and seam_stale, and
  bare --reseam altogether (T-6646 items 2 and 5 then need nothing). borders.json becomes hand settings only, committed
  like any file.

## 8. Smaller
- log_reason (rebuildq.py:254-267) greps the whole log for ": PARKED: ", so it can pick an old parked row from the plan
  listing (handoff "Only a person knows"). Fix: world_run prints one end line with its own reason; log_reason reads it.
- World core allowance in two places: cores.py `POOLS = {"world": 6}` (source code at the maps root) and rebuildq.json
  `world_cores`; world-tools/world_cores.py regex-edits cores.py's source. The runner reads POOLS once ("restart it
  between jobs"). Fix: `cores.py pool world <n>` stored with the cap, read at each tick.
- `locks: "own"`, `backup: false`, `writes: [packs, registry]` hand-copied onto 135 world_run jobs; they follow from the
  command. Derive them in rebuildq for world_run commands.
- Two ways to sequence jobs: chain.py `--then` inside one job vs separate jobs with `after` (14 chain jobs, 2 unfinished).
  A chain can't be split without stop_after_step1.py/drop_first_step.py. Prefer `after`; check could refuse new chains.
- "Never run a pipeline script with --help" (realms.py started a real run): realms.py runs its default on any argv. A
  script that writes should refuse arguments it doesn't know; worth a check on the writers only.
- fit_board needs plain python, not -I (sibling imports with no sys.path); every other pipeline step works with -I. One
  line in fit_board.
- tools/country/setup_sim.py predates world_run's own sim cache (T-5050/T-6175); still named for t4562-ankara.
