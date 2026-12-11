# T-6161 plan: the rebuild queue refuses two jobs on the same rows

Written against master d6a13bc87. World-data tooling: the player sees nothing, the track rules don't apply. Nothing
was run but a read-only scratch copy of the logic over notes/rebuildq.json and data/work/rebuildq/state.json (12-11).

## Simplest model and invariant
- **Invariant: a plan row is built by at most one unfinished queue job.** A second job naming it must say why, by
  naming the other job: `folded_into` (its rows ride along the other job; it never runs) or `again_after` (it builds
  them again after the other, on purpose, under another `--rebuild` tag).
- Rows are read from each job's command by world_run's own selection, never stored a second time. Only a command the
  resolver can't read (a .ps1 kit, build_city.py called directly) names its rows in a `rows` list.
- Nothing simpler works: `after` is not an opt-out (t2297-ru was after the Dagestan waves through t2297-ru-plan and
  still built urb, khy, boy again), and `kind` can't tell builds from joins (`join --reseam` jobs are kind rebuild).
- Simpler, if she or the orchestrator prefers: `folded_into` alone, and a deliberate second build is queued only once
  the first has ended (a hand step; one case today, hyd below).

## Which rows a job builds
- The command is split into steps with `chain.steps` (tools/chain.py) when it runs chain.py, else it is one step.
- A `world_run.py run` step: its args through `world_run.parse`, then a new module-level `world_run.named_rows(opts,
  plan_rows)`: the `--rows` list as given; for `--countries`, those countries' planned, built and gated rows (select's
  own rule); a bare `--limit`, the planned and built rows. No `--limit` trim and no claim or retry skips (both only
  shrink the set, and change by the minute). `Run.select` takes its first pick from `named_rows`, so one function
  says which rows a run names. The 13 MB plan is read only when some step uses `--countries` or a bare `--limit`.
- Every other step builds no rows: `world_run join` (`--reseam`, `--market-only` too), `step light_pass`,
  plan_edit.py (also `retire`), keep.py, setbuilt.py, world_plan.py, market_drives.py, zone_outlines.py, checks. So
  no new kind field: whether a job builds is read from its command.
- Unreadable: a build_city.py step or a .ps1/.cmd script. Check refuses a packs writer with one and no `rows`, and
  refuses `rows` on a job whose steps are all readable (one copy). A world_run step whose args `parse` refuses
  (SystemExit) is a check problem naming the job.

## What counts as unfinished
- `job_status` ready, waits, blocked, running (a faulted job reads ready already). Done, failed and not frozen are
  out: a failed record is meant to leave the file (t3747-br is still in it).
- **A pair with a running job is let through**: nothing can fold into a run under way, and since the runner checks
  before every start, a running job passed the check when it started. The other job builds after it ends.

## The opt-outs
- **`folded_into: "<id>"`** on job B, folding into job A.
  - B never runs its command. `job_status` gives B `waits` "folded into A" (before the hold test). Waits, not
    blocked: `leftover` counts a blocked job with no `after` reason as clock-blocked, and the runner would never end.
  - When A ends done, `exec_job`'s `end` writes B's record (`done`, why "folded into A", ended) in the same state
    write. So `after` on B, `prune_backup` and stalled.py see a done job with nothing derived.
  - A failed: B keeps waiting. A's failed record leaves the file, and check then refuses B's fold (A is not in the
    queue), so the orchestrator unfolds B or queues A again.
  - Check: A is in the queue and unfinished, A is not folded itself, B's rows are inside A's (the message names the
    missing ones: "add them to A's --rows"), and every job in B's `after` is done or in A's `after` chain (B's plan
    edit lands before A builds).
- **`again_after: "<id>"`** on B, after A.
  - Check: A is in B's `after` chain, and B's `--rebuild` tag differs from A's. With the same tag, world_run keeps the
    row as "rebuilt for it already" (`rebuilt_already`, pipeline/rebuild.py) and B silently skips it.
- Folding a job held for her look is a person's call, as today: no rule for it in the check.

## Where it runs
- `rebuildq.py check`: `check` becomes `problems()` (the list) plus printing; the overlap and opt-out rules are added
  there and read the state through `snapshot()`. The overlap message names both ids, the rows (count and first 10)
  and the two ways out.
- `tick`: once it has a job that would start (after `why_not` passes, before the Popen), it calls `problems()`. Any
  problem: write STOP with the first, `inbox.send` it, start nothing. Once per start, not every minute. `run` clears
  STOP once the queue is fixed, as after a fault. A hand edit can't slip past.
- The help text at the top of rebuildq.py lists `folded_into`, `again_after` and `rows`, and the check line says it
  also refuses two unfinished jobs building the same rows.

## Today's queue (scratch run)
204 jobs, 117 unfinished, 87 build rows. Three pairs, a fourth once ankara names its rows:
1. **t4823-vn** (ready) and **t4876-hoc-vn** (held): `nha`. t4876-hoc-vn gets `folded_into: "t4823-vn"`. Its row is
   inside VN's 93, which build on today's code, so CXR gets its staff. Its hold (widen --rows for the join) goes with
   it.
2. **t4823-th** (running) and **t4366-origins** (held): `mso`. Let through while th runs, and gone when it ends.
   Nothing to edit; the origins rebuild runs after, as it must.
3. **t3033-in-k2-w1** and **t3033-in-k2-w4** (both blocked, both `--rebuild T-3033`): `hyd`. A real bug today: w4
   would keep hyd as rebuilt already and never give it Shamirpet. The orchestrator picks: w4 takes `--rebuild
   T-5059` and `again_after: "t3033-in-k2-w1"`, or the waves become `--no-join` with hyd built once in w4 and one join
   at the end (as Russia's Dagestan waves did).
4. **t4562-ankara** (held) and **t4876-ank-tr** (held): `bdm, tsu, gai`. Ankara gets `rows` (the 72 ids of ankara.ps1's
   `-All` list); t4876-ank-tr gets `folded_into: "t4562-ankara"`, which its hold text already says.
- Also `rows` on **t1933-us** (bal, pvd, nhv, spf, bos, wdc, phl, nyc, wor) and **t4876-seo** (seo): no overlap.
- Six queue edits in all; none of the other 45 t4876-* or t3033-* jobs overlap anything, since the country census
  jobs they met (t2297-ru and others) are done.
- The edits go in with the landing (the new check refuses today's file), right after the commit, then `rebuildq.py
  check`. The worker writes them out in its report; the queue file is the orchestrator's.

## The hand rule (docs/orchestrator-world.md "Choosing world work")
Its last-but-one bullet becomes: "A job held for her look that shares rows with one you queue or lift goes to her
first, so it can ride along (`folded_into`); `rebuildq.py check` and the runner refuse every other overlap (T-6161)."
Finding the overlaps is the tool's; only the held-for-her judgement stays written.

## Readers, from a search
- `rebuildq.check`: rebuildq.py:938 (main); test_rebuildq.py:249, :363-383; test_stalled.py:79.
- `job_status` / `snapshot`: rebuildq.py:333, :485, :535, :721, :782; stalled.py:108; test_rebuildq.py:97-98, :119,
  :162, :379.
- `FIELDS`: rebuildq.py:883. `leftover`: rebuildq.py:542. `exec_job`'s `end`: rebuildq.py:715.
- `Run.select`: world_run.py:721, :768, :775; test_gate_chunks.py:202; test_parked_keeps_pack.py:116, :129, :163,
  :183; test_rebuild_rows.py:104, :162; test_run_done.py:96; test_run_no_park.py:193-199.
- `world_run.parse`: world_run.py:2093. `chain.steps`: chain.py:28.
- Owners: rebuildq.py owns the queue format and its check; world_run.py owns which rows a run names.

## Deletes
- The hand rule's "find every other queued job on the same rows, held ones too, and fold them into one rebuild"
  (orchestrator-world.md "Choosing world work"), replaced by the line above.

## What the player will see
Nothing. This is the orchestrator's queue tool.

## Edit time
No game code. The check reads the plan once (about half a second) only when a `--countries` job is in the queue, and
compares about 90 small row sets; the runner does it once per job start.

## Derived state
None to keep in sync: rows are read from the commands at each check. A folded job's done record is written once, by
its target's end.

## Production files
- trainworld/tools/rebuildq.py#FIELDS#job_status#check#tick#exec_job (new: `job_rows`, `problems`; the module help)
- trainworld/pipeline/world_run.py#named_rows#select
- trainworld/tools/test_rebuildq.py (a new test class)
- trainworld/docs/orchestrator-world.md (Choosing world work)

## Tests (tools/test_rebuildq.py, set up like `WorldCores`: `testroot.make`, `write_q`)
Job commands name a stub file called world_run.py in the test root (the resolver matches the script's file name;
`check_command` wants the file there). Each test shows:
1. Two ready jobs naming row b: check 1, the message names both ids and b. With `folded_into`: 0. A folded job with
   a row its target lacks: 1, naming that row.
2. The same pair with one done, or failed, in the state: 0. With one running (its pid this process): 0.
3. A folded job is `waits`; after the target's `exec_job` ends done (subprocess faked as in
   `test_exec_job_claims_world_cores_and_min`), its record is done.
4. `again_after` with the same `--rebuild` tag: 1; another tag and in `after`: 0; not in `after`: 1.
5. `tick` on an overlapping queue with a ready job: nothing started, STOP written, one `inbox.send`.
6. A .ps1 packs writer without `rows`: 1; `rows` on a plain `world_run run` job: 1.
7. `--countries XX` against a small pipeline/world_plan.json in the test root: only its planned, built and gated rows.
The existing select tests cover `Run.select` unchanged.

## Done command
`venv\Scripts\python.exe -m unittest trainworld/tools/test_rebuildq.py trainworld/tools/test_stalled.py`, then
`venv\Scripts\python.exe -m unittest trainworld/pipeline/test_rebuild_rows.py trainworld/pipeline/test_run_done.py
trainworld/pipeline/test_parked_keeps_pack.py trainworld/pipeline/test_gate_chunks.py
trainworld/pipeline/test_run_no_park.py`, then `node trainworld/checks/gates.mjs --change tooling`. Stop rule: every
listed test passes, and a scratch run of the new check over a copy of the main tree's queue finds exactly the four
overlaps above (the worker must not run `rebuildq.py check` on the main tree's queue file itself; that is the
orchestrator's).

## Estimate and builder
- Builder: Gemini Neon (tooling).
- Similar: T-6097 (+165 lines, one rule unified with tests) took about 40 min launch to landing; T-6083 (+75 lines in
  rebuildq.py) about 10 min; tooling agents' median is 12 min (agent_tokens.py stats, n=113).
- This is about 130-160 lines with tests, across two files and one small refactor of `select`: **about 50 min**.

VERDICT: simplest (one notch simpler exists: `folded_into` alone, with a deliberate second build queued by hand once
the first has ended; it costs a hand step for hyd today)
