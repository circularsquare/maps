# T-6700 plan: queue jobs run pipeline code from the real tree; pipeline landings wait for them

**Call made mid-build, 12-15 20:42 (orchestrator, answering t6700's question 1):** Orchestrator: yes. Keep the guard, test the busy command against a test root in unittest, and leave the read-only smoke on main's state to me at landing. Put the exact command I should run in your report. Question: "The approved busy smoke against main state needs twpaths.main(), which explicitly refuses worker runs. I would leave that one read-only smoke to you at landing and run the CLI against testroot in unittest here, keeping the guard intact. OK or another permitted approach?"

**Call made mid-build, 12-15 20:51 (orchestrator, to t6700):** Orchestrator: Neon review PASS WITH FIXES (artifacts/trainworld/review/t6700-review.md item 5). In checks/agent-tree.mjs jobRefusal, give the rebuildq.py busy spawnSync a 30 s timeout, and treat a timeout or spawn error as a refusal that says the busy check failed (fail safe). Rerun the 8 landing tests and gates, then report.

Written 12-15 against master 18d7c3996, before T-6655 (tree t6655) lands. Nothing here was run. Her call 12-15 ~20:15:
drop T-6646 L3's frozen pipeline/checks copy (3276fa67a), keep pipeline/checkout.py (T-6683 part 1, dc7d1fe4e) and the
sim's own frozen copy (simbin.freeze_sim), and keep a landing from changing a running job's code instead.

## Simplest model and invariant
- **Invariant:** a queued job or world run executes the checkout's code, and that code does not change while one is live.
  - A landing whose files include job code is refused while any queue job or world run is live, and the refusal names it.
  - A job, once it has marked itself live, waits out a landing already in progress before it runs any step.
  - **Job code** = every file under `trainworld/pipeline/` and `trainworld/checks/`, less `run_commit.OUTPUTS` (data the
    runs write: world_plan.json, borders.json, zones_shipped, fit board, game json) and less `.mjs` and `.md` files.
    Browser JS ran live under L3 too, and checks/ .mjs files (play.mjs, lib/) land many times a day.
  - **Live** = a rebuildq state.json record with status running and a live pid (any queue job, world or not: check jobs
    and plan edits run pipeline code too), or a held `batch-*` lock in data/work/world_run/locks (`freeze.live_runs`:
    every world_run, queued or by hand). Both owners exist already; nothing new is stored.
- **Why the two-sided order:** the runner's tick checks landing.lock (`rebuildq.why_not`) a second or two before the exec
  marks the job running. A landing can take the lock and find no job in that gap. With "mark live, then wait out
  landing.lock" on the job side and "hold landing.lock, then read live jobs" on the landing side, one of them always
  sees the other.
- **Why nothing simpler works:**
  - A code copy per job (L3) broke twice: anything finding files by its own location is wrong in a copy (T-6683: OSM
    reads), and spawned pool workers read borders.json from the copy (Bolivia's market step, batch 20261215-182426).
    Every module is a new chance for that class of bug.
  - Doing nothing brings back T-6646 item 7: a landing mid-run changed a job's fit settle against its own before
    stamps (t6263-id-nocut, ~97 countries counted as changed).
  - Waiting instead of refusing would hold landing.lock for a job's 1-5 hours and stop every other landing.
- **Track rules:** not track work. Rows added 0, removed 0.

## Places that change
- **tools/rebuildq.py**
  - `busy(files)` (new): the refusal for a landing, or None. None when no file is job code. Otherwise lists each live
    queue job (id, started, log) and each held batch lock not already one of them (name and `shared_lock.who`), and
    says: "pipeline code can't land while it runs: rebuildq.py pause, then finish again once it has ended". Reads
    state.json (`load_state`, `pid_alive`) and `freeze.live_runs(paths().TW)`; never writes.
  - `main`: subcommand `busy`, reading the landing's paths (one per line) on stdin; prints the refusal and exits 1, or
    prints nothing and exits 0. One line for it in the module docstring.
  - `exec_job`: right after `begin` marks the job running (first thing inside the log block), `shared_lock.wait_landing`
    with the job's `say`. The `simbin.frozen_code` lease, `TW_CODE_DIR`, `TW_RUN_ROOT`, the `TW_BROWSER_SCRIPT`
    default, the "frozen at" log line and the `code_command` call go; `cmd` is built from `job["cmd"]` as before L3.
  - `data_step`: runs `paths().TW / "pipeline/world_run.py" step ...` (fit stamps, settle and freeze stay steps).
  - `code_command`: deleted.
- **pipeline/shared_lock.py:** `wait_landing(root, say=None)`, moved from `simbin._wait_landing` unchanged but for a
  neutral message ("a landing is under way: waiting"). One owner beside `lock_file_live` and `wait_app`.
- **pipeline/simbin.py:** `frozen_code` deleted; `_stage` calls `shared_lock.wait_landing`. `_freeze`, `_stage` and
  `_cache_dir(root, kind)` stay as they are (sim is now their one caller; folding them back is churn in working code).
- **pipeline/world_run.py**
  - Top: `CODE`, the `TW_CODE_DIR` runpy block and `import runpy` go. The inbox/intercity import keeps only
    `sys.argv[1:2] != ["step"]` (the `HERE.parent == checkout.TOOLS.parent` half is true in every checkout).
  - `Run.step`: spawns `HERE / "world_run.py"` again; TW_RUN_ROOT only `if self.scratch` (drop `or CODE != REAL`).
  - `Run.go`: first line inside `with self.start():` is `shared().wait_landing(self.root)`, so a hand run (batch lock
    taken, not in state.json) follows the same order.
- **pipeline/run_redirect.py** `Redirect.__init__` / `value`: the copy-only rewrite of the maps root and artifacts
  (`self.maps`, `self.parent`, `self.artifacts`, the `len(self.parent)` floor) goes back to pre-L3: values shorter than
  `self.real` are left alone. Identity in any checkout, so scratch runs are unchanged. `import checkout` goes if unused.
  The OUTPUTS prefixes stay (scratch runs redirect zones_shipped and fit.json).
- **pipeline/run_commit.py:** the comment over `OUTPUTS` says what it is now (files runs write, never code), no copy.
- **pipeline/checkout.py** docstring and **tools/twpaths.py** `_real_tree`'s comment: drop the frozen-copy story; code
  unchanged (her call: keep checkout.py).
- **checks/agent-tree.mjs**
  - `jobRefusal(files)` (new): runs `rebuildq.py busy` from the main tree with the files on stdin. Exit 1: its text.
    Any other failure: "could not tell whether a queue job runs (rebuildq.py busy: ...)" and refuse, as `busyRefusal`
    does when live_trees fails.
  - `landTree`: at the top of each pass of its loop, before `rebaseOnto` (landing.lock is held there, also after the
    release-and-retake for a WASM wait), `fail` with `jobRefusal(tw)` when it gives text. The tree is untouched.
  - `finishRound` dry branch (step 2): print the same text as a WARNING line, so a dry run shows it ahead.
- **docs/world-run.md:** "One Python copy per queue job" becomes "Code stands still while a job runs": the rule above in
  three sentences (what is job code, what is live, the refusal and `rebuildq.py pause`). No copy elsewhere: the
  refusal names the fix, so orchestrator-world.md gets nothing.

## Readers, from a search (master 18d7c3996)
| Thing | Readers | Owner after |
|---|---|---|
| TW_CODE_DIR | world_run.py:31-34; rebuildq.py:799, :930; test_freeze_app.py:92, :97, :123; test_rebuildq.py:669; docs/world-run.md:111 | gone |
| simbin.frozen_code | rebuildq.py:798; test_freeze_app.py:88; test_rebuildq.py:21; checkout.py:2 (docstring) | gone |
| rebuildq.code_command | rebuildq.py:738, :823; test_rebuildq.py:519, :524 | gone |
| world_run.CODE | world_run.py:31, :32, :34, :437, :448; test_freeze_app.py:92 | gone |
| TW_RUN_ROOT on live jobs | rebuildq.py:799; world_run.py:437-438; test_rebuildq.py:668 (scratch and stage readers stay: world_run.py:159, :173, :1507; market_zones.py:893) | Run.step, scratch only |
| TW_BROWSER_SCRIPT | rebuildq.py:801 (goes); pack_gate.py:1140 (stays, defaults to its own folder) | pack_gate |
| simbin._wait_landing | simbin.py:50, :250; test_rebuildq.py:706 | shared_lock.wait_landing |
| data_step | rebuildq.py:819, :929-935, :940, :945 | rebuildq |
| state "running" + pid | rebuildq.py:368-369 (job_status), :727 (stop_job), :763 (begin); new: busy | rebuildq state.json |
| batch-* locks | freeze.py:380-383 (live_runs); world_run.py:584 (taken), :1470; fit_board.py:467; place_index.py:115-118; rebuildq.py:339, :975; new: busy | shared_lock / freeze.live_runs |
| run_commit.OUTPUTS | run_commit.py:42; run_redirect.py:13, :51; simbin.py:320 (goes), :526-529 (code_on); test_freeze_app.py:66, :77 (go); new: busy | run_commit |
| Redirect maps/parent/artifacts | run_redirect.py:52-54, :58, :64-65 | gone |
| landing merge into master | agent-tree.mjs:1053 (`merge --ff-only`, the only path code reaches master; run_commit.py:342's update-ref commits OUTPUTS only) | landTree |

Ruled out as other ways code reaches master's pipeline/: run_commit's commits (OUTPUTS only), plan edits
(world_plan.json, an OUTPUT), the orchestrator's own commits (its own paths, never code), git hooks (LFS only).

## Deletes
- pipeline/simbin.py `frozen_code`; `_wait_landing` (moved to shared_lock.wait_landing)
- tools/rebuildq.py `code_command`; in `exec_job` the code lease, TW_CODE_DIR, TW_RUN_ROOT, TW_BROWSER_SCRIPT and the "frozen at" line
- pipeline/world_run.py `CODE`, the TW_CODE_DIR runpy block, `import runpy`, the `HERE.parent == checkout.TOOLS.parent` clause
- pipeline/run_redirect.py the maps/parent/artifacts rewrite
- pipeline/test_freeze_app.py `test_step_reads_frozen_code_and_writes_live_outputs` (T-6683's copy-child assertion with it); in `test_hand_step_keeps_its_runner_and_scratch_root` the TW_CODE_DIR pop
- tools/test_rebuildq.py the `frozen_code` lease mock in `queue_tree`; `DirectMessages.test_routes_only_script_positions_through_copy`
- docs/world-run.md the "One Python copy per queue job" paragraph
- On disk, by the orchestrator after landing: `%TEMP%\tw-code-cache\` (each entry through `simbin.drop_linked`, then the
  emptied folders; never `rmdir /s` or rmtree on it: its entries hold junctions into the real tree's data/ and app/)

## What the player will see
Nothing directly. Rebuild jobs the copy broke run again, Bolivia's airport move first, and reach the game at the next
publish. No player text, no changelog item.

## Not asked for
- Should a refused pipeline landing leave a note that the runner reads, so it starts no new job until the landing is
  in? Today the orchestrator runs `rebuildq.py pause` by hand, then finishes again when the job ends.
- Should tools/ and the checks/ .mjs a job runs (corridor_file.mjs, city-browser.mjs) count as job code too? They ran
  live before L3 and under it; counting them would refuse most landings while the queue runs.

## Edit time and derived state
- **Edit time:** not game code. A landing adds one `rebuildq.py busy` call per tree (a few seconds of imports).
- **Derived state: none.** Live is read at check time from state.json and the batch locks, which already own it.
- **Known gap:** an exec or hand-run process imports some pipeline modules in-process before it marks itself live
  (rebuildq's freeze, fit_board, run_commit). A landing in those few seconds leaves that process's in-process helpers
  one landing older than its steps. Its steps, and the world_run a job spawns after the wait, run the new code.
  Scratch-root runs and hand runs of single scripts are not seen; they are proofs by hand.

## Production files
- trainworld/tools/rebuildq.py#busy#main#exec_job#data_step#code_command
- trainworld/tools/test_rebuildq.py#queue_tree#DirectMessages#test_job_leases_one_sim_across_settle_and_freeze_outside_landing_waits
- trainworld/pipeline/shared_lock.py#wait_landing
- trainworld/pipeline/simbin.py#frozen_code#_wait_landing#_stage
- trainworld/pipeline/world_run.py#CODE#Run.step#Run.go
- trainworld/pipeline/run_redirect.py#Redirect.__init__#Redirect.value
- trainworld/pipeline/run_commit.py#OUTPUTS
- trainworld/pipeline/checkout.py
- trainworld/tools/twpaths.py#_real_tree
- trainworld/pipeline/test_freeze_app.py#FreezeAppTests
- trainworld/checks/agent-tree.mjs#jobRefusal#landTree#finishRound
- trainworld/docs/world-run.md

## Overlap with T-6655 (tree t6655, lands first; build on master after it)
- rebuildq.py: T-6655 rewrites `exec_job`'s `begin`/`end` (they take `(data, st)` through `change`), `main`, the module
  docstring, `job_status` and `snapshot`. This plan edits `exec_job` after `begin`, `main` and one docstring line.
  `busy` reads only state.json, so T-6655 dropping done jobs from the queue file doesn't touch it.
- shared_lock.py: T-6655 edits one docstring line; this plan adds a function. world_run.py: T-6655 edits `tell_end` and
  `short_row`, not the lines here. test_rebuildq.py: both edit it; take T-6655's helpers as they land.

## Done command and tests
- Tests (each shows one claim):
  - test_rebuildq: `busy` gives None for app/, tools/, checks/*.mjs, docs and `pipeline/world_plan.json` even with a
    live job; names the job for `pipeline/x.py` or `checks/pack_gate_fleet.json` with a running record and a live pid;
    gives None for a running record whose pid is dead; names a held batch with no queue job. Mock `pid_alive` and
    `freeze.live_runs` as test_rebuildq.py:222 and :239 already do; fixture `queue_tree` (testroot.make).
  - test_rebuildq, the existing `test_job_leases_one_sim_...`: steps run `self.root/pipeline/world_run.py`, env has no
    TW_CODE_DIR or TW_RUN_ROOT, and its events show "running recorded" before the landing wait before the first step
    (patch `shared_lock.wait_landing` where it patched `sb._wait_landing`).
  - test_freeze_app `test_hand_step_keeps_its_runner_and_scratch_root` passes unchanged but for the pop.
- Commands, from the tree root:
  - `venv/Scripts/python.exe -m unittest discover -s trainworld/tools -p test_rebuildq.py`
  - `venv/Scripts/python.exe -m unittest discover -s trainworld/pipeline -p "test_*.py"` (stop if it fails anything
    master passes in the same run; test_work_from_home is master's known failure)
  - `node --test trainworld/checks/landings.test.mjs`
  - read-only smoke: the tree's `rebuildq.py busy` with `trainworld/pipeline/world_run.py` on stdin, against the main
    tree's state: prints the live job or nothing
  - `node trainworld/checks/gates.mjs --change tooling`
- At landing (orchestrator): runner stopped and no job live (an L3-era job would still be on its copy); land; drop the
  code cache as in Deletes; `rebuildq.py again t5571-bo-w1 --why "T-6700: jobs run from the real tree, no code copy"`;
  `rebuildq.py run`. The Goal is met when Bolivia's job ends done; T-6683 closes with --rest T-6700.

## Estimate and builder
- Similar finished world-tooling landings (launches.jsonl to landings.jsonl): T-6683 42 min (+69/-32), T-6646 L4 31
  min (+395/-172), T-6629 L2 72 min (+208/-74), T-6681 59 min (+219/-777), all Astra.
- This one: about +90/-170 lines over Python, one .mjs and one doc: **45-60 min, Astra** (GPT-6.3, as for L2-L5,
  T-6681 and T-6683b). Not track work, so not Neon.

VERDICT: simplest
