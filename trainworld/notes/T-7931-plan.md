# T-7931 plan: nobody reserves cores; a job only waits at the start until the computer has room

Written 2026-12-26 against master ea414ec3f. No code was run or changed. Anita: "i imagine like just not reserving at all might be an improevment in some ways tbh". This plan is that, plus a check at the start of each job.

## The rule
**A job starts when the 14 job cores and the memory have room for it by measurement. After its first minute its number holds nothing back.**

- **Shared cores:** every job may run on all the job cores (2-15) at below-normal priority. Windows shares them out.
- **Room** = the number of job cores (`len(job_cores(cap))`, 14 today, never written as 14 in the code) - how busy those cores were over the last 20 seconds or more - the full number of every job younger than 60 s. A job starts when room covers its `--min`.
- **Memory:** a job starts only if at least 8 GB of RAM would stay free for Anita, counting 5 GB for itself and 5 GB for each job younger than 60 s. The 8 is one constant, `KEEP_FREE_GB` in `cores.py`: the orchestrator's call of 12-26, hers to change.
- **First job:** with no other job alive, the first in line always starts. Otherwise Anita's own programs could stop all work.
- **What the number still does:** it sizes the job's workers, and it is the job's weight during its first minute.
- **Kept from today:** the waiting line (oldest first, landings first), the world pool, jobs inside other jobs, and the cap.

## What was measured
Read-only on 12-26, 15:58 to 16:16, every 10 s, from Windows' own idle time per core (it misses nothing). A second sampler read the process list every 0.4 s for 12 minutes to catch short programs.

| | Typical (median) | 1 in 10 above |
|---|---|---|
| Cores reserved | 14 | 14 |
| Used inside the claims | 5.2 | 7.1 |
| **Job cores really busy, everything counted** | **8.8** | **12.2** |
| Her cores 0-1 busy (of 2) | 0.9 | 1.3 |
| Jobs waiting | 4 | 5 |
| Free RAM (of 64 GB) | 21.5 GB | - |

- **There are about 5 cores to win, not 9.** Work outside the claims takes 3 to 4 of the job cores: the virus scanner 0.5, Windows 0.5, the agents' own git, node and PowerShell commands.
- **`cpu.ps1` misses 1 core typically and up to 5.6.** It can't see a program that ends inside a sample. Some of our own processes also land in "outside the claims" when their parent has ended. Neither changes the finding that claims hold far more than they use; both make the free room look bigger than it is.
- **Per job:** game checks use 0.7-0.9 cores (peak 2.1), Rust builds 1.4-1.9 (peak 3.0), one long Rust test 0.9, the world freeze 1.75 of its 2. One `play.mjs` game held 3 cores for over 9 minutes using 0.03.
- **Memory per job:** game checks 2.4-5.2 GB, Rust builds 2.4-4.9 GB, a Rust test run 0.3 GB, the world freeze 0.9-2.2 GB. With no jobs about 35 GB is free.

**Jobs also land on the same cores.** The two `openpair` checks held 6 cores and were both on 13-15. At 16:26 a Rust build and a game were on 13-15 too.
- **Confirmed in the code:** `cores.mjs#corePlan` picks its cores after the claim, by reading and rewriting `check-cores.json` with no lock. Its write isn't atomic either, and a failed read counts as an empty list, which it then writes back. So two jobs can pick at once, and one bad read forgets every other job. The next job then starts from the top: 13-15.
- **Not traced:** which of the two happened. The pair's claims were granted 6 s apart, so the forgotten list is likelier than the same moment.
- **Effect on the numbers above: small.** The pair used 1.8 of its 3 cores on average, and those cores were full in 11% of the samples. So its use is somewhat understated. If the pair really wanted 1.5 or 2 times as much, this plan gives 6.6 jobs at once instead of 6.8, and today's 5 stays 5.

## The options on today's numbers
The sampled jobs replayed in a small simulation, with 10 and with 16 jobs wanting to run (rerun on the full 24 minutes):

| Option | Jobs at once | Time the job cores are over-full | Lowest free RAM |
|---|---|---|---|
| Today | 5.0 | 8-9% | 13 GB |
| Smaller claims alone (checks 1, Rust 2, world 2), shared cores | 8.7 | 49% | 0 GB |
| No limits, 10 jobs | 10 | 69% | 1 GB |
| No limits, 16 jobs | 16 | 99%, everything about 40% slower | **-17 GB** |
| Start check on cores only | 6.9-7.0 | 26-28% | -1 GB |
| Start check on cores and memory, 4 GB kept | 7.0-7.1 | 24-28% | 5 GB |
| **The same, 8 GB kept (this plan)** | **6.8-7.0** | **24-25%** | **5 GB** |

So about 7 jobs instead of 5, and keeping 8 GB instead of 4 costs almost nothing: on these jobs the cores fill up first. Jobs would use roughly 8 cores instead of 5-6. Free RAM can still dip under 8 GB, to 5 at worst here, because the check looks only when a job starts and jobs grow later.

**No limits at all.** Cores alone would survive it: Windows shares them and her two stay free. Memory would not. At 16 jobs Windows moves memory to disk, which slows her own programs too, and jobs can fail. Every job also slows down, so checks reach their time limits. The start check is the smallest thing that prevents both.

**Smaller claims alone** is the simplest edit and gives more jobs on paper. It loses because the numbers are guesses that go stale, it ignores the 3-4 cores of outside work and the memory, and a hand claim (`claim 4 mytree`) still holds cores all day. It is the fallback if the start check disappoints.

**What stays of cores.py:** `claim`, `release`, `list`, `cap`, the lock and the waiting line. The per-job CPU accounting goes.

## The questions the plan had to settle
- **A new job** counts in full for 60 s, then only through what the cores show. It is counted twice while it warms up, which is on the safe side.
- **Several jobs peaking at once** run slower. Nothing breaks: jobs are below normal priority and her two cores are outside their set. The start check stays shut until it passes. In the simulation demand peaked at 23 of 14.
- **Reading:** each call of `cores.py` keeps the per-core idle counters with their time in `cores.json.load`, and works out the mean since the kept ones once those are 20 s old. If the file is missing or over 2 minutes old, a claim takes a fresh 2-second reading before the lock. The file has that name because the write guard lets a worker write anything starting with `cores.json` (`twpaths.py#writable`), so `twpaths.py` needs no change. A write that fails is ignored: the next call takes its own reading. The board's `list` every minute keeps it current. If no reading is possible (Linux, AWS), every claim counts in full, as before T-7551.
- **Timing runs:** `bench_hold.ps1` claims with a new `--alone <mask>`. Those cores leave the shared set: the ledger drops them from both the number of job cores and the busy reading while the hold lives. The hold keeps pushing everything else off them.
  - **New jobs don't avoid the held cores themselves** (the check suggested it): a job pinned around them would stay off those cores after the hold ends, since the hold gives back only what it moved. The cost is up to 3 s on a held core per new job, as today.
  - **Two holds can't collide.** A hold doesn't pick like `corePlan`: it always takes the top cores, and only while it has `hold.lock` open, which it takes before the claim. The second waits.
  - **A fault this fixes:** the browser watcher re-pins every check's Chrome every 2 s, against the hold's push every 3 s. The last holds list 935, 422, 261 and 135 Chrome moves. With shared cores this would hit every check, so the re-pinning has to go in the same landing.
  - **Fairness test:** "the ledger is over its cap" stops meaning anything. A timing counts only if `held()` says so: `TW_CORE_HOLD` is set (a hold, or the laptop), the run has `--no-core-ledger`, or the computer isn't Windows (AWS sets neither). A bare `perf_bench run` still gives bytes and memory, and writes no ledger line or baseline, as an unfair run does today. A bare `edit_bench` on Windows refuses and names the hold command.
- **Two jobs on the same cores by accident** can't happen any more: nothing picks core numbers except a hold. Until old trees rebase, their checks still can, with each other. What is left is ordinary sharing when the cores are full, which Windows spreads over all 14.
- **A pair compared side by side** (tree against master):
  - **Counts or figures** (`edit-work.mjs`): start both, no hold. Sharing changes how long they take, not what they count.
  - **Seconds** (`openpair` was one): both sides in one script under one hold, `bench_hold.ps1 -Cores 6 -Run "<script that starts both>"`, with `TW_CORES=3` for each side. They then share the same 6 cores at the same priority with nobody else on them. Without a hold the sharing is even on average, but one side can start later, or get 2 workers where the other gets 3. `perf_bench.mjs compare`, which takes turns under a hold, stays the better choice where it fits.
  - A pair that waits for its other side holds nothing while it waits, so two pairs can no longer block each other.
  - This goes into `docs/orchestrator/agents.md` beside the bench command, in two lines.
- **Time limits:** I found 224 lines with limits. Loads and trip results get 1 to 30 minutes and are safe. The tight ones are the 3-10 s waits for a panel, a click or a stroke in `checks/lib/actions.mjs` and `checks/lib/play.mjs`, `t4214-waiting-clicks.mjs` (3 s) and `t2192-ferry-routes.mjs` (5 s of compute). Change none now. A check can also use more than its 2-3 cores at its peak, which helps it. Compare failures before and after (below).
- **World data:** the pool of 6 stays, counted by the jobs' numbers for their whole life, because it limits how much world data runs at once. `rebuildq.py` asks the same start check instead of doing its own sum. It still starts nothing while someone waits, and waits get shorter.
- **Other projects:** `isochrone/tools/terrain/launch.py`, `liveddensity/run_epochs.py` and hand claims keep the same commands, exit codes and last line. No edits.
- **Old copies in worktrees:** 15 of the 16 checkouts have today's `cores.py`, which adds up the numbers in the ledger. Left alone, they would wait forever behind a ledger adding to more than the cap. So each write by the new copy adds one row, `in-use`, with no pid, whose cores make the old sum come out at `cap` minus the measured room. It can be negative; the old code only adds it. New copies drop and rewrite it. Its `t` is set 5 h 55 min in the past, so old copies drop it themselves (their 6-hour rule) 5 minutes after the last new copy wrote it: a stale one can't mislead them for hours.
  - **Old benchmarks:** an old tree's `bench_gate.mjs` and `edit_bench.mjs` call `total` on the main tree's `cores.py`. So `total` stays until the follow-up, always answering 0 (fine). Without it they would refuse to run.
  - **`claimed(claims, pool)` keeps its form,** since the main tree's `rebuildq.py` calls it between the two landings, and for the world pool afterwards.

## What changes, by file
- **`cores.py`** (maps root)
  - New: `job_cores(cap)`, the one place that says which cores are hers; `reading()`; `free_ram()`; `room(cap, claims)`; `refusal(cap, claims, need, ...)`, the start check, returning the reason or nothing.
  - `cmd_claim` uses `refusal` and prints its reason ("waiting for 2 cores: 13 of 14 busy", "waiting for memory: 7 GB free"). `--timeout 0` works as now.
  - `cmd_list` marks jobs in their first minute. Its last line keeps its form, `claimed N of cap 14 (machine 16), free F`, with the measured numbers, so the board, `tasks.py`, `handoff.py` and old copies read it unchanged.
- **`win_pin.py`:** `job_cores` replaces `compute_reserved`. Builds already call `pin_self()` when they start, so callers of `pin_claimed` and `release_claimed` call `tie` and `untie` instead. `riders_check.py` never pinned itself at the start, so it also calls `pin_self()`.
- **`cores.mjs`:** `corePlan` claims, pins its own process to the shared set (or to `TW_CORE_MASK`) and returns the worker count. **`PLAN.n` is the granted number (or `TW_CORES`) and `PLAN.workers` is `Math.max(1, n - 1)`, never counted from the mask.** Today both come from the mask's cores: on the shared 14 a check would start 13 workers, and each side of a pair under a 6-core hold would start 5. The `cores:` log line prints `n` and the mask. Chrome inherits the pin. `watchChrome` only waits for the check to end and then stops its Chrome.
- **`lib.mjs#launchChrome`:** pins Chrome once, only when `TW_CORE_MASK` is set (the laptop bench needs it).
- **`play.mjs`:** takes its claim once at the start and keeps it, since a quiet game holds nobody back.
- **`bench_gate.mjs`:** one function `held()` replaces the cap and noise tests.
- **`agent_cargo.py#run_figures`:** no longer shrinks its claim or pins to one core. `RAYON_NUM_THREADS=1` stays.

## Deletes
- Choosing separate cores per job: `pick_cores`, `allocate_cores`, `release_cores`, `pin_claimed`, `release_claimed` and the registry functions in `win_pin.py`; `pickCores`, `readReserved` and the registry in `cores.mjs`; `TW_CORE_REGISTRY`.
- The 10-minute idle rule (T-7551): `snapshot`, `tree_cpu`, `measure`, `due`, `is_idle`, `AGENTS`, and the row keys `idle`, `cpu`, `seen`.
- Whose a claim without a pid is: `owner_of`, `owner_gone`, `owner`, `owner_born`. Such a claim matters for one minute; its row still goes after 6 hours.
- The ledger's `over`; `withinCap`, `claimedNow`, `noiseWatch`, `NOISY_OTHERS`; the "quietest cores" pick in `edit_bench.mjs`.
- `play.mjs`'s 2-second tick and `PAGE_BUSY`; the watcher's process listing every 2 s, part of the WMI service's 0.12 cores.
- The tests of all of these.
- **Follow-up landing, once no checkout has the old `cores.py`** (about 5 minutes): the `in-use` row, `cores.py total`, `check-cores.json` and its `pins` entry in `twpaths.py#ledgers`. Dropping `pins` earlier would make every old tree's build wait 2 s on a refused lock, twice. `lease()` in `cores.mjs` loses its re-taking when T-7904 deletes the MCP servers, its only other user.

## Readers
| Thing | Readers (master) | Owner after |
|---|---|---|
| Ledger sum, `claimed()` | rebuildq.py:539-540; board/build.py:222; board/watch.py:318; tasks.py:380; handoff.py:417; bench_gate.mjs:31 | `cores.py#room` |
| `cores.py total` | bench_gate.mjs:26; perf_bench.mjs:1013, 1045, 1079, 1082; edit_bench.mjs:1130, 1243 | `held()`; `total` itself goes in the follow-up |
| `noiseWatch` | perf_bench.mjs:855; edit_bench.mjs:1149 | deleted |
| `pin_claimed` / `release_claimed` | agent_cargo.py:1563, 1581, 1689, 1836, 1915; snap8800.py:187, 195; snaptrack.py:90, 95; snap_wasm.py:261, 268; riders_check.py:85-86 | `tie` / `untie` |
| `corePlan` | lib.mjs:87; play.mjs:285; edit-work.mjs:364; held-saves.mjs:262; old-save-survey.mjs:394; edit_bench.mjs:1148; mcp/session.mjs:201 | `cores.mjs` |
| `watchChrome`, `chromeAffinity` | lib.mjs:98-104 | `cores.mjs` |
| `TW_CORE_MASK` | bench_hold.ps1:143; laptop_bench.mjs:306; aws/userdata/bench.sh:89; edit_bench.mjs:1144 | unchanged for the first three |
| `cores-waiting.json` | rebuildq.py:524 | unchanged |
| Which cores are hers | win_pin.py `compute_reserved`; cores.mjs `readReserved` | `cores.py#job_cores` |

## Production files
- `trainworld/tools/win_pin.py#compute_reserved#compute_allowed_mask#pick_cores#registry_path#_registry_lock#_read_registry#_write_registry#allocate_cores#release_cores#pin_claimed#release_claimed`
- `trainworld/tools/rebuildq.py#why_not`
- `trainworld/tools/agent_cargo.py#_cargo_env#warm_seed#run_figures#main`
- `trainworld/tools/snap_wasm.py#build`
- `trainworld/tools/ops/snap8800.py#main`
- `trainworld/tools/ops/snaptrack.py#main`
- `trainworld/tools/release/riders_check.py#build_both`
- `trainworld/tools/ops/bench_hold.ps1`
- `trainworld/tools/bench_gate.mjs#withinCap#claimedNow#noiseWatch`
- `trainworld/tools/edit_bench.mjs#main`
- `trainworld/checks/cores.mjs#corePlan#readReserved#pickCores#watchChrome`
- `trainworld/checks/lib.mjs#launchChrome`
- `trainworld/checks/play.mjs#serve`
- `trainworld/tools/test_cores.py`
- `trainworld/tools/test_win_pin.py`
- `trainworld/tools/test_rebuildq.py`
- `trainworld/tools/test_agent_cargo.py`
- `trainworld/tools/ops/test_bench_hold.py`
- `trainworld/docs/orchestrator/agents.md`
- `trainworld/docs/code-map.md`

## Also changed, not held at launch
- `trainworld/tools/perf_bench.mjs#measure#compareSave#compare#main`
T-7919 still has this file declared but put it back as on master (its notes, 12-26), so nobody else edits it. Rebase before you change it.

## By hand, outside trainworld
Outside `trainworld/`: the worker edits and tests `cores.py` and `.gitignore` (add `cores.json.load` and `cores-waiting.json`) in its tree and leaves both uncommitted. The orchestrator lands them, and writes what a worker may not: `CLAUDE.md` and `trainworld/DECISIONS.md`.

**`CLAUDE.md`, "Sharing CPU cores", the two bullets become:**
> - **A long job** (more than 2 cores) asks first: `python cores.py claim <n> <name> --pid <pid> "what it is"`. It waits until the computer has room, then prints how many workers to use. All jobs share the job cores. After its first minute a claim holds nothing back. Trainworld's Playwright checks claim for themselves.
> - **Release when done**: `python cores.py release <name>`. A claim whose pid died is dropped on the next call. A detached job must pass `--pid`. A timing run goes through `trainworld/tools/ops/bench_hold.ps1`, which gets cores to itself.

**`DECISIONS.md`:** 2026-12-26 (Anita, T-7931): Nobody reserves cores. A job waits only to start, until the job cores and memory have room by measurement; 8 GB stays free for her. No limit at all would need about 17 GB more memory than there is at 16 jobs. Replaces T-7551's idle rule. notes/T-7931-plan.md

## Tests
In `test_cores.py`, with made-up readings, clocks and memory; nothing waits a minute. New tests here and in `test_win_pin.py` cite `CLAUDE.md` "Sharing CPU cores". Each must show:
- A ledger adding to 20 with 8 cores busy starts a job that needs 2; with 13 busy it waits.
- A job 30 s old counts in full, at 61 s it doesn't.
- Low memory refuses with the memory reason; the first job starts anyway when no other lives.
- A hold's cores leave both the count and the busy reading.
- With no reading, claims count in full. A missing or old reading file makes a claim take its own 2-second one, and a refused write to it changes nothing.
- With cap 10, job cores are 6-15 and room is counted out of 10.
- An old copy's 6-hour rule drops the `in-use` row 5 minutes after it was written.
- The sum an old copy would make equals `cap` minus the measured room, with cap 14 and cap 10, also when the `in-use` row is negative.
- The existing tests of the waiting line, the pool, nesting and the lock pass unchanged.

`test_win_pin.py`: a build and its child run on every job core and never on 0-1. Existing tie tests stay.

`test_bench_hold.py`: two holds started at the same moment never claim at the same time. It runs the script's copy with a stand-in `cores.py` that notes when it is called, takes a few seconds and refuses, so no process is moved. (The present test only has the lock already taken.)

**Done command:** `venv/Scripts/python.exe -m unittest trainworld/tools/test_cores.py trainworld/tools/test_win_pin.py trainworld/tools/test_rebuildq.py trainworld/tools/test_agent_cargo.py`

**Then one game, on the tree's own Vite** (both commands are allowed for workers): `node trainworld/checks/play.mjs start nyc --port <port>`, then `node trainworld/checks/play.mjs stop --port <port>`. The game's log must say `chrome at close` with affinity 0xFFFC only, and its `cores:` line `demandWorkers 2` (3 granted, minus one). Build the tree's WASM before editing `cores.py`, and run this game only after the tests pass: from then on the tree's new `cores.py` writes the shared ledger.

`trainworld/tools/ops/test_bench_hold.py` is refused for workers, so the orchestrator runs it (step B3).

## Switching over while jobs run
From the maps root in Git Bash, for a tree named `t7931`. Nothing here stops a running job.

**A. `cores.py` by hand**

| | Command | Must be true after | Go back |
|---|---|---|---|
| A1 | `ls trainworld/data/work/landing.lock` and `venv/Scripts/python.exe cores.py list` | No such file, and no `benchhold` row. Otherwise wait | - |
| A2 | `git status --short cores.py CLAUDE.md .gitignore` and `git diff --stat $(git -C .tw-trees/t7931 merge-base master HEAD) master -- cores.py .gitignore` | Both print nothing. Otherwise someone changed them since: merge first | - |
| A3 | `cp cores.py artifacts/trainworld/scratch/t7931/cores-old.py` | The file exists | - |
| A4 | `cp .tw-trees/t7931/cores.py cores.py.new && mv -f cores.py.new cores.py` | `cmp cores.py .tw-trees/t7931/cores.py` prints nothing. "Permission denied" means someone was reading it: repeat | `cp artifacts/trainworld/scratch/t7931/cores-old.py cores.py.new && mv -f cores.py.new cores.py` |
| A5 | `venv/Scripts/python.exe cores.py list` | Same jobs as in A1, last line `claimed N of cap 14`, N near the real use. No traceback | as A4 |
| A6 | `venv/Scripts/python.exe cores.py claim 1 switch-test --timeout 120 "switch check"`, then `venv/Scripts/python.exe cores.py release switch-test` | Prints 1, or the reason it waits; then `released switch-test` | as A4 |
| A7 | `venv/Scripts/python.exe .tw-trees/<any older tree>/cores.py list` | An old copy reads the new ledger: an `in-use` row, and `claimed` within 1 of A5's plus any job started since | as A4 |
| A8 | `cp .tw-trees/t7931/.gitignore .gitignore`, and paste the `CLAUDE.md` text above with Edit | `git diff --stat -- cores.py CLAUDE.md .gitignore` lists those three only | `git restore CLAUDE.md .gitignore`, and as A4 |
| A9 | `node trainworld/checks/agent-tree.mjs commit -m "Cores are shared: a job waits only until the computer has room (T-7931)." -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>" -- cores.py CLAUDE.md .gitignore` | `git show --stat HEAD` lists those three. This command takes `landing.lock`, so no landing can come in between | See below |

**Going back after A9:** `git diff --stat <A9's commit> -- cores.py CLAUDE.md .gitignore` must print nothing (otherwise take A9's lines out by hand). Then `git restore --source=<A9's commit>~1 -- CLAUDE.md .gitignore`, `cores.py` as A4, and `node trainworld/checks/agent-tree.mjs commit -m "Take back the shared cores (T-7931)." -m "Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>" -- cores.py CLAUDE.md .gitignore`. Not `git revert`: it skips `landing.lock` and rewrites `cores.py` while jobs may be reading it.

After any step back, old code reads the ledger as it is and the `in-use` row goes by itself within 5 minutes. If more cores than the cap are claimed by then, nothing new starts until some jobs end.

**B. The `trainworld/` part, straight after**

| | Command | Must be true after | Go back |
|---|---|---|---|
| B1 | `git -C .tw-trees/t7931 restore --staged --worktree cores.py .gitignore` | `git -C .tw-trees/t7931 status --short` shows only `trainworld/` paths (`agent-tree.mjs` refuses others). The edits are safe in A9's commit | - |
| B2 | `node trainworld/checks/agent-tree.mjs rebase t7931` | `git -C .tw-trees/t7931 diff --stat master -- cores.py` prints nothing | - |
| B3 | In the tree: `../../venv/Scripts/python.exe -m unittest trainworld/tools/ops/test_bench_hold.py` | OK | - |
| B4 | The usual `agent-tree.mjs finish t7931 ...`, then the `DECISIONS.md` line | It lands | With no `landing.lock` there, `git revert --no-edit <this landing's commit>`; then go back after A9 as above |
| B5 | The next real timing run through `bench_hold.ps1` | Its summary's `lateNames` has few or no `chrome` | as B4 |

Between A and B, old pinning may put two jobs on the same cores: slower for some minutes, nothing worse. Running jobs finish on their old cores, and old trees keep pinning separate cores until they rebase, so the full gain comes as they do.

## How success is measured
Same two samplers, 20 minutes each, at a time when at least 2 jobs wait: `cpu.ps1`, and `sample.py` with `report.py`, which count short programs, memory and waits. Keep all three in `artifacts/trainworld/scratch/t7931/`. Take the "before" sample on the day, before step A.

- **Better:** more jobs running at once, fewer waiting, and more used inside the claims than the "before" sample.
- **Not worse:** her cores 0-1 no busier than before, and free RAM mostly above 8 GB, never under 4.
- **Checks:** a week of `artifacts/trainworld/standing/runs.jsonl` against the week before: no more "flaky" results or timeouts on the same commits. If the tight waits fail more, raise those waits.
- **Timing runs:** the first hold's summary lists few or no Chrome moves.

## What the player will see
Nothing. No player text, no changelog item, no track rule rows added or removed, no edit-time work. No goal in `GOALS.md` is touched.

**Derived state:** the busy reading (rebuilt by the next call) and, until the follow-up, the `in-use` row, rewritten on every save.

## Not sure
- **The sample is 17 minutes of one afternoon**, and the simulation repeats those jobs. A day of mostly Rust builds would gain less.
- **14 job cores are 7 real ones with two halves each.** Going from 9 to 12 busy gives less than a third more work.
- **5 GB per job and 60 seconds** are read off today's jobs. A check on the biggest saves can take more than 5 GB, and more than a minute to get there.
- **Linking and Chrome's own helper threads** may now spread over all 14 cores for seconds at a time.

## Estimate and builder
About 60-75 minutes for the worker plus 15 for the hand landing. T-7551 took 25 minutes and T-7597 39, each for about a third of this. One landing; if it runs over, `play.mjs` and `run_figures` can wait for the follow-up. Builder: Claude Opus, since a wrong start check stalls every agent quietly.

VERDICT: simplest
