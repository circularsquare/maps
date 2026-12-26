# T-7931 plan: nobody reserves cores; a job only waits at the start until the computer has room

Written 2026-12-26 against master ea414ec3f. No code was run or changed. Anita: "i imagine like just not reserving at all might be an improevment in some ways tbh". This plan is that, plus a check at the start of each job.

## The rule
**A job starts when the 14 job cores and the memory have room for it by measurement. After its first minute its number holds nothing back.**

- **Shared cores:** every job may run on all the job cores (2-15) at below-normal priority. Windows shares them out.
- **Room** = 14 - how busy those cores were over the last 20 seconds or more - the full number of every job younger than 60 s. A job starts when room covers its `--min`.
- **Memory:** a job starts only if at least 4 GB of RAM would stay free, counting 5 GB for itself and 5 GB for each job younger than 60 s.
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

## The options on today's numbers
The sampled jobs replayed in a small simulation, with 10 and with 16 jobs wanting to run:

| Option | Jobs at once | Time the job cores are over-full | Lowest free RAM |
|---|---|---|---|
| Today | 5.0 | 8-9% | 11 GB |
| Smaller claims alone (checks 1, Rust 2, world 2), shared cores | 8.7 | 51% | 1 GB |
| No limits, 10 jobs | 10 | 69% | -2 GB |
| No limits, 16 jobs | 16 | 99%, everything about 40% slower | **-20 GB** |
| Start check on cores only | 7.0 | 25% | 2 GB |
| **Start check on cores and memory (this plan)** | **7.1** | **24%** | **5 GB** |

So about 7 jobs instead of 5. Jobs would use roughly 8 cores instead of 5-6.

**No limits at all.** Cores alone would survive it: Windows shares them and her two stay free. Memory would not. At 16 jobs Windows moves memory to disk, which slows her own programs too, and jobs can fail. Every job also slows down, so checks reach their time limits. The start check is the smallest thing that prevents both.

**Smaller claims alone** is the simplest edit and gives more jobs on paper. It loses because the numbers are guesses that go stale, it ignores the 3-4 cores of outside work and the memory, and a hand claim (`claim 4 mytree`) still holds cores all day. It is the fallback if the start check disappoints.

**What stays of cores.py:** `claim`, `release`, `list`, `cap`, the lock and the waiting line. The per-job CPU accounting goes.

## The questions the plan had to settle
- **A new job** counts in full for 60 s, then only through what the cores show. It is counted twice while it warms up, which is on the safe side.
- **Several jobs peaking at once** run slower. Nothing breaks: jobs are below normal priority and her two cores are outside their set. The start check stays shut until it passes. In the simulation demand peaked at 24 of 14.
- **Reading:** each call of `cores.py` keeps the per-core idle counters with their time in `cores-load.json`, and works out the mean since the kept ones once those are 20 s old. If they are over 2 minutes old, a claim takes a fresh 2-second reading before the lock. The board's `list` every minute keeps it current. If no reading is possible (Linux, AWS), every claim counts in full, as before T-7551.
- **Timing runs:** `bench_hold.ps1` claims with a new `--alone <mask>`. Those cores leave the shared set: the ledger drops them from both the 14 and the busy reading while the hold lives. The hold keeps pushing everything else off them.
  - **A fault this fixes:** the browser watcher re-pins every check's Chrome every 2 s, against the hold's push every 3 s. The last holds list 935, 422, 261 and 135 Chrome moves. With shared cores this would hit every check, so the re-pinning has to go in the same landing.
  - **Fairness test:** "the ledger is over its cap" stops meaning anything. A timing counts only if it ran under a hold (or on AWS or the laptop, where nothing else runs). A bare `perf_bench run` still gives bytes and memory, and writes no ledger line or baseline, as an unfair run does today. A bare `edit_bench` on Windows refuses and names the hold command.
- **Time limits:** I found 224 lines with limits. Loads and trip results get 1 to 30 minutes and are safe. The tight ones are the 3-10 s waits for a panel, a click or a stroke in `checks/lib/actions.mjs` and `checks/lib/play.mjs`, `t4214-waiting-clicks.mjs` (3 s) and `t2192-ferry-routes.mjs` (5 s of compute). Change none now. A check can also use more than its 2-3 cores at its peak, which helps it. Compare failures before and after (below).
- **World data:** the pool of 6 stays, counted by the jobs' numbers for their whole life, because it limits how much world data runs at once. `rebuildq.py` asks the same start check instead of doing its own sum. It still starts nothing while someone waits, and waits get shorter.
- **Other projects:** `isochrone/tools/terrain/launch.py`, `liveddensity/run_epochs.py` and hand claims keep the same commands, exit codes and last line. No edits.
- **Old copies in worktrees:** 15 of the 16 checkouts have today's `cores.py`, which adds up the numbers in the ledger. Left alone, they would wait forever behind a ledger adding to more than 14. So each write by the new copy adds one row, `in-use`, with no pid, whose cores make the old sum come out at 14 minus the measured room. It can be negative; the old code only adds it. New copies drop and rewrite it.

## What changes, by file
- **`cores.py`** (maps root)
  - New: `job_cores(cap)`, the one place that says which cores are hers; `reading()`; `free_ram()`; `room(cap, claims)`; `refusal(cap, claims, need, ...)`, the start check, returning the reason or nothing.
  - `cmd_claim` uses `refusal` and prints its reason ("waiting for 2 cores: 13 of 14 busy", "waiting for memory: 7 GB free"). `--timeout 0` works as now.
  - `cmd_list` marks jobs in their first minute. Its last line keeps its form, `claimed N of cap 14 (machine 16), free F`, with the measured numbers, so the board, `tasks.py`, `handoff.py` and old copies read it unchanged.
- **`win_pin.py`:** `job_cores` replaces `compute_reserved`. Builds already call `pin_self()` when they start, so callers of `pin_claimed` and `release_claimed` call `tie` and `untie` instead. `riders_check.py` never pinned itself at the start, so it also calls `pin_self()`.
- **`cores.mjs`:** `corePlan` claims, pins its own process to the shared set (or to `TW_CORE_MASK`) and returns the worker count. Chrome inherits the pin. `watchChrome` only waits for the check to end and then stops its Chrome.
- **`lib.mjs#launchChrome`:** pins Chrome once, only when `TW_CORE_MASK` is set (the laptop bench needs it).
- **`play.mjs`:** takes its claim once at the start and keeps it, since a quiet game holds nobody back.
- **`bench_gate.mjs`:** one function `held()` replaces the cap and noise tests.
- **`agent_cargo.py#run_figures`:** no longer shrinks its claim or pins to one core. `RAYON_NUM_THREADS=1` stays.

## Deletes
- Choosing separate cores per job: `pick_cores`, `allocate_cores`, `release_cores`, `pin_claimed`, `release_claimed` and the registry functions in `win_pin.py`; `pickCores`, `readReserved` and the registry in `cores.mjs`; `check-cores.json`, `TW_CORE_REGISTRY` and the `pins` entry in `twpaths.py`.
- The 10-minute idle rule (T-7551): `snapshot`, `tree_cpu`, `measure`, `due`, `is_idle`, `AGENTS`, and the row keys `idle`, `cpu`, `seen`.
- Whose a claim without a pid is: `owner_of`, `owner_gone`, `owner`, `owner_born`. Such a claim matters for one minute; its row still goes after 6 hours.
- `cores.py total`, the ledger's `over`; `withinCap`, `claimedNow`, `noiseWatch`, `NOISY_OTHERS`; the "quietest cores" pick in `edit_bench.mjs`.
- `play.mjs`'s 2-second tick and `PAGE_BUSY`; the watcher's process listing every 2 s, part of the WMI service's 0.12 cores.
- The tests of all of these.
- **Follow-up landing:** the `in-use` row, once no checkout has the old `cores.py` (about 5 minutes). `lease()` in `cores.mjs` loses its re-taking when T-7904 deletes the MCP servers, its only other user.

## Readers
| Thing | Readers (master) | Owner after |
|---|---|---|
| Ledger sum, `claimed()` | rebuildq.py:539-540; board/build.py:222; board/watch.py:318; tasks.py:380; handoff.py:417; bench_gate.mjs:31 | `cores.py#room` |
| `cores.py total` | bench_gate.mjs:26; perf_bench.mjs:1013, 1045, 1079, 1082; edit_bench.mjs:1130, 1243 | deleted, `held()` |
| `noiseWatch` | perf_bench.mjs:855; edit_bench.mjs:1149 | deleted |
| `pin_claimed` / `release_claimed` | agent_cargo.py:1563, 1581, 1689, 1836, 1915; snap8800.py:187, 195; snaptrack.py:90, 95; snap_wasm.py:261, 268; riders_check.py:85-86 | `tie` / `untie` |
| `corePlan` | lib.mjs:87; play.mjs:285; edit-work.mjs:364; held-saves.mjs:262; old-save-survey.mjs:394; edit_bench.mjs:1148; mcp/session.mjs:201 | `cores.mjs` |
| `watchChrome`, `chromeAffinity` | lib.mjs:98-104 | `cores.mjs` |
| `TW_CORE_MASK` | bench_hold.ps1:143; laptop_bench.mjs:306; aws/userdata/bench.sh:89; edit_bench.mjs:1144 | unchanged for the first three |
| `cores-waiting.json` | rebuildq.py:524 | unchanged |
| Which cores are hers | win_pin.py `compute_reserved`; cores.mjs `readReserved` | `cores.py#job_cores` |

## Production files
- `trainworld/tools/win_pin.py#compute_reserved#compute_allowed_mask#pick_cores#registry_path#_registry_lock#_read_registry#_write_registry#allocate_cores#release_cores#pin_claimed#release_claimed`
- `trainworld/tools/twpaths.py#ledgers`
- `trainworld/tools/rebuildq.py#why_not`
- `trainworld/tools/agent_cargo.py#_cargo_env#warm_seed#run_figures#main`
- `trainworld/tools/snap_wasm.py#build`
- `trainworld/tools/ops/snap8800.py#main`
- `trainworld/tools/ops/snaptrack.py#main`
- `trainworld/tools/release/riders_check.py#build_both`
- `trainworld/tools/ops/bench_hold.ps1`
- `trainworld/tools/bench_gate.mjs#withinCap#claimedNow#noiseWatch`
- `trainworld/tools/perf_bench.mjs#measure#compareSave#compare#main`
- `trainworld/tools/edit_bench.mjs#main`
- `trainworld/checks/cores.mjs#corePlan#readReserved#pickCores#watchChrome`
- `trainworld/checks/lib.mjs#launchChrome`
- `trainworld/checks/play.mjs#serve`
- `trainworld/tools/test_cores.py`
- `trainworld/tools/test_win_pin.py`
- `trainworld/tools/test_rebuildq.py`
- `trainworld/tools/test_agent_cargo.py`
- `trainworld/docs/orchestrator/agents.md`
- `trainworld/docs/code-map.md`
- `trainworld/DECISIONS.md`

Outside `trainworld/`, landed by hand: `cores.py`, the "Sharing CPU cores" section of `CLAUDE.md`, and `.gitignore` (add `cores-load.json` and `cores-waiting.json`).

## Tests
In `test_cores.py`, with made-up readings, clocks and memory; nothing waits a minute. Each must show:
- A ledger adding to 20 with 8 cores busy starts a job that needs 2; with 13 busy it waits.
- A job 30 s old counts in full, at 61 s it doesn't.
- Low memory refuses with the memory reason; the first job starts anyway when no other lives.
- A hold's cores leave both the count and the busy reading.
- With no reading, claims count in full.
- The sum an old copy would make equals 14 minus the measured room, also when the `in-use` row is negative.
- The existing tests of the waiting line, the pool, nesting and the lock pass unchanged.

`test_win_pin.py`: a build and its child run on every job core and never on 0-1. Existing tie tests stay.

**Done command:** `venv\Scripts\python.exe -m unittest trainworld/tools/test_cores.py trainworld/tools/test_win_pin.py trainworld/tools/test_rebuildq.py trainworld/tools/test_agent_cargo.py trainworld/tools/ops/test_bench_hold.py`, then `node trainworld/checks/edit-work.mjs <tree> --saves typical` once. Its log must show Chrome at close on mask 0xFFFC.

## Switching over while jobs run
1. Take the "before" sample on the day, with jobs waiting.
2. With no landing and no bench hold running, put the new `cores.py` in the main tree: write it under a temporary name, then rename. Keep the ledger file. Commit it by path with `CLAUDE.md` and `.gitignore`. Old callers work with it at once, since their commands haven't changed.
3. Land the `trainworld/` part straight after (`agent-tree.mjs` refuses outside files, so the tree first drops its `cores.py` edit and rebases). In between, old pinning may put two jobs on the same cores: slower for some minutes, nothing worse.
4. Running jobs finish on their old cores. Old trees keep pinning separate cores until they rebase, so the full gain comes as they do.
5. **To undo:** revert both commits. Old code reads the ledger as it is; delete the `in-use` row by hand.

## How success is measured
Same two samplers, 20 minutes each, at a time when at least 2 jobs wait: `cpu.ps1`, and `sample.py` with `report.py`, which count short programs, memory and waits. All three are in the orchestrator's scratchpad (`t7931/` for the last two); copy them to `artifacts/trainworld/scratch/t7931/` first, or they are lost.

- **Better:** more jobs running at once, fewer waiting, and more used inside the claims than the "before" sample.
- **Not worse:** her cores 0-1 no busier than before, and free RAM never under 4 GB.
- **Checks:** a week of `artifacts/trainworld/standing/runs.jsonl` against the week before: no more "flaky" results or timeouts on the same commits. If the tight waits fail more, raise those waits.
- **Timing runs:** the first hold's summary lists few or no Chrome moves.

## What the player will see
Nothing. No player text, no changelog item, no track rule rows added or removed, no edit-time work. No goal in `GOALS.md` is touched.

**Derived state:** the busy reading (rebuilt by the next call) and, until the follow-up, the `in-use` row, rewritten on every save.

## Not sure
- **The sample is 17 minutes of one afternoon**, and the simulation repeats those jobs. A day of mostly Rust builds would gain less.
- **14 job cores are 7 real ones with two halves each.** Going from 9 to 12 busy gives less than a third more work.
- **5 GB per job, 4 GB kept and 60 seconds** are read off today's jobs. A check on the biggest saves can take more than 5 GB, and more than a minute to get there.
- **Linking and Chrome's own helper threads** may now spread over all 14 cores for seconds at a time.

## Estimate and builder
About 60-75 minutes for the worker plus 15 for the hand landing. T-7551 took 25 minutes and T-7597 39, each for about a third of this. One landing; if it runs over, `play.mjs` and `run_figures` can wait for the follow-up. Builder: Claude Opus, since a wrong start check stalls every agent quietly.

VERDICT: simplest that also protects memory. Simpler exists (smaller claims on shared cores, about 20 minutes), but it goes stale and has no memory limit.
