# T-7551 plan: a claim that does nothing for 10 minutes stops counting until it works again

## The rule

**A claim whose processes have done nothing for 10 minutes stops counting against the cap, and counts again as soon as they work.**

The row stays in the ledger and only its weight changes. The rule needs no notice, re-claim, or "keep my cores" flag, and no caller changes.

| Option | Verdict |
|---|---|
| Every claim must name a pid and ends with it | Half exists already: a dead pid drops the claim. It misses live but idle processes, and requiring a pid breaks workers, whose allowed form is `claim <n> <tree>` (`worker_allowlist.py:286`). |
| Drop an idle claim | Rejected. If the job resumes, it runs with no row, so the ledger hands out its cores twice and nobody can see it. |
| Lower a claim to what it used | Rejected. Jobs alternate between one core and all of them, so a lowered claim is wrong at the next parallel step. |
| Short time limit with no pid | Rejected. A 40-minute job under a hand claim would lose its cores halfway. |
| **Stop counting while idle** | Chosen. A wrong guess corrects itself at the next measurement. |

**What it won't fix:** a claim of 4 cores that uses 1 keeps all 4. The rule recovers only claims doing nothing. How much of the 12-23 gap (13 reserved, 8 working) was that kind is unknown, apart from the 2-core hand claim.

## How it measures

Measuring happens inside `update()` in `cores.py`, right after `prune`, so every `claim`, `list`, `total` and `release` can do it. A waiting claim already calls `update()` every 3 seconds. The board watch calls `list` every 60 seconds while it runs (`BUSY_POLL`).

1. **When:** only if some row was last measured 30 or more seconds ago. Otherwise there is no extra work.
2. **One Windows call:** `NtQuerySystemInformation(SystemProcessInformation)` returns pid, parent, start time, CPU time and name for every process. It needs no per-process handles and starts no PowerShell. If it fails, or the machine is not Windows, nothing is measured and every claim counts as today.
3. **Sum the CPU seconds** of the claim's process and its descendants. A child that started before its supposed parent is a reused pid and is skipped, as in `ancestors()`.
4. **Compare with the row's last figure.** A change of at least 5% of one core over the gap, up or down, means it worked: `idle = 0`. A drop counts because it means a busy child ended.
   A paused game may read as idle at this line: `play.mjs` gives its cores back after 8 quiet seconds anyway, and a claim that wakes up counts again.
5. **Otherwise** `idle += min(gap, 90 s)`. An hour in which nobody looked therefore adds only 90 seconds. Work by children that came and went unseen can't make a claim look idle for 10 minutes.
6. At `idle >= 600`, `claimed()` skips the row.

Each row gains three keys: `cpu`, `seen`, `idle`. They live in the row because older copies of `cores.py` keep unknown row keys but discard unknown top-level ones (`save()`).

**Child claims need care.** `cmd_claim` uses `claimed(outer)` in three places to size a claim made inside another. Those must use the plain sum of `cores`. Otherwise a child starting inside an idle claim is granted 0.

### Claims with no pid

When `--pid` is missing, the row also stores `owner` and `owner_born`:

- the owner is the nearest ancestor named `claude.exe`, `agy.exe` or `codex.exe`, otherwise `TW_CLAIM_PID` if set and alive (a builder's `TW_CLAIM_PID` lives only as long as one command)
- `pid` stays null, so nesting works exactly as now
- the claim ends when its owner ends, or after 6 hours as today
- its CPU is the owner's descendants, minus the process trees of claims that name their own pid
- with no owner found, only the 6-hour limit applies

`claude.exe`, `agy.exe` and `codex.exe` never count their own CPU in any claim, only their children's. Otherwise an agent that is only talking looks like a running job.

A no-pid claim prints one line on **stderr**: `no --pid: counted while this session runs something; a detached job needs --pid`. Stdout still ends with the number.

**Known limits**
- Two no-pid claims in one session are judged together, so work under either keeps both.
- A detached job claimed without `--pid` stops counting after 10 minutes, because its parent link is gone. The stderr line and `CLAUDE.md` say so.

## Jobs that go quiet

| Job | What happens |
|---|---|
| Timing run | A running game and `bench_hold.ps1`'s 3-second loop should both stay above 5%; the builder confirms this. If a run does go idle, the hold still pushes other processes off its cores. |
| Between two steps | Under 10 minutes: nothing. Longer: it stops counting, then counts again within about 30 seconds of the next measurement. |
| Long download in a world run | The same. Its cores are lent out meanwhile. |
| Compile about to start | A new claim starts at `idle = 0`, so it has 10 minutes. |
| `play.mjs` | Unchanged. It already gives its claim back after 8 quiet seconds. |

**What the job sees:** nothing. `release` works as before. `list` puts `idle 12m, not counted:` at the front of the note, which `board/build.py` already parses.

**It can go over the cap briefly.** If the cores were lent and the idle job resumes, both run until one ends. Only making every job ask before each step would prevent that. In that case:
- the ledger shows the true total, over the cap
- nothing new is granted until it falls
- `total --since` makes a timing run refuse its result, which is correct

## Old callers and old copies

- Commands, exit codes and the last stdout line do not change. `isochrone/tools/terrain/launch.py` and `liveddensity/run_epochs.py` already pass `--pid`.
- `rebuildq.py` calls `ledger.claimed()`, so it sees lent cores with no edit.
- Trees not yet rebased, and claims already waiting at landing, run the old code and count idle rows in full. They wait longer than needed. They can also mark the ledger "over the cap" when it isn't, which could make one timing run refuse its result. This ends as trees rebase.

## What it deletes

Almost nothing: about 70 lines added to `cores.py`, about 5 replaced. It is worth it because it covers every project with no caller edits, and the alternatives put a flag or a re-claim in each job.

`gemini_agent.release_cores` becomes nearly redundant, since a worker's claim now ends with its runner. Leave it: removing it touches three runners and their tests to save about five lines. Fold it into the next change to those files.

## Test

In `trainworld/tools/test_cores.py`, with the test's own ledger. Nothing waits 10 minutes.

**Made-up process lists and clock**, calling `measure(claims, procs, now)`:
- 20 quiet samples 30 s apart: the claim stops counting. One busy sample: it counts again.
- A single 2-hour gap adds 90 seconds.
- A busy grandchild keeps the claim; a reused pid does not.
- An agent program's own CPU is ignored, and so is a separately claimed tree under a no-pid owner.
- A failed snapshot changes nothing.

**Real processes**, cap 4:
1. A sleeping process holds 4. `list` records its CPU.
2. The test edits the row to `idle: 590` and moves `seen` back 60 s.
3. `claim 3 --timeout 0` from a process beside it is granted.
4. The sleeper's child spins for 3 s and `seen` moves back 31 s. `list` shows 7 of cap 4, and another claim is refused.
5. A child claim inside an idle claim gets the outer claim's count, never 0.

**Builder's measurements, reported before landing**
- Time of one snapshot on this machine. Target: under 50 ms. If it is over, raise the 30-second spacing.
- CPU share of working claims, a `bench_hold` run, and an idle Claude session with its helper processes. The 5% must sit below the first two and above the third. If no single number does, stop and report. Readings: T-7551.md.

## Landing

**One landing, after 0.5.1 is out.** About 15 minutes for the agent, mostly test runs and the CPU readings, plus about 5 for the orchestrator. This is from my own writing speed, not from the finished-task log.

`agent-tree.mjs` refuses changes outside `trainworld/` (`preflight`, line 808), so the orchestrator lands it by hand:

1. The worker edits and tests in its tree, which has its own copy of `cores.py`, and reports without committing.
2. With no landing under way, check that master's copies of the four files have not changed since the tree's base.
3. Copy the four files to the main tree. Write `cores.py` under a temporary name and rename it over the old one, so no caller reads half a file.
4. Run `venv\Scripts\python.exe -m unittest trainworld/tools/test_cores.py`, then `python cores.py list`.
5. Commit the four paths explicitly in one commit, then remove the tree with `agent-tree.mjs`.

To undo it, revert that commit. The old code ignores the extra row keys.

**Doc edits**
- `cores.py` top comment: the rule, and no-pid claims.
- `CLAUDE.md` "Sharing CPU cores": add "A claim that does nothing for 10 minutes stops counting until it works again. A detached job must pass `--pid`."
- `trainworld/DECISIONS.md`: one line with the reason for lending over dropping, and the brief overrun.

## Production files

- `trainworld/DECISIONS.md`
- `trainworld/tools/test_cores.py`

And two at the maps root, which the board can't list: the core ledger script and the root CLAUDE.md.

VERDICT: PASS - ready to build after 0.5.1, provided the builder's CPU readings support the 5% line
