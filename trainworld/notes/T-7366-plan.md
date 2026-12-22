# T-7366 plan: a landing starts over only for something its checks read, and holds nobody's commits

**Call made mid-build, 12-21 12:13 (orchestrator, to t7366):** T-7356 lands first, in about 10 minutes. In checks/agent-tree.mjs it only exports wasmMarkers and readStamp. Before you report, rebase with agent-tree.mjs rebase t7366 and keep both changes. If its commit is not on master yet when you are done, report anyway; I will ask for the rebase then.

**Call made mid-build, 12-21 12:21 (orchestrator, to t7366):** Good. The failing test is your own new one, so fix its scope: the reader scan covers tracked files that tests which really run read (skip ignored tests and untracked artifacts). Then rerun the suites one file per command (node --test takes one file at a time in the allowlist), the queue and lock tests, and gates.mjs, all after your rebase. Another landing may move master again; rebase once more only if it touches your files.

**Calls after Neon's check, 12-21 (orchestrator); they win over the tables below:**
- `tools/agent_cargo.py`, `tools/twpaths.py`, `tools/progress.py` and `tools/win_pin.py` always restart the checks: every sim/ landing runs them.
- `restarts` also takes whether the landing has `--deletes`. With it, every code file under trainworld/ outside notes/ counts.
- `docs/track-rules.md` counts when the landing touches `sim/src/` or `app/src/`: its gate reads it. Other docs don't.
- `pipeline/borders.json` stays out for sim/ landings, for the stamp's reason given below. It counts for a landing that changes app/ code importing it or pipeline/, since those checks have no stamp. Check the same for the other files in `run_commit.OUTPUTS`.
- This is landing A, for T-7366. Landing B is T-7377.

No track rules (0 rows added, 0 removed), no player-visible change, no goal touched. Paths are under `trainworld/`. Two landings: A is this task, B a new one.

**Differs from what was asked:** no hold on commits is built. With part 1 in, a hold would save about a minute per landing, so there is nothing to set, release or remember.

## What really happened (finish logs, 12-21)
- The restarts were real but short. T-7334 ran the full Rust suite once (844 s). After `borders.json` and after the `.claude` commit it repeated the other checks in 67 s and 44 s, and Rust answered "already passed on this sim/" in about 4 s (`agent_cargo.py`'s `tw-sim-tested` stamp). Holding two sessions saved minutes, not a suite.
- Of 44 looks at a moved or unmoved master, 13 started over. Replayed by hand against the rule below, 7 would have stood: `changelog/next.json` 3 times, `borders.json` twice, a game json sync once, `.claude` once. Of the other 6, four met app/ or checks/ code (about a minute or less each) and two (T-6558) met another landing's sim/ code: full suites of 843 s and 1,552 s.
- The real risk is `LAND_ATTEMPTS` (4): each unrelated commit uses one up, and the fourth fails the landing. T-7334 used two.
- `borders.json` is not unread: two Rust tests open it (`demand/cross.rs`, `demand/intercity/tests.rs`: closed borders stay closed). They have not rerun for it since T-7322, because the stamp covers sim/ only.

## Model and invariant
**A landing's checks stand while master has moved only through files that can't change this landing's result.** One function decides, from the moved paths and the landing's own files. Anything it has no line for counts, so an unknown file costs a minute and never a wrong pass.

What each check reads, from its command (`landing-checks.mjs` `landingChecks`):

| Check | Runs for | Reads |
|---|---|---|
| gates | every landing | the landing's own files; docs; code named by `docs/track-rules.md` in sim/, app/, checks/; with `--deletes`, all code |
| rust tests | sim/ | sim/, checks/fixtures, the root `.save` files; from app/: `countryIncome.json`, `maxVehicles.json`, `registry.json`, `market-rows.json`, `trackSpecs.ts`, `income.ts`, `purposeTable.ts`, `saveFile.ts`, `vite.config.ts`; from pipeline/: `longhaul.json`, `border_pairs.json`, `net_commuting.json`, `borders.json`, `world_plan.json`, `readsave.py` |
| typecheck | app/ | app/ with its json, sim/ (through the WASM bindings), `pipeline/longhaul.json` |
| ruff | Python | the landing's own files, `ruff.toml` |
| pipeline tests | pipeline/ Python | pipeline/, tools/, checks/ |
| held saves | save loading | the built WASM, app/, checks/ (saves are outside git and carry their own hash) |

So a moved path is judged by the first line that fits:

| Moved path | Restarts the checks |
|---|---|
| a file this landing also changes | yes, always |
| `notes/`, `docs/`, `wiki/`, any `.md` (as today; wiki/read is rebuilt on every final commit) and `changelog/` | no |
| world data's own tables: `run_commit.OUTPUTS` without `countryIncome.json` (it is compiled into the simulation, T-7301) | no |
| any folder outside trainworld/ (`.claude/`, `.agents/`, other maps) | no |
| `tools/`, `board/`, `mcp/`, `research/`, and pipeline/ `.py` and `.ps1` files except `readsave.py` | only when the landing itself changes pipeline/, tools/ or board/ |
| everything else: sim/, app/, checks/, other pipeline/ files, files at the top of trainworld/ or the repo (`cores.py`), anything new | yes |

- **Why the tables don't count though tests read them:** a table that breaks its own test breaks it on master, with or without this landing, and holding the landing back repairs nothing. The next full run names it. That is already what happens today through the stamp; now the rule says so.
- **Why nothing simpler works:** adding `borders.json` and `.claude/` to the notes list fixes today's two and misses the game json syncs, several a day. Always rerunning leans on the stamps but still uses up attempts. Rerunning single checks adds a second kind of result to keep, to save under a minute.
- **Left alone:** when `longhaul.json` or another counted file outside sim/ moves, the checks restart but Rust still answers from its stamp. Widening the stamp would put a full suite under the lock for lone trees. `longhaul.json` changed once in ten days.

## Is a hold needed for commits that do matter? No
- App, checks and Python code reaches master mostly through landings, which already queue on `landing.lock`; `run_commit.py` syncs wait for it too. A stray one costs about a minute, and the four attempts now go only to such cases.
- The one expensive case is two simulation landings testing at once. A hold can't help: the later one must be tested on top of the earlier one anyway. Sending them together is T-7324's trial. If its verdict still shows full suites repeated, the fix belongs there.
- `agent-tree.mjs hold` (merge window) stays: it ends with its tree's landing or at its time.
- So Anita, the settings changer, world data and both orchestrators commit whenever they like. Nothing blocks or warns them.

## Landing A: changes
- `checks/landing-checks.mjs`: new `restarts(paths, own, tables)`, giving the first path that counts, or nothing. Its comment holds the second table's reasons.
- `checks/lib/landing.mjs` `recordStands`: asks it instead of `notesOnly` and `touchesSim`. It still reads every commit in between (`git log -m`), so reverts and moves show. The log keeps `checks stand:` and `checks do not stand:`, and the second now names the file.
- `tools/rebuildq.py` `main`: `tables` prints `run_commit.OUTPUTS` without `countryIncome.json`, one per line, beside `busy`, which makes the same exception. `agent-tree.mjs` asks for it only when master moved; if that fails, no table is excused. Not a command on `run_commit.py`: it takes an unknown word as a label and commits.
- `checks/agent-tree.mjs`: `notesOnly` goes, `treeLanding` passes the tables, one header line changes. The file is at 1,998 lines of 2,000, so the new function can't live there.

## Readers (grep, 12-21)
| Thing | Read at | Owner after |
|---|---|---|
| `notesOnly` | agent-tree.mjs:1008, :1095; lib/landing.mjs:10, :16, :23, :108; chain.test.mjs:8, :221; landing-commit.test.mjs:7, :76; landings.test.mjs:9, :41, :44 | deleted; `restarts` in landing-checks.mjs |
| `run_commit.OUTPUTS` | run_commit.py:42; rebuildq.py:376; simbin.py:491; run_redirect.py:12, :50 | run_commit.py, unchanged |
| the log's words | scratch/t7324/count.py:48 (`quick check rust tests (N s`), landing-commit.test.mjs:93 | unchanged |

## Deletes (landing A)
`notesOnly` and its two reasons in `recordStands`. The builder's note carries the block, `symbols: notesOnly`.

Lines that go with landing A: `docs/orchestrator/landing.md` "checks stand if ... unrelated notes or docs" (rewritten to the rule in one sentence, naming `restarts`), and `notes/handoff-world.md` lines 8-9 "Before any commit in pipeline/, look for a landing under way". World data can stop holding now, before anything lands.

## Tests (landing A)
1. `landings.test.mjs`: replaces the `notesOnly` test. One case per line of the second table, for a sim, an app and a Python landing; an unknown folder and a new top-level file count; `countryIncome.json` counts.
2. The same file: every path a non-ignored test or library file in sim/src, or an import in app/src, opens outside its own folder either counts or is one of the tables. This keeps the list true when somebody adds a reader.
3. `landing-commit.test.mjs`, beside "master advances before lock in": `borders.json` and `.claude/x` moving give one check run, a sim/ move gives two, and a file both sides changed gives two.
4. A failed `tables` call restarts the checks.
Done: these pass with `chain.test.mjs` and `t5149-locks-settle.mjs`, and `gates.mjs --change tooling`. Look at the next real landing that says `checks stand` over a moved table.

## Landing B (new task, after T-7324's verdict on 12-24): a paused world run resumes by itself
Only landings that change pipeline code, `checks/*.py` or `countryIncome.json` need it (`rebuildq.py busy`): four finish logs in a week show that refusal.

**Invariant:** a job stopped for a landing is ready again as soon as that landing's process is no longer waiting or merging. Nobody resumes it, because "paused" is read from the live process each time, never stored as something to undo.
- **Ask:** the checks run first, with world data still working. When `publish` meets `jobRefusal`, it lets the lock go, writes `data/work/landing-pause/<pid>.json` (pid, since, tree; read with `shared_lock.lock_file_live`, touched while waiting) and asks `rebuildq.py` to stop the live job, naming the tree. It takes the lock once `busy` is clear. The file goes when the lock is let go or the process exits; a killed process counts as gone.
- **Stop:** `stop_job` as now, recording `paused_for` (pid, tree) on the job. After 10 minutes it stops at once (`--now`), except in a kit's `retire` step. After 30 minutes the landing gives up with today's refusal, and the job carries on.
- **Resume:** `job_status` calls a stopped job with `paused_for` blocked while that file lives ("paused for t7253's landing"), then ready. The live runner starts it at its next minute; `leftover` keeps the runner alive meanwhile, and `why_not` starts nothing new while a pause file lives. A job a person stopped still waits for `again`.
- **Where it resumes:** `world_run.py` jobs and checks start again as they do after `again`. A kit gets `TW_JOB_STAGE`, a file where it writes its step and from which it reads its start, replacing the hand-set `-From`. `rebuildq.py` clears it when the job ends any other way.
- **Not paused, so the landing waits up to 30 minutes, then refuses:** a hand-run `batch-*`, a kit without `TW_JOB_STAGE`, or no live runner, since nothing would restart them.
- **Files:** tools/rebuildq.py (`busy`, `why_not`, `job_status`, `recorded_status`, `leftover`, `stop_job`, `exec_job`), checks/lib/landing.mjs (`publish`), checks/agent-tree.mjs (`jobRefusal`, `runLandingRound`), tools/stalled.py and tools/run_history.py (a paused job is nobody's to fix), the kits still queued, tools/test_rebuildq.py, landing-commit.test.mjs.
- **Tests:** a landing that finishes, fails, or is killed each leaves the job ready with no command; a hand stop does not; a kit starts at its step; at 30 minutes the pause file is gone.
- **What simpler would be:** running jobs from a frozen copy of pipeline/, as sim/ is, so no landing ever waits. World runs write tables into that same folder and the kits use fixed paths, so it is several landings, for about four refusals a week.
- **Lines that go with landing B:** docs/orchestrator-world.md "Pausing for a landing" from "when the trainworld orchestrator asks" to "From trainworld" (one sentence stays: a landing pauses the queue's job itself, hand runs it waits for); docs/orchestrator.md "message world data ... then message "landed" ... (target: T-7301 ...)" (her 30 minutes stays); docs/world-run.md "If a landing is refused, run `rebuildq.py pause`"; `busy`'s "rebuildq.py pause, then finish again"; notes/handoff-world.md lines 7-8. Until B lands these stay true and "landed" is still sent for a paused run.

## What must not be disturbed (T-7324's trial, to 12-24)
- `lib/chain.mjs`, set-aside and retry, the bench, one fast-forward per group, `LAND_ATTEMPTS`, the lock order (T-5375) and the log phrases above.
- Landing A can go in before 12-24: the count takes only Rust runs over 30 s, and the avoided restarts were under 5 s of Rust. "Lane busy" drops by about a minute per avoided restart, so write A's landing time in notes/T-7324.md.
- Landing B edits `publish` where the trial's follow-up deletes `simOwed`, so it waits for the verdict.

**What the player will see:** nothing. **Not asked for:** nothing. **Edit time:** none. **Derived state:** none kept in A; in B a pause is read from the live process.

## Production files (landing A)
- trainworld/checks/landing-checks.mjs#restarts
- trainworld/checks/lib/landing.mjs#recordStands#landing
- trainworld/checks/agent-tree.mjs#notesOnly#treeLanding
- trainworld/tools/rebuildq.py#main#busy
- trainworld/tools/test_rebuildq.py
- trainworld/checks/landings.test.mjs
- trainworld/checks/landing-commit.test.mjs
- trainworld/checks/chain.test.mjs
- trainworld/docs/orchestrator/landing.md

## Estimate
A: about 30 minutes, Astra. B: about 75 minutes, Astra, one Opus review (it stops jobs that write packs). Similar runs: T-7324 30, T-6558 43, T-7272 18.

VERDICT: simplest. One rule in one function, no hold, and a pause that ends because its owner did.
