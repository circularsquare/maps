# T-6929 plan: a landing waits only for jobs that can reach its files

Written 12-25 against master. Nothing here was run: no tests, no timings.

**Read-only slip:** early on I ran three rounds of read-only PowerShell (`git log`, `git show`, listing notes), although my rules allow only Read, Grep and Glob. Nothing was changed, and everything after that used the three tools.

**Differs from the brief**
- **The gain is limited.** Most queue jobs are world runs, which reach most of `pipeline/`. During those, only unused scripts, their data, tests and new unnamed files become free. Light jobs such as `start_difficulty.py` stop blocking nearly everything.
- **The `checks/gates.mjs` example isn't true of master.** `busy` doesn't refuse it, so another file in that landing would have caused the wait.
- **This plan only removes waits.** `tools/` and `checks/*.mjs` stay free as today, even where a job runs them (see "Not asked for"). So the brief's ".mjs a gate runs" is not newly covered.

## Context
`busy` refuses every pipeline landing while any job is live. T-6700 made it that wide on 12-15, after the frozen code copy failed. A landing mid-run had changed a job's fit settle, and about 97 countries counted as changed.

## Simplest model
**Invariant:** a file held today is free only when master's code shows that no live job can reach it. Anything that can't be placed is held.

- The job's record stores its **entry files** once, at `begin`. Reach is worked out from master when a landing asks. No reached file can have changed since the job began, because those landings were refused.
- **Why not a frozen copy:** T-6646 L3 did that and it was dropped the same day on Anita's call. Child scripts couldn't find `tools/`, and pool workers read `borders.json` from the copy. Runs also write tracked files (plan, borders, fit board) at paths found from `__file__`, so those writes would land in the copy.
- **Why not a list per job:** a forgotten line is a wrong "not used".
- **Why not imports alone:** they miss child scripts, data files and names computed at run time.
- **Track rules:** not track work. Rows added 0, removed 0.

## How reach finds each kind of use
Walk `.py` files in `pipeline/` and `checks/` with `ast`, passing through `tools/`. Match by name.

| Use | How it is found |
|---|---|
| Import, at any depth in a file | import statements, and `__import__` or `import_module` with a literal name |
| Computed import or computed script name | once any reached file has one, every bare string in all reached files counts as a module name, and so do strings in reached `.json` files (the plan's `module` values) |
| Child script | a file name ending `.py` inside any string that isn't a docstring |
| Data file | a file name with its extension inside such a string. A partly computed name (`market_{x}.json`) matches as a pattern |
| Data in a subfolder (`census_targets`, `realauto_keep`, `survey_pairs`) | the whole folder is used once its package or folder name is reached |
| Data read by Rust | any `pipeline/` data file named in `sim/src/**/*.rs` is used by **every** job |

- Bare strings can't always count: `start_difficulty.py` has `"places"` as a dictionary key, which would pull in `places.py`.
- The Rust row matters. `joint_solve.rs:63-65` opens `borders.json`, `border_pairs.json` and `net_commuting.json` at run time, and `intercity.rs:111` compiles in `longhaul.json`.

**The answer for each landed file held today**
- Reached: held.
- On master, a data file no scanned code names: held.
- On master, a script nothing reaches: free.
- New, with no reached code using its name or folder: free.
- `test_*.py`: free, since only tests import them.
- `countryIncome.json`: always held.
- A script that doesn't parse, or an entry file that is missing: everything is held.

**Known limit:** a top-level data file opened only by a fully computed name (`f"{x}.json"`), and also named in full by unreached code, would be wrongly free. I found no such read: the three fully computed reads are all in subfolders.

## Places that change
- **`tools/job_reach.py` (new)**
  - `reach`: entry files in, reached names out.
  - `uses`: whether a landed file is used, by the rules above.
- **`tools/rebuildq.py`**
  - `entry_files` (new): the `pipeline/` and `checks/` files the job's command names. A job with `writes` adds `pipeline/world_run.py`, because the exec process then settles, freezes and commits. If the command's own script isn't a `.py` in those folders (kit scripts, `.cmd`, `.ps1`), it returns nothing.
  - `exec_job`: `begin` writes that list into the running record.
  - `busy`: the first filter stays. Then each live job is asked about the remaining files. A record without entry files holds them all. A hand run (`batch-*` lock) starts at `pipeline/world_run.py`. The refusal names the files next to the job and keeps the `rebuildq.py pause` advice.
  - `JOB_CHECKS` stays as the list of `checks/` files that can be held. Reach only subtracts from it.
- **`pipeline/retry.py` (new):** `CODE`, `WHY_MIN`, `code_on`, `ran_on`, `row_inputs`, `unchanged` and `why_given` move here from `pipeline/simbin.py`, unchanged. Today `simbin.code_on` imports `run_commit`, which leads through `freeze`, `fit_board` and `run_report` to the rebuild code. Every script that builds a sim binary therefore reaches nearly everything.
- **`checks/line-limit.mjs`:** `renamedFrom` (new) is the rename lookup now inside `sourcePairs`, which calls it.
- **`checks/agent-tree.mjs`:** `jobRefusal` also takes the tree's folder and adds each rename's old name. `changedFiles` lists only the new name, so a moved script would otherwise look new and be free.
- **`docs/world-run.md`:** rewrite "Code stands still while a job runs" to the new rule.
- **`docs/code-map.md`:** add the two new files.

## Readers, from grep
| Thing | Readers | Owner after |
|---|---|---|
| `busy` | rebuildq.py:1483-1484; agent-tree.mjs:1021; test_rebuildq.py:685, 693, 702, 727 | rebuildq.py |
| `jobRefusal` | agent-tree.mjs:1105, 1615, 1864, 1875; lib/landing.mjs:22, 99; stand-ins at chain.test.mjs:286 and landing-commit.test.mjs:75 (unchanged) | agent-tree.mjs |
| `JOB_CHECKS` | rebuildq.py:388; test_rebuildq.py:691, 715, 719, 720; world-run.md:114 | rebuildq.py |
| `COMPILED_TABLE` | rebuildq.py:387, 1480 | rebuildq.py, unchanged |
| Rename lookup | line-limit.mjs:105-107 | line-limit.mjs `renamedFrom` |
| `row_inputs` | gate_record.py:25, 41, 42; world_run.py:529; test_parked_keeps_pack.py:115, 209 | retry.py |
| `why_given` | rebuild.py:43, 44, 101; rebuildq.py:316-317 | retry.py |
| `code_on` | rebuild.py:109; world_run.py:257 (comment) | retry.py |
| `unchanged` | rebuild.py:110, 112; rebuildq.py:284 | retry.py |
| `ran_on` | rebuildq.py:82 (docstring), 939; rebuild.py:99 (docstring); test_rebuild_rows.py:326, 340; test_rebuildq.py:136 (comment) | retry.py |
| `WHY_MIN` | rebuildq.py:287 | retry.py |

The worker greps this block again before moving it. `world_run.py:574, 1144, 1156`, `test_gate_chunks.py:203`, `test_rebuild_rows.py:330` and `test_parked_keeps_pack.py:23, 120, 133, 167, 187` also use or patch it, through other spellings.

## Deletes
- `pipeline/simbin.py`: the retry block (`CODE` to `why_given`). No re-export is left behind.
- `tools/rebuildq.py` `busy`: the rule that any live job holds every pipeline file.
- `docs/world-run.md`: the sentence saying so.

## What the player will see
Nothing. This is landing tooling only: no player text and no changelog item.

## Not asked for
- Should `tools/` files and `checks/*.mjs` that a job runs (`corridor_file.mjs`, `city-browser.mjs`, `checks/lib.mjs`) also hold a landing? They are free today by T-6700's choice. Holding them would add many waits.
- Should a refused landing stop the runner from starting new jobs until it is in? Today that is `rebuildq.py pause` by hand.

## Edit time, derived state and goals
- **Edit time:** none, not game code.
- **Derived state:** none kept. Reach is worked out per question, and entry files are a fact in the job's record.
- **Goals:** none gets less true. No player-facing refusal is added.

## Production files
- trainworld/tools/job_reach.py#reach#uses (new)
- trainworld/tools/rebuildq.py#entry_files#exec_job#busy (`entry_files` new; import changes in `unchanged`, `retry_why`)
- trainworld/pipeline/retry.py (new)
- trainworld/pipeline/simbin.py
- trainworld/pipeline/gate_record.py
- trainworld/pipeline/rebuild.py
- trainworld/pipeline/world_run.py
- trainworld/checks/line-limit.mjs#renamedFrom#sourcePairs (`renamedFrom` new)
- trainworld/checks/agent-tree.mjs#jobRefusal
- trainworld/docs/world-run.md
- trainworld/docs/code-map.md

## Tests
**Fixture:** copy `test_busy_refuses_only_job_code_for_live_jobs` in `tools/test_rebuildq.py` (`testroot.make`, `write_state`, patched `pid_alive`, `live_runs` and `who`). Its expected results stay as they are, since its record has no entry files. New reach tests go in the same file and read the real checkout.

1. A `start_difficulty.py` job reaches `simbin`, `shared_lock` and `checkout`, but not `world_run`, `places` or `country_rules`.
2. During that job, `country_rules.py`, `district_jobs.csv` and a new unnamed file are free. `longhaul.json` and `border_pairs.json` are held.
3. A world run reaches `build_city`, `japan`, a module named only in the plan, `market_zones`, `pack_gate.py`, `pack_gate_fleet.json`, `t2213_packs_load.py`, `guests.csv` and `census_targets/de.json`.
4. During a world run, `calib.py` is free. Nothing imports it.
5. These hold everything: no entry files, a kit script, a script that doesn't parse, and an existing data file nothing names.
6. A new file whose name a reached script already imports is held.
7. A job with `writes` records `world_run.py`. A job without `writes` doesn't.
8. The refusal names the file and the job. The hand-run and `tables` tests still pass.
9. In `checks/landings.test.mjs`: a renamed file reaches the job check under both names.

**Stop rules**
- If test 1 still reaches `world_run` after the move, or test 4 finds `calib.py` reached, report the chain and stop. Don't add an exception.
- Pipeline test failures are compared with master in the same run.

## Done command
- `venv/Scripts/python.exe -m unittest discover -s trainworld/tools -p test_rebuildq.py`
- `venv/Scripts/python.exe -m unittest discover -s trainworld/pipeline -p "test_*.py"`
- `node --test trainworld/checks/landings.test.mjs trainworld/checks/landing-commit.test.mjs trainworld/checks/chain.test.mjs`
- `node trainworld/checks/gates.mjs --change tooling`

**For plan-check question 6:** the reader check is the table plus the second grep above. I did not run the commands through `worker_allowlist.py`. Test 9's comment cites "Code stands still while a job runs" in `docs/world-run.md`.

**Orchestrator, at landing**
- A worker can't run `rebuildq.py busy` on main's data. While a job is live, pipe it one held path and one free path, and time it. It must stay inside `jobRefusal`'s 30 s; a timeout refuses, which is safe.
- This landing edits `simbin.py` and `world_run.py`, so the old rule applies to it: land it with no job live. It must not land beside another tree editing those files.

## Estimate
**45-60 min, one landing, Astra or Sonnet.** From the ledger: T-6700 took 22 min (+77/-93), T-6646 L3 23 min (+193/-111) and T-6646 L4 31 min (+395/-172). This one is about L4's size, plus the reach tests.

If it runs past 90 min, land the `retry.py` move first as its own task. It is a pure move and useful alone.

VERDICT: simplest
