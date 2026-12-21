# T-7364 plan: one command starts a task

No track rules, no player-visible change, no goal touched.

## The command
`venv\Scripts\python.exe trainworld/tools/brief.py T-7345`

`brief.py` writes the brief, runs `tasks.py launch`, and starts the worker if the launch was accepted. It is an existing tool that already works out every piece; today it prints them for someone to retype.

**Invariant:** the launch and the start are run from the same values the brief was written from, and every path in the plan's "Production files" block is either held by the launch or named in a refusal.

Why nothing simpler works: fixing only the file list leaves the retyping (14 `launch-*.ps1` files in the scratch folder now), and a new script would be a second owner of the same values.

## What it decides, and what overrides it
| Value | Decided from | Override |
|---|---|---|
| tree and agent name | the id: `t7345` | `--tree t7345b` |
| model | the block's paths: only `sim/` (tests, checks and docs beside it don't count) is Neon, anything else Astra | `--model helium`, `opus`, ... |
| budget row | `sim/` is sim, else `app/` is logic, else tooling | `--kind edit` |
| files | the plan's block | `--files a,b#f` or `--files none`, only when no block exists |
| brief file | `artifacts/trainworld/scratch/orchestrator/brief-<tree>.md` | none |
| Vite port (Claude builders only) | 6100 plus the id's last two digits | none |

The model rule sits in one function in `worker_models.py`, beside `checker`; docs/orchestrator.md keeps her words and names the function.
`--trivial`, `--diagnosis`, `--anita-ok` and `--her-ok` are handed to `tasks.py launch` as typed, which alone judges them. `--decisions`, `--her-words`, `--todo`, `--invariant`, `--closing` stay.
`--no-start` writes the brief and stops: for a Gemini orchestrator in Antigravity, which must use `gemini_agent.py run`, and for the release translation brief.

## The file list
Plans added since 12-17, run through today's code: 332 plans, 85 with no block, 74 with a path it can't place, 50 where a whole file fell out with only a warning. (Some of the 50 are names a later landing removed.) The rules, all in `overlap.mjs declarable`:
- **Short path** (`wasm/kept_tests.rs`, `net/edit.rs`): the one tracked file under `trainworld/` ending in it. None or several: refused, naming it.
- **A file at the top of trainworld/** (`DECISIONS.md`, `CLAUDE.md`): accepted. Today it is reported as "not a path".
- **A file whose only named functions don't exist yet:** held whole (`#*`). Today the file is dropped.
- **A new function beside existing ones:** left out as today, since nobody else can hold it, and named in the success lines, where a typing slip would show.
- **No block and no `--files`, or two blocks** (1 plan of 332): refused.

## What it prints
Success, at most three lines, plus any launch line that isn't bookkeeping (its `warning:` and `RECONSIDER` lines must still be seen):
```
started t7345: Neon on T-7345, sim budget, 4 files held
new names in the plan, not held: money.rs#station_bill
brief: C:\...\brief-t7345.md
```
A Claude builder prints the Agent call to make instead, from `builder.py new`.

Refusal: `Not started: ` and the one thing to fix, exit 2, no worker. File-list and plan refusals come before anything is written. A launch refusal is `tasks.py launch`'s own first line, unchanged. It never adds an override, drops a file or tries a second form. If the launch passed and the start command failed, it runs `tasks.py release <tree>` so the board is as before, and prints the start's last lines.

## Stays with the orchestrator
Which task, any model or budget override, the reason in `--trivial`, `--diagnosis` and her words, and committing the plan. Bench, review and design launches stay on `tasks.py launch`.

## Changes, by function
- `brief.py`: `launch_lines` becomes a function that runs the two commands as argument lists, so no quoting; `main` loses the options below; `production_files` stops filtering paths itself and turns what `declare` can't place into the refusal; `build` states that new tasks go in the report.
- `overlap.mjs`: `declarable` as above, returning the paths it could not place.
- `board/watch.py next_launch`: its idle line says `brief.py T-7345` instead of a `tasks.py launch` line with no `--files`, and skips a task whose file list is refused.
- Docs: agents.md "The brief" and "The launch" become one bullet; code-map.md if its line changes.
- After landing, by the orchestrator (outside trainworld/): `.agents/skills/orchestrate-trainworld/SKILL.md` lines 26-28, to `brief.py <id> --no-start`.

## Readers
| Thing | Read at | Owner after |
|---|---|---|
| `production_files` | brief.py:495, board/watch.py:124, board/test_watch.py:156, tools/test_upnext_short.py:59 | brief.py |
| `launch_lines` | brief.py:535, test_brief.py:105, 123, 142, 402 | brief.py (renamed) |
| `declarable` / `declare` | overlap.mjs:424, brief.py:476 | overlap.mjs |
| the idle line's text | test_watch.py:185, 198, 229, test_upnext_short.py:63 | watch.py |
| `--port`, `--ids`, `--out` | SKILL.md:26, brief.py's header, test_brief.py | removed |

`worker_allowlist.py` REFUSED_SCRIPTS already refuses `brief.py` to workers, so a worker can't start workers. Test: that line still holds.

## Deletes
- the printed "yours, in PowerShell" line and the `launch-*.ps1` step
- `--port`; `--ids` (763 briefs in the scratch folder said "none", a handful named an id); `--out`
- the "fill in --files yourself" placeholders and the path filter in `production_files`

## Tests (test_brief.py on its temp root, test_overlap.py, test_watch.py)
Each must show: a planned task is launched and started with the same tree, model and files, by stubbed commands that record their arguments; a refused launch starts nothing and prints that refusal; a failed start releases the board row; each file-list rule above; a `--diagnosis` with quotes in it arrives whole; `--no-start` runs neither command; the model and budget for sim-only, app-only, mixed and tooling plans.
Done: those three files, `test_worker_allowlist.py`, ruff and gates pass, and `--no-start` on two real planned tasks gives the file list their blocks name. The worker can't run `brief.py`; the orchestrator does that last check at landing.

## Production files
- trainworld/tools/brief.py#production_files#launch_lines#build#main
- trainworld/tools/worker_models.py#checker
- trainworld/checks/overlap.mjs#declarable
- trainworld/board/watch.py#next_launch
- trainworld/docs/orchestrator/agents.md, trainworld/docs/orchestrator.md, trainworld/docs/code-map.md

Edit time: none. Derived state: none.

## Estimate
About 35 minutes, Astra. Similar tooling runs: T-7324 30, T-6558 43, T-7272 18, T-7085 20.

VERDICT: simplest
