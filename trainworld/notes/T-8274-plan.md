# T-8274: filing a task on a line without open tasks works

**Call made mid-build, 12-29 14:12 (orchestrator, to t8274):** Your point was right: the plan in the main checkout is corrected (trainworld/notes/T-8274-plan.md, C:/Users/anita/projects/maps). Explicit --section keeps placing a P4 as today; Someday is only the automatic fallback; add's exit code stays and gets a test. Build it now.

`tasks.py add` puts a task beside its line's other open tasks (1294-1306). A line with none needs --section, whose value must match one `##` heading; some headings repeat ("Track and trains"), so no value fits.

1. Without a neighbour the task goes, by itself, to the section that holds the most tasks of the same area in LINES.md; with none of those, to the last section before Someday. P4 without --section: at the end of Someday (the automatic choice only; an explicit --section keeps placing a P4 anywhere TASKS.md allows, as today). No refusal is left for a line that exists in LINES.md.
2. `--section` with a heading that appears twice takes the first and says which line it used.
3. A refusal of `add` already returns 1: keep that, with a test, and print the reason as the last line.
4. Unit tests in the tool's test file: P3 and P4 on an empty line, a repeated heading, the exit code. No game run, no changelog.

## Production files

- `trainworld/tools/tasks.py`
