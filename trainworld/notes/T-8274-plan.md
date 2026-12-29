# T-8274: filing a task on a line without open tasks works

`tasks.py add` puts a task beside its line's other open tasks (1294-1306). A line with none needs --section, whose value must match one `##` heading; some headings repeat ("Track and trains"), so no value fits, and P4 only goes under Someday.

1. Without a neighbour the task goes, by itself, to the section that holds the most tasks of the same area in LINES.md; with none of those, to the last section before Someday. P4: at the end of Someday. No refusal is left for a line that exists in LINES.md.
2. `--section` with a heading that appears twice takes the first and says which line it used.
3. A refusal of `add` prints its reason last and exits with an error code, so a command chained after it stops.
4. Unit tests in the tool's test file: P3 and P4 on an empty line, a repeated heading, the exit code. No game run, no changelog.

## Production files

- `trainworld/tools/tasks.py`
