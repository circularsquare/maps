# T-7715 A docs-only builder can start while track code is held

Tools only. Read on master, 2026-12-27.

## Present state

- `brief.py --files none` gives an empty list (`tasks.py#plan_entries`), so `brief.py#start` calls `tasks.py launch` without
  `--files`. `overlap.mjs#launchBlocks` reads an empty list as "forgot to say" and refuses while any other owner holds one of the
  nine files in `HOTSPOTS` (save.rs, net.rs, the worker allowlist).
- That rule (T-5761) is from before briefs named files. Today `plan_entries` refuses a launch through brief.py that has neither a Production
  files block nor `--files`, so nobody forgets there. A plan listing only docs already starts (a test holds it).
- What a launch by hand without files loses with the rule: only the early refusal. `treeFiles` still counts every file it changes, so the
  watch's `clash:` line names two trees in one file, and so does the next launch that declares it.
- `deletes.mjs#parseDeletes` takes `symbols: none` as a symbol called none, and `deleteFailures` refuses a block whose lists are all empty.

## Rule

A launch is refused only for files it named. A `## Deletes` block may say that nothing is deleted.

## Change

1. `overlap.mjs`: delete `HOTSPOTS` with its comment, the `hotspots` parameter of `launchBlocks`, the `hot` block at the end of its loop, and
   the argument in `startable` (twice) and `main`. `root` becomes the fourth parameter: `git grep -n "launchBlocks\|launchRefusals" -- trainworld`
   and correct every caller.
2. `tasks.py`, the `launch` text at the top: drop "or, with no --files, another owner holds a shared hotspot file" and T-6086 beside it.
3. `deletes.mjs`: `list` also drops the word `none` (any case). The refusal of an empty block moves from `deleteFailures` to `deletesIn`, and
   fires only when the block has none of the three lines (`symbols:`, `files:`, `net lines:`), so a block in free text is still
   refused instead of passing unread. Nothing else in the check changes: the rename dodge still runs with empty lists.
4. Tests, changed in place, none added:
   - `test_overlap.py#test_launch_refuses_meeting_files_and_undeclared_while_a_hotspot_is_held`: its first launch (no files, a holds save.rs)
     now starts. Move it to the end of the test, since it puts "c" on the board, and drop "undeclared_while_a_hotspot_is_held" from the name.
   - `deletes.test.mjs`, "parses the Deletes block only": `symbols: none` with `files:` left empty parses to empty lists and has no failures.

**Expected results changed (approved here):** the launch with no files goes from refused (2) to started (0).

## Deleted

`HOTSPOTS`, its parameter and its refusal text.

## Checks

`venv/Scripts/python.exe trainworld/tools/test_overlap.py`, `venv/Scripts/python.exe trainworld/tools/test_brief.py`,
`node --test trainworld/checks/deletes.test.mjs trainworld/checks/gates.test.mjs trainworld/checks/landing-checks.test.mjs`. No game run. No player text, no changelog item.

## Stop if

- Another reader of `HOTSPOTS` turns up outside `overlap.mjs`.
- Any other expected result in these tests has to change.

## Production files

- `trainworld/checks/overlap.mjs#HOTSPOTS#launchBlocks#startable#main`
- `trainworld/checks/deletes.mjs#list#deleteFailures#deletesIn`
- `trainworld/tools/tasks.py`
