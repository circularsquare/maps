1. **FAULT: `remove` can no longer clear a folder without `.git`, or one already gone.** `saveTree` starts with `lstatSync(dir/.git)` (`trainworld/checks/lib/tree-save.mjs:33`), which throws ENOENT. The cleanup for that case (`agent-tree.mjs:615-621`) is then only reachable with `--temp`.
   - A half-failed `finish` can leave such a folder, and both of its messages (`agent-tree.mjs:630`, `:1747`) say to run plain `remove`. If t7336 and t8328 are empty folders, as the table's "held no files" suggests, they hit it too.
   - Fix: with no `.git`, still save `master..tw/<name>` from the main repo before `branch -D` (`:635`), then use the old cleanup, which refuses a non-empty folder.
2. **FAULT: work written after the save is deleted.** Between `saveTree` (`agent-tree.mjs:1956`) and `worktree remove --force` (`:624`), only workers are rechecked (`:611`). `stopTreeProcesses` (`:614`) then kills a node or cargo process that has just started, where it should refuse. An edit or commit from a shell or editor in those seconds is lost.
   - Nothing in the command checks for recent changes; the one-hour rule is only in the brief.
   - Fix: compare HEAD, branch tip, index and dirty/untracked contents with what was saved, after `:614` and before `unlinkJunctions` (`:623`). Refuse on any difference.
3. **FAULT: `--temp` works on any tree.** `agent-tree.mjs:1950-1959` checks no name or owner, so `remove t4248 --temp` skips the save, landing, rebase and worker checks and deletes the branch. Today's callers pass only `standing` and `bench-*`. Fix: refuse any other name.
4. Minor: a tree with only ignored files returns null (`tree-save.mjs:61`), so their names are never recorded. This matches the plan; the brief's step 3 is the only guard.
5. Lost work, no fault found: a failed bundle, patch or copy throws before deletion. Untracked files over 20 MB, rebases, merges, failed Rust tests and live landings refuse. Detached HEAD and branch-only commits are both bundled. Links are removed before deletion, so shared `node_modules`, data and packs are safe.
6. `finish`: PASS. It never calls `saveTree` or `landingHold`, and its own checks are unchanged; only its leftover advice breaks (1).
7. Twice a day: PASS. The job is due 12 hours after the last filing once that task is closed, and the hourly watchdog can add up to an hour. The `workflow` line exists.
8. Park callers: PASS. None left in checks, tools, board, docs or hooks. `.claude/skills/handoff/SKILL.md:104` still has the old sweep, which the plan leaves to the settings session.
9. Simplicity: PASS, one table and one command. I read the code only and ran nothing.

VERDICT: FIX 3
