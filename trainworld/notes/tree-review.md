# Worktree review

Before and after counts go here on each review.

1. Count every checkout under `.tw-trees`, including joint trees. Start with table entries whose task closed.
2. Keep in-use trees. Check `tools/ops/live_trees.py --processes` for workers, processes and core claims. Check for files changed within an hour without following junctions. Record each hold.
3. For every other tree, read the task and plan. Who needs the folder itself? Look for continuing edits, commits used by hash, irreplaceable builds or data, and pictures awaiting Anita’s review. A difference from master alone is covered by the patch.
4. Keep finished work awaiting landing or Anita’s look. Tell the orchestrator about finished work that never landed. For all other trees without a reason, run `node trainworld/checks/agent-tree.mjs remove <name>` from maps. Record any refusal. Between reviews only `finish` clears worker trees.
5. Check all ten shared build folders in `.tw-trees/_build`. Report each owner (`last`), last build (`lock`) and removals in `disk-prune.log`. On the first review file a task to empty each folder by its own age once its owner closes. The current three-day test waits for every copy of a name across folders.
6. Rewrite this table with one reason and an end point for each remaining tree. Report both counts, the table and the build findings to the orchestrator.

| Tree | Kept for | Until |
|---|---|---|
| t4248 | Plan 4 uses commits by hash that no origin branch holds | T-4248 |
| stack104, stack105 | Before and after builds for comparison | T-7193 |
| targets | Finished work awaiting the world data run | T-8430 |
| r0522 | Release 0.5.2.2 commits on no origin branch | T-8270 |
| t5900 | Only 0.4.7.4 build with matching data | Always |
| round-bench | `finish` tests rounds here | Always |
| t8000, t8016, t7336, t8328 | Earlier notes gave no reason. T-8000 closed with three commits off master, t8016 was absent, t7336 and t8328 held no files | First review asks the orchestrator for a reason or removes them |
