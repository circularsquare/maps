# Worktree review

Last review: 2026-12-30 14:10. 18 checkouts before, 17 after. One leftover folder (t7336) before and after.

1. Count every checkout under `.tw-trees`, including joint trees. Start with table entries whose task closed.
2. Keep in-use trees. Check `tools/ops/live_trees.py --processes` for workers, processes and core claims. Check for files changed within an hour without following junctions. Record each hold.
3. For every other tree, read the task and plan. Who needs the folder itself? Look for continuing edits, commits used by hash, irreplaceable builds or data, and pictures awaiting Anita’s review. A difference from master alone is covered by the patch.
4. Keep finished work awaiting landing or Anita’s look. Tell the orchestrator about finished work that never landed. For all other trees without a reason, run `node trainworld/checks/agent-tree.mjs remove <name>` from maps. Record any refusal. Between reviews only `finish` clears worker trees.
5. Check all ten shared build folders in `.tw-trees/_build`. Report each owner (`last`), last build (`lock`) and removals in `disk-prune.log`. They hold about 86 GB while ten trees build, and a new tree takes the oldest free one, so emptying them by hand saves little (12-30).
6. Rewrite this table with one reason and an end point for each remaining tree. Report both counts, the table and the build findings to the orchestrator.

| Tree | Kept for | Until |
|---|---|---|
| t4248 | Plan 4 uses commits by hash that no origin branch holds | T-4248 |
| t4248b | A builder works in it: the next build of T-4248 | T-4248 |
| stack104, stack105 | Before and after builds for comparison | T-7193 |
| t7193m | An agent works in it | T-7193 |
| targets | Finished work awaiting the world data run | T-8430 |
| r0522 | Release 0.5.2.2 commits on no origin branch | T-8270 |
| t5900 | Only 0.4.7.4 build with matching data | Always |
| round-bench | `finish` tests rounds here | Always |
| t8458, t8454, t8305 | Landing now; t8458's full Rust run is going | Their own tasks |
| t8417, t8418, t8452, t8461 | Work not landed yet | Their own tasks |
| t6660 | No changes yet, reserved for T-6660, which waits for T-8454 and T-8305 | T-6660 |
| t7336 | Nobody needs it: three empty folders inside each other, no files. `remove` refuses a folder that isn't empty | The orchestrator decides how it goes |
