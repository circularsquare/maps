# Worktree review

Last review: 2026-12-30 12:10. 31 checkouts before, 28 after: six removed, three new ones made meanwhile. Two empty leftover folders before, one after.

1. Count every checkout under `.tw-trees`, including joint trees. Start with table entries whose task closed.
2. Keep in-use trees. Check `tools/ops/live_trees.py --processes` for workers, processes and core claims. Check for files changed within an hour without following junctions. Record each hold.
3. For every other tree, read the task and plan. Who needs the folder itself? Look for continuing edits, commits used by hash, irreplaceable builds or data, and pictures awaiting Anita’s review. A difference from master alone is covered by the patch.
4. Keep finished work awaiting landing or Anita’s look. Tell the orchestrator about finished work that never landed. For all other trees without a reason, run `node trainworld/checks/agent-tree.mjs remove <name>` from maps. Record any refusal. Between reviews only `finish` clears worker trees.
5. Check all ten shared build folders in `.tw-trees/_build`. Report each owner (`last`), last build (`lock`) and removals in `disk-prune.log`. They hold about 86 GB while ten trees build, and a new tree takes the oldest free one, so emptying them by hand saves little (12-30).
6. Rewrite this table with one reason and an end point for each remaining tree. Report both counts, the table and the build findings to the orchestrator.

| Tree | Kept for | Until |
|---|---|---|
| t4248 | Plan 4 uses commits by hash that no origin branch holds | T-4248 |
| t4248b | The next build of T-4248 | T-4248 |
| stack104, stack105 | Before and after builds for comparison | T-7193 |
| t7193m | An agent works in it; it holds all that t7193 had | T-7193 |
| targets | Finished work awaiting the world data run | T-8430 |
| r0522 | Release 0.5.2.2 commits on no origin branch | T-8270 |
| t5900 | Only 0.4.7.4 build with matching data | Always |
| round-bench | `finish` tests rounds here | Always |
| stack144, t8314, t8418, t8401m | Round 5 | T-8314, T-8418, T-8401 |
| stack145, t8449, t8450, t8457, t8405m | App round 2. t8405m stopped on a conflict in `stopMarkers.ts`; nearly all its lines are in stack145 | T-8449, T-8450, T-8457, T-8405's buses |
| stack146 | The joint tree that lands next | Its landing |
| stack143 | Its WASM is the "before" of a running comparison | That comparison ends |
| t8443 | Landed; its full Rust run still goes, then `finish` removes it | That run ends |
| t8441 | In review | T-8441 |
| t8417, t8427, t8452, t8453, t8454 | Builders at work | Their own tasks |
| stack138 | Nobody needs it: all its lines are in t7193m or on origin. `remove` refused it, an unfinished merge | The landing agent ends the merge |
| t7336 | Nobody needs it: three empty folders inside each other, no files. `remove` refused it | The orchestrator decides how it goes |
