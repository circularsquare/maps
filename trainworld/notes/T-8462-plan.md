# T-8462 plan: clash warnings ignore what two trees inherited together

**Call made mid-build, 12-30 13:18 (orchestrator, to t8462):** The comparison itself is in trainworld/checks/overlap.mjs: that file is yours too, tools/tasks.py isn't needed. The launch check that refuses files another tree holds uses the same comparison, so it gets the same rule.

**Now.** The watch's clash check compares each open tree with master. Trees that start from another tree's tip (t8305 and t8458 from t8454's,
12-30) share that tree's changes, so each shared file is reported as a clash: about 55 messages, none true.

**Rule.** Two trees clash when each changed the same thing itself, counted from the newest commit the two have in common.

1. Where the changes of two trees are compared, take `git merge-base <tip a> <tip b>` as the base for that pair (the main tree's uncommitted work: as today).
   A hunk both have from the shared part is no clash.
2. A pair gives one message: how many files, the first three by name, who the two are. It comes again only when the pair's set grows.

Tests, in the files that test this today: two trees from a third's tip, with no change of their own in common, give no message; a real clash
still gives one; a pair with five files gives one message. Cost: one `merge-base` per pair and round, no new full diff per file.

## Production files
- `trainworld/board/watch.py`
- `trainworld/board/test_watch.py`
- `trainworld/checks/overlap.mjs`
- `trainworld/tools/test_overlap.py`
