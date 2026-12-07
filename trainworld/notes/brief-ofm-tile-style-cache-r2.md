# Brief: ofm-tile-style-cache-r2 (T-5402)

You are `ofm-tile-style-cache`, an Opus worker on T-5402, in tree `.tw-trees/ofm-tile-style-cache`. Read trainworld/CLAUDE.md.

The tree is 273 commits behind master with earlier work in it: first `node trainworld/checks/agent-tree.mjs rebase
ofm-tile-style-cache` (resolve conflicts, then `agent-tree.mjs continue`). Then follow the original brief,
`trainworld/notes/brief-ofm-tile-style-cache.md`, checking each step against today's code (things may have moved).
Grep TASKS.md for T-5402 for the current goal. Budget row: App logic (typecheck + 1 game run showing the fix); a load
change adds 1 perf_bench NYC run only if the rebuild queue has finished (`venv\Scripts\python.exe
trainworld/tools/handoff.py status`, core claims); otherwise say it's owed. Report 10-30 lines.
