# T-7309 plan

**Call made mid-build, 12-21 00:04 (orchestrator, to t7309):** Good first pass; it lands by itself. Your game run failed for a reason that isn't yours: T-7300 dropped the readdir import that trainworld/checks/lib.mjs still uses (line 42, await readdir(npx)). Rebase onto master (agent-tree.mjs rebase t7309), fix that one line in checks/lib.mjs with the readdirSync it already imports, and search checks/ for any other name T-7300 left without its import. Then do your one game run. t7060 lands within minutes, but leave its files and t7305's for the second pass. For the refused search, use plain git grep -n with one word per -e and no embedded quotes. Report again with Fate: left: the second pass, naming the switches.

