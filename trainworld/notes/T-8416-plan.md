# T-8416 plan: builders can run the edit work count

**Call made mid-build, 12-30 06:32 (orchestrator, to t8416):** You are right on both points, my plan was wrong there. Master's check stays as it is (git and its stamp); only the tree's hash lookup changes: run the tree's own agent_cargo.py sim-tree in the tree's folder, without --tree. Proof: build the tree's WASM only if it is missing, then run edit-work.mjs t8416 --saves typical once; ending in 'same build: nothing to compare' is a pass, since it is past the hash check. That one run is approved on top of the budget. If a later step refuses, report which. Then gates and report, Fate: done if nothing is left.

**Now.** `checks/edit-work.mjs <tree>` asks `agent_cargo.py --tree <tree> sim-tree` for the hash of the tree's sim/, and agents may not use `--tree` (it builds other trees). So the count stops before it starts, also on a builder's own tree.

**Change.** `currentSimTree` runs the tree's OWN copy of the tool, in the tree's folder, without `--tree`: `<treeDir>/trainworld/tools/agent_cargo.py sim-tree`. For master the main folder's copy, as now. The hash is the same; nothing is built. The command filter (`worker_allowlist.py`) and what `agent_cargo.py` refuses stay exactly as they are.

**If another step of the count is refused too** (reading master's WASM or saves from a tree, writing its result): stop and report which, with the message. Don't change the filter.

**Proof.** From your own tree, after its WASM is built: `node trainworld/checks/edit-work.mjs t8416 --saves typical` runs to its verdict, all steps equal to master. From the main folder the same command gives the same hash check. CLAUDE.md's line on the count needs no change.

No strings, no changelog.

## Production files

- `trainworld/checks/edit-work.mjs`
