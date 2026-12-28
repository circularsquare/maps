# T-7775 plan, last part: a build folder belongs to one tree until it closes

Evidence and the design's reasons: notes/T-7775-builds-2026-12-27.md. Landing A's plan: notes/T-7775-plan-A.md.

Tonight every second and later Rust build in a tree takes 7 to 14 minutes instead of about 3: six shared build folders rotate among ten trees and wipe
each other's saved work. A cloud builder that keeps its own folder builds a one-function change in 52 s on 4 cores (87 processor seconds; here about 780).

**The rule: a build folder belongs to one tree until that tree closes.**

1. A tree that has a folder (the folder's `last` file names it) always uses that one, and waits while its own check, WASM or test build is in it.
2. A tree without one takes a folder whose tree no longer exists, the longest unused first; else makes a new one, up to 10; else the longest unused one that
   nobody is building in, as today.
3. 10 folders at about 7.5 GB each; 108 GB is free and the guard is 60. If a new folder would cross the guard, reuse instead.
4. Unchanged: the folders' fixed paths, the switch step, the safety against testing another tree's program. Two processes starting at once never take the same
   folder.
5. Trees run their own older copy of agent_cargo.py. The report says what an old copy does to a folder that is somebody's. If a small change makes the
   ownership hold against old copies, do it (cores.py solved the same tonight by handing over to the main tree's copy), but only if the main tree's
   agent_cargo.py is safe to run for another tree.

**Tests** (test_agent_cargo.py): a tree gets its own folder back after others built; a closed tree's folder is reused; an 11th living tree takes the longest
unused; two at once.

**One measurement at the end**, in the builder's own tree: build the track tests, add a line to a function in sim/src/track/net/cycle.rs, build again, take the
line out. Both times and processor seconds go in the report. Over 4 minutes for the second: say so plainly.

After landing the run records show later builds without a rebase at about 3 minutes. Next step, its own small task: no compile check just before a filtered test.

## Production files

- `trainworld/tools/agent_cargo.py#*`
- `trainworld/tools/test_agent_cargo.py`
- `trainworld/docs/code-map.md`

VERDICT: simplest
