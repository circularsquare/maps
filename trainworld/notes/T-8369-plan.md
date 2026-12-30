# T-8369 plan: the hourly cleanup also removes finished joint trees

Read on master on 12-29, and tried read-only on the real trees with a scratch script. **Worth doing:** about 20 joint trees stand now (0.25 GB each).
**Joint tree:** one the landing agent makes from several builders' trees, `stackN` or `looksN` (docs/orchestrator/landing.md). It has no row in `launches.jsonl`, so `closedTrees` never calls it closed.

**The rule afterwards:** a joint tree goes once each file it changes is in master's history or in another tree. One file that can't be shown so keeps the tree, and is named.

## How the tool knows, file by file
The question is always: does merging the joint tree's change into X leave X exactly as it is (`git merge-file`, base = where the tree left master)? Then X has the whole change. A conflict or any difference is a no.
1. X = master's version of the file, today's or any since that base. The older ones matter: later work changes the same lines. A landing that was reverted counts too, as it is in the history.
2. X = master's version with the builders' trees folded in that also change the file (their files as they stand, uncommitted too). One that doesn't merge cleanly is left out. Joint trees never count as X, so two can't vouch for each other.
3. Else not shown: a mend made only in the joint tree, an older draft, a binary file that differs, a file that can't be read.
**The trial:** stack71, 78 and 86 pass on master's history (without older versions 71 and 78 had 5 and 4 files open). 64, 68, 80, 82 and 87 stay over 1 to 5 files. looks1 and stack91, in use today, pass only through the builders' trees. So passing isn't enough by itself:

## When it looks at all (cheap questions first)
- The guards of today: no worker, claim or process in it, `landing.lock` free, no landing still owing tests (`parkVerdict`, `landingHold`).
- Nothing written in it for an hour (`PARK_HOURS`): its changed files, `logs/HEAD`, `sim/target`. Read before any git command, as git itself touches the index. An empty new tree is kept by this too.
- **Where some change is only in a builder's tree, a day instead of an hour** (`STALE_HOURS` in worktrees.py): that is a round waiting to land, and removing it costs the merging and WASM. This is later than the goal's "within the hour", on purpose.

## Steps
1. `checks/lib/joint-tree.mjs`, new: `isJoint(name)` (the one place with the name pattern) and `jointLeft(dir, root)`, which gives the files not shown and whether builders' trees were needed. Reads texts with `blobs`, one git call per version, line ends aside. Any error is thrown.
2. `agent-tree.mjs` `removeRefusal`: for a joint tree, ask `jointLeft` instead of "changed files not on master", unedited game json copies left out as now. So `remove stack71` by hand follows the same rule without `--force`.
3. `park.mjs` `parkTrees`: a joint tree goes the way of a closed one, with the extra quiet time. An error keeps the tree ("could not check"), and the pass goes on.
4. Lines printed: `removed stack71 (was 1fdefca34): every change is on master`; `keep stack64: 1 file is nowhere else: notes/T-8252.md`. With the hash the committed part can be brought back until git clears it.
Nothing is deleted from the code; the landing agent's removing by hand goes. About +90 lines, tooling only.

## Tests, no real tree touched
`checks/park.test.mjs`, in a temporary repository of its own, as `remove.test.mjs` `fake()` makes one, with two builders' trees and a joint one:
- goes: landed as it was; landed, then the same lines changed on master; two trees' changes in one file, one landed, one still in its tree (after a day, not after an hour).
- stays, with the file named: a line only in the joint tree; an older draft of a builder's; an uncommitted or untracked file; held only by another joint tree; a conflict; git failing; a worker in it; written a minute ago.
- `--dry-run` removes nothing. All of today's tests keep their results.
Then the real check: `node trainworld/checks/agent-tree.mjs park --dry-run`; the orchestrator reads the list before the first real hourly run. The trial took 5 to 45 s a tree with one git call per file: say the new time in the report, a minute for all at most.
Docs: landing.md, ops-checks.md "worktrees", the header of agent-tree.mjs. No player notices, no changelog, no strings. About 75 min, Astra, then one review by another model, as a mistake loses work. Waits for nothing.

## Production files
- `trainworld/checks/lib/joint-tree.mjs#jointLeft`
- `trainworld/checks/agent-tree.mjs#removeRefusal`
- `trainworld/checks/park.mjs#parkTrees`
