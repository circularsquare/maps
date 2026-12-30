# T-8428 plan: test copies of the game always use matching city data

**Call made mid-build, 12-30 07:42 (orchestrator, to t8428):** The one game run in the plan's proof is allowed: this task's budget is 'app logic' (one game run), not tooling. Build the plan now, all steps, with the node test and that one run.

**Call made mid-build, 12-30 08:06 (orchestrator, to t8428):** Good work, one gap to close. The selection runs when app/vite.config.ts is loaded, and vite-node (checks/ts-test.mjs, all app tests) and t3903-view-fields.mjs load that config too, though neither serves a page. In a tree with no matching freeze, 14 of them today and any new one while a world run writes, they would now stop with 'Cannot match registry.json'. Check that first. If so: choose the packs only where they are used, on the first request for a pack and when a build copies them (one lazy function, one choice per server), or another way you find simpler, so that app tests, typecheck and module loads never ask. A page still has to refuse at the start, with the message, not with a failed request later. Prove it with one app test run in a tree state that matches nothing (a changed copy of market-rows.json in your own tree, put back afterwards), and the existing selector tests. Also say in the report whether checks/lib/packs-for-tree.mjs and what it imports are in the open-source copy (tools/opensource/export.py INCLUDE), since vite.config.ts now imports it there. No further game run needed.

Cause and proof: notes/T-8428-diagnosis.md (read it first). A tree's page takes its places from its own registry.json and its zone counts from its own market-rows.json, but the city packs from the main folder's data/packs, which a world run rewrites. Packs that don't fit are refused, and with them every pack sent along, so game checks in trees can run without long trips and nobody notices.

**Rule.** A tree's page serves the packs its own registry.json and market-rows.json were made with, or it doesn't start and says why.

**Steps**
1. In `checks/dev-nowatch.mjs`, when neither TW_PACKS nor TW_APP_DIR is set, choose in this order:
   - the freeze on disk whose game/registry.json and market-rows.json both equal the tree's (compare by content);
   - data/packs, if both files equal the main working copy's and no world run is writing them;
   - otherwise stop with an error naming the two files, the newest freeze and the way out (rebase the tree, or set TW_PACKS to a freeze on purpose).
2. Print one line at the start: which packs are served and why.
3. Look for every other way a tree's page is started (`git grep` for vite, TW_PACKS, the perf bench, smoke.mjs, play.mjs): each either goes through the same choice or is named in the report with why it is right as it is. One function for the choice, no second copy. 8800 and its builds from a freeze don't change.
4. TW_PACKS set by hand keeps winning, as now.
5. A tree whose files match nothing: 14 trees today. That is expected; the message has to be enough for an agent to go on by itself.

**Proof.** A node test of the three cases with small made-up folders (checks have their own tests: follow the pattern there). Then asianita-day568.save opened once in your tree: no pack refused in the console. No world run's files are touched, nothing is written into data/.

**Docs.** The line on trees and packs in docs/world-run.md or docs/code-map.md, wherever it stands now; the head of dev-nowatch.mjs.

No strings, no changelog. About 40 minutes.

## Production files

- `trainworld/checks/dev-nowatch.mjs`
- `trainworld/checks/lib/packs-for-tree.mjs`
- `trainworld/docs/world-run.md`
