# T-7644 plan: close

Written 12-28 by reading master b11793f8c. Nothing was run.

**Proposal: close.** Five lines why:
1. The gap is real: `derive_with` (net/derive.rs) tests a pair of pieces again only when one of the two was touched, while `crossover_pair_exempt` also reads the crossover's host pieces. So changing only a middle host leaves the crossover's other pairs untested.
2. It almost never changes an answer. The changed piece's own pairs are tested again, and the crossover shares a node with its first and last host, where crossings are passed by anyway. What is left is a third piece of **imported** track passing over that same crossover at the same height.
3. So it takes a real network, two joints inside one crossover's length, an edit to the bit between them alone, and other imported track on the spot. Nobody has met it, and the task was found by reading.
4. What they would see: one wait at a crossing missing until something near is edited or the game is opened again. No track, stop or money changes.
5. The fix isn't free: every edit would look for crossovers near the touched pieces before and after, about 10 lines in the function every edit runs, with a new test.

If `derive_with` is ever reworked, the rule to give it: a pair is tested again when anything its answer reads was touched, so a touched piece brings the crossovers lying along it.

## The Asahikawa sighting is another fault
The task's last line (junctions 2968 and 3978 keep `crosses` where a fresh read has none) isn't this one. `crosses` is the flat junction badge: `node_info_into` (wasm/snapshot.rs) sets it where two running lines' moves cross at the junction, from the pairs kept per node (`kept.rs` `busy`), and a whole read works the same out with `capacity::conflict_nodes`. It has nothing to do with the list of crossings.

By reading, both use the same test, so a kept row went stale after a line changed while the game was opening. Cause not found. What a player sees: a flat junction badge on two junctions where no trains cross, until the junction is next read. It was seen on one save, before any edit.

If it is wanted, it is its own small task: "Two junctions show a flat junction badge where no trains cross". Start: open that save with `?patch=check`, print both answers for node 2968 and the lines through it, 20 minutes to find the cause. I wouldn't file it unless a second save shows it.
