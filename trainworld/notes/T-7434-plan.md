# T-7434: track drawn exactly over a track with the same two ends is refused

Written 2026-12-25 by the track lead; her last word is the top one below. One landing, Claude Sonnet, budget row "Trip figures, sim". P3, nothing waits for it.

## Anita's words

- 12-25, shown the second single lying on the first: "ok i think this should reject. i dont think we should have a track with the exact same endpoints as another track."
- Goal Track 4, her list of what is refused: "it runs directly over an identical track". So this is a miss in the check, and no new refusal.
- 12-25, on + beside a single that splits into a double: joining is "kinda on the plyaer". + stays as it is, with loose ends. The design for joining (version A, 12-19) is in this file's first version, 3ca702d1a.

## What happens

Where a single splits into both tracks of a double at each end, a second single drawn from double to double is laid on the first. Replayed on master (`artifacts/trainworld/scratch/ontop/on.mjs`): accepted for every pair of picked tracks and with none picked, with nothing said. A lone single or double drawn over end to end is refused already, for another reason (`Geom:Reversal`).

## Cause, read in code

For two lines that run together, `cross.rs` reports the two ends of the shared stretch and nothing between. `find_crossings` (`net/derive.rs`) skips a hit near a node both pieces share, so a branch may leave along its main line. Two tracks with the same two ends have both hits at shared nodes, so both are skipped.

## The change

In `find_crossings`, a shared stretch that is skipped at both of its ends, at two different shared nodes, is an overlap: the pieces lie on each other all the way. It gets one `CrossKind::Overlap` at its middle. `parts_across` must not excuse it (the two are never apart, so it would). The refusal and its text exist: "The new track would run on top of existing track."

Still allowed, unchanged:
- two tracks with the same two ends that take different ways, such as a passing loop drawn by hand: they don't run together, so there is no shared stretch from end to end;
- the same line on levels a whole level apart (goal Track 4 names 0 to 1);
- a second single whose ends lie beside the first one's: R70 makes it one more track beside it, as now. `drawn_added_track` runs before this and isn't touched.

**Curves:** the two arcs or the pieces of a longer line give several stretches. Join stretches that follow on from each other before judging, or judge "all of the shorter piece is covered"; the builder picks the one that needs less code and tests a curved single.

**Old saves:** a save may hold such a pair. Loading must not drop, refuse or stop anything because of it, and an edit elsewhere must still go through. First step: count the pairs on the held saves. If a line runs on one, say so in the report; nothing is converted.

## Tests

Where the overlap refusals are tested now, one more case: a single split into a double at both ends, a second single over it, straight and curved, tracks picked and not: refused as `CrossingOverlap`, nothing laid. Beside it, a passing loop drawn by hand between the same two ends is laid.

One game run: draw it with the pointer; the ghost is red with that text. Checks: `agent_cargo.py test --full`. Changelog: one item. No new strings, no rule row changed.
