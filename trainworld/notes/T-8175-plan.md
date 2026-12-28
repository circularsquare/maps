# T-8175, step 1: one test run, nothing lands

The track lead needs an answer before anyone plans the task (notes/T-6334-candidates.md, section G). This run is a
throwaway: the tree is not landed, whatever it shows.

**Question.** `drawn_added_track` turns a single drawn alongside other track into an extra track of the old piece
(from T-6186). Since T-7617 that may not be needed. What happens in T-6186's two shapes without it?

**Steps**
1. Read section G, `drawn_added_track` in `sim/src/track/wasm/crossings.rs`, its callers, and the T-6186 tests.
2. Make `drawn_added_track` do nothing (return what it returns when it finds no such track). Change nothing else.
3. Run the T-6186 tests, then the rest of the track tests (`agent_cargo.py test`, with a filter that covers `track::`).
   Leave every expected result as it is; a failing test is the answer, not a fault to fix.
4. For each of T-6186's two shapes, read or print (a temporary test or `eprintln!` is fine): is the second single laid or
   refused; if refused, with which reason; if laid, does it overlap the first, and how far apart are the two.
5. Run the same failing tests with the function back in place, to be sure they pass on the unchanged code.

**Report** (short): the two shapes, laid or refused, reason, overlap and distance; every test whose result changes, with
expected and got; whether R70 could go on this evidence, marked as your reading. Write the same into notes/T-8175.md.
`Fate: left: the track lead's plan`. No changelog item, no docs, no gates, no game check, no WASM build.

**Stop rule.** One run of the track tests with the function off and one with it on. If a test hangs or the crate doesn't
compile after the one change, stop and report that.

## Production files

- `trainworld/sim/src/track/wasm/crossings.rs#drawn_added_track`

VERDICT: simplest
edit time ok
derived state: none
visible: nothing
goals: none further away
gaps: none
