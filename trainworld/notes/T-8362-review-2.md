Second look at T-8362, by reading only: I ran nothing, so test results are the builder's claims. No fault found that needs a fix. Paths are under `trainworld/sim/src/track/`.

**1. The three faults and the uncounted leak: gone**
- I followed the sketch callers through success, refusal and early return. Each takes its sketches back in reverse order or keeps them on purpose. A few in `wasm/route.rs` I saw only as adjacent take/return pairs.
- `wasm/move_draw.rs:387-468` now takes the first sketch back when the second fails. That was the uncounted leak.
- The errors at `wasm/move_plan.rs:153` and `:164` leave handles in the caller's list, and the caller takes them back (`:117`, `:496`).
- `wasm/mend.rs:267-337` and `wasm/saves.rs:359-364` keep theirs through `keep`. A raw inverse can't be passed to `unsketch`, because it won't compile.
- A sketch can't be kept twice: the handle isn't `Clone` and is used up.
- Not enforced: `unsketch` (`world/history.rs:717`) removes by index and never checks that the sketch is the last one. A wrong order would undo track wrongly without saying so. No caller does this today; a `debug_assert_eq!(sketch.0 + 1, self.sketches.len())` would catch it.
- `#[must_use]` misses a handle lost inside a dropped `Vec`. The track would then stay changed, and test builds only notice at the next `commit_edit` or `trial_cost` (`world/history.rs:166`, `:398`).
- After a Rust panic nothing is taken back. This change doesn't affect that.

**2. Stale kept prices: none found**
- Every station change touches all stop nodes of the stations it leaves and joins (`net/stations.rs:905-994`). `derive_with` carries those nodes into the result the reader is told about (`net/derive.rs:164`, `:418`).
- Changed spreads aren't in that list, but `refresh` finds them by comparing old and new spreads (`net/spread/readers.rs:29-39`). This covers other stations' platforms at a joined station.
- Unbuilt stations with held sides now enter the held set (`wasm/kept.rs:250`), and every held station is priced again at each refresh (`net/spread/readers.rs:93`).
- Upgrades and junctions are stored per node. Passing loops are reached through `beside_nodes` (`wasm/kept.rs:685`, `:726`).
- Crossings, passages, buildings and buses are summed fresh each time (`net/costs.rs:411-428`).
- I found no price term that grows with the number built. Sandbox changes only what may be spent (`wasm/money.rs:22`), not the price.

**3. Quote against charge: the same to the cent, not to the bit**
- Quote and Construct build the same edit through `construct_with` (`wasm/links.rs:183`), so single, batch and move share one path.
- The quote subtracts two rounded network totals (`world/history.rs:386`). The charge subtracts exact sums (`wasm/kept.rs:585`). They can differ by float rounding, as they could before this change.
- The test allows under 1e-8 US$M, which is one cent, on a small network (`wasm/kept_tests.rs:495`). It covers a move, a held side and a crossover together. Undo has no quote comparison; by reading, it charges nothing for track.

**4. The random run: compares from nothing, but reaches few cases**
- After each of the 200 steps it compares the kept money with a full rebuild and the ordered sum with a fresh pass, bit for bit (`wasm/kept_tests.rs:537-539`).
- It uses one straight built line plus separate cross tracks (`:512-541`). It has no upgrades, junctions, joined stations, held sides, moves, or Construct after setup.
- It ignores the result of nearly every edit, so many could be refused unnoticed. Counting the successes and asserting a minimum would settle that.
- I don't count this as a fix. The fixed cases above it cover a crossover, held sides, a move and a passing loop. `trial_tally` also makes the same bit-for-bit check whenever a test prices through the reader (`net/costs.rs:365-376`). The upgrade test at `wasm/kept_tests.rs:556` checks its kept money against a full rebuild.
- The held-island case (`:502-508`) shows no price difference without its fix, as the note admits. It doesn't guard that line.

**5. Size: nothing to take out**
- Most of the 35 files change one line, because a dropped sketch now counts as standing. One stack owned by the world is simpler than a counter kept in step by hand.
- On the edge: `plans_on` (`world/history.rs:671`, `:706`) is still a hand-kept count beside that stack. The plan chose this because `roll_back`'s test reads it. It is balanced everywhere I looked, so it can stay.

VERDICT: PASS
