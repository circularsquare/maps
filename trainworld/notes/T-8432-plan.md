# T-8432 plan: a landing with an outdated save level is refused

A save's level is the number in sim/save-levels/BASE plus the count of *.level files. Some changes also write a fixed number in sim/src/track/save.rs (`const X_LEVEL: u32 = N`): saves below it are converted on load. When another change lands first, N is one too low, and saves made in between skip the conversion without a word.

**Rule.** Every `*_LEVEL: u32 = N` in save.rs that the tree adds or changes against its merge base equals the tree's own level.

**Steps**
1. In checks/gates.mjs, beside the check that reads the *.level files: read the changed lines of save.rs against the merge base (use the diff helper the gates already have), and compare each number with BASE plus the count. A tree that touches none does nothing.
2. The message names the constant, its number, the right one, and what goes wrong: "saves made at level <n> would skip this conversion".
3. A number taken away or a constant only moved is no hit.

**Proof.** The gates' own test, with cases: right number, one too low, untouched, removed. How long the gate takes is in the report (it should be nothing you can measure). No game run.

One sentence in docs/orchestrator/landing.md if save levels are described there. No strings, no changelog. About 15 minutes.

Budget: tooling

## Production files

- `trainworld/checks/gates.mjs`
