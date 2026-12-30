# T-8432 plan: a landing with an outdated save level is refused

**Call made mid-build, 12-30 07:59 (orchestrator, answering t8432's question 1):** Go on with your proposal: the shared helper taken out of loadApp, called by sourceGates beside trackWriteGate with sourcePairs. My step 1 named the wrong place; lib.mjs and the new or changed helper file are yours to change. Question: "T-8432 draft step 1 disagrees with the code. gates.mjs has no check reading *.level files. checks/lib.mjs computes the number inside loadApp. The brief says stop and report on disagreement. Should I leave this for a revised plan or proceed with a shared checks helper extracted from loadApp and called by sourceGates beside trackWriteGate using sourcePairs? I recommend the shared helper to avoid another copy."

**Call made mid-build, 12-30 08:03 (orchestrator, answering t8432's question 2):** Yes, leave BODY_LEVEL and *_BODY_LEVEL out: they count something else. One test case for it, one short comment on why, and the sentence in landing.md. Question: "T-8432 Neon found the draft rule every numeric *_LEVEL: u32 includes TWT7 body levels. save.rs lines 206-207 and 272-315 confirm BODY_LEVEL and *_BODY_LEVEL are independently numbered. Should I exclude those names from conversionLevels and cover them in gates.test.mjs and landing.md, or keep the literal draft rule? I recommend excluding both to avoid false refusals."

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
