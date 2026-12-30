# T-8421 plan: a bus on a tram street shows in the schematic

**Call made mid-build, 12-30 06:22 (orchestrator, to t8421):** Right to stop, and a good find: the two trams on Viale Trastevere are painted but railLegs has no leg for them, so nothing blocks the bus there. Plan step 2 is off; the task is now: find where their legs get lost, then fix it there. Trace with a temporary probe, in this order, for lines 3 and 8 between Trastevere/Bernard. da Feltre and Roma Trastevere: (1) are they in the Drawing that railMap/thinLines get (s.sheet.lines) and is it the same one that is painted, with the same layout and bundle offsets; (2) what straightPieces returns for their cmds and ribbon there (does it end a piece at each station, bend or offset join, or need ribbon indexes that trams don't have); (3) whether project refuses them (direction tolerance after the bundle's offset) or the merge of equal c drops one. The successful New York fixture had such legs: say what differs. Write the cause in notes/T-8421.md first. Then the smallest fix at that place, so every line painted as rail gives legs; the gates in blocked and besideRail stay. Proof as in the plan: the Rome bus as a fixture failing before, T-5987's fixtures unchanged, typecheck, one game run with a before and after picture of Rome in artifacts/trainworld/scratch/t8421 and New York's scene once more; also look whether terminalBullets, which reads straightPieces too, draws the same. If the fix would have to change how rail lines themselves are drawn: stop and report.

**Call made mid-build, 12-30 06:31 (orchestrator, answering t8421's question 1):** Yes, do both: use the rail spacing's nearest-axis midpoint projection as it is (one shared function, no second tolerance), and merge collinear runs across a jog that collapses to zero before the fold test. That is what the rule asks: a stretch that is straight after the move is one run. The gate for real folds stays, and T-5987's fixtures must come out the same; if one changes, stop and report it. Add the leaning tram and the collapsed jog as two fixtures. A third problem of its own kind: stop and report rather than adding another case. Question: "T-8421: All three tram paths match paint and straightPieces. project rejected the 0.0245 degree lean. Reusing the existing rail spacing nearest-axis midpoint projection fixes that, but the real Rome fixture now hits a SECOND problem. Run 8 is a diagonal jog collapsing exactly to zero between two vertical runs moved to the same x. Its artificial join splits a forward vertical into lengths 7.177 and -0.314 pitches. The fold gate cancels the stretch. May I merge collinear runs across collapsed jogs before testing for folds, keeping the existing gate for actual folds and all T-5987 fixtures unchan"

**What a player sees.** Rome's real network, a bus of 5 stops and 1.4 km along Viale Trastevere under trams 3 and 8: the schematic shows one short dash (pictures `artifacts/trainworld/scratch/looks8800-1230b/schematic.png`, `bus-map.png`; the scene's script is `c.mjs` or `d.mjs` beside them). T-5987 moves such a bus beside the rail lines, in `diagram/thin.ts`, and here it doesn't.

**From reading** (`T-5987-trams.md`): trams are in the rail map, so they aren't the cause. The bus is painted before the rail lines, so an unmoved one lies hidden. Two gates can stop the move, and which one fires here isn't known:
- `blocked`: the shared stretch must be longer than the shift, measured per straight leg. Two trams side by side need a shift of about 1.4 to 1.9 pitches, and stations and bends cut the legs short.
- `besideRail`: when a short run at either end is shorter than the shift, it would fold back, and the shift goes to zero for the whole shared stretch, not only for that end.

**Rule.** A bus that shares its street with lines drawn in the schematic is seen beside them for the whole shared stretch. Exception: a crossing, or a shared stretch too short to show a line at all (as T-5987 has it).

**Steps.**
1. On the Rome scene, with a temporary probe in the thin fit: print each run, its shift, and which gate dropped it. Write the answer in notes/T-8421.md before changing anything.
2. Fix the gate that fires, by the rule: measure what is shared over the whole contiguous stretch rather than per leg, and let a short end run be shortened or merged into its neighbor rather than give up the stretch. Only what step 1 shows; the other gate stays if it isn't at fault.
3. If the cause is another one than these two: stop and report it.

**Stays the same.** The layout, stations and names; buses beside train lines as T-5987 draws them (its fixtures and New York scene); a bus that only crosses. Buses among themselves are not in this task.

**Proof.** The Rome bus as a fixture in `thin.test.ts` (its legs and the trams'), failing before; T-5987's fixtures unchanged; typecheck; one game run: the Rome scene before and after in one picture, and T-5987's New York scene once more.

**Docs, strings, changelog.** The sentence of T-5987 in the docs if the rule reads differently now. No strings. Changelog, map: "fixed buses hidden under trams in the schematic".

## Production files

- `trainworld/app/src/diagram/thin.ts`
- `trainworld/app/src/diagram/thin.test.ts`
