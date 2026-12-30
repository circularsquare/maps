# T-8421 plan: a bus on a tram street shows in the schematic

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
