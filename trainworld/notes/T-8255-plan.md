# T-8255: the drawn gap check reads folded crossovers right

**Call made mid-build, 12-29 08:29 (orchestrator, to t8255):** Orchestrator's answer, not a question for Anita: Washington's steps are a real, small flaw in the drawing, so the check is right to name them and that banner may stay. The task's goal is reworded: the check names only places where the drawing really steps or breaks. So do Atlantic City: drawnJoins.ts takes the position the shader draws for a folded crossover (the separate zero-spread stroke you found in networkLines.ts and rendererShaders.ts), from the same source, no larger allowance. Then the unit row, typecheck, gates. For Washington: from the code and that piece's rows (12224, 12225, 12042), say in the report whether the steps come from the four tracks splitting 2+1+1 beside a platform or from the check's model, and what a mend in the drawing would be, in a few lines. Change nothing there.

**Call made mid-build, 12-29 08:34 (orchestrator, answering t8255's question 1):** Your recommendation: every row takes the side of the host's spread from its routed end point, so the check measures where the shader really puts the stroke, folded or open. One rule for all rows. Keep the exemption for folded rows only if a unit row shows it is still needed; if the new rule makes it pointless, delete it. Keep the middle fallback only if a test can't give the end point, and say in the report which one. The test must still fail on a real gap of a folded row too. Question: "Boston line 233 actually has NO separate F_PAIR_XO stroke for 13733. Of 997 segments none has that edge id, and networkLines planOf marks oneTrack since 13731 has just one host key beside 13733. The host stroke itself pairs the crossover with that track and its pitch tapers from 4 m to 0. I recommend using the routed endpoint to select the side of the host spread for all rows, keeping the existing exemption from parted rails for folded rows and retaining the test-only middle fallback. This checks the actual shader position even while closed. Alternatively use row points with zero spread as req"

**Call made mid-build, 12-29 08:35 (orchestrator, to t8255):** And yes to your last line: where a separate stroke is emitted, measure that stroke. The rule is: the check measures the stroke that is drawn, on the side its end point lies.

Orchestrator, 12-29, from a look at the Boston save on 8800 (e255df950). Pictures: `artifacts/trainworld/scratch/look8800-1229b/8255_*.png`.

**Seen.** 7 places are 2 spots.
- Atlantic City (39.364167, -74.444711), zoom 17.2: 9.96 px, lines 233, 234, 235, 237, pieces 13733 to 13728 (a 39 m crossover into an 11 m piece with four tracks, no platform). Drawn whole at 17.2 and 18. The check is wrong.
- Washington, Mass. Ave by K St NW (38.90144, -77.01968), zoom 16.3: 3.4 to 4.0 px, line 219, pieces 12225 to 12042 and inside 12224 (four tracks pushed by a platform, splitting 2+1+1). The color is whole; the band's edge steps by a few px.

**Cause of the first, read and not tested.** `app/src/map/drawnJoins.ts` (`drawnEnd`, `joinGapPx`) works out where the shader puts each stroke's end. A crossover folded into a pair has no rail side there, so the check compares the middles, one 4 m pitch apart.

**Do.** Find what the shader really does with such a row and have the check use the same rule, from the same source if there is one: no exception for crossovers by name, no larger allowance. If the shader is the one that is wrong at some zoom, say so and stop.
Washington: say in the report whether the steps come from the split or from the check's model; change nothing there.

**Done when:** the check names no place at Atlantic City on the row data of those pieces (a unit row in the check's test, built from them), and the test still fails on a real gap. Typecheck, that test, gates. No game run is needed. No changelog, no text.

## Production files
- `trainworld/app/src/map/drawnJoins.ts`
