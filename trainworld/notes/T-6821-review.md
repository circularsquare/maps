Review of `trainworld/notes/T-6821-plan.md` (T-6820, T-6821). Read-only, nothing run.

**Model: PASS.** The Y piece is the simplest model. It adds no new network shape: double, 80 m of double, single is what you get today by laying the single first and drawing a double off it. `end_eases` already does the work: at the far node the single stays put (ends.rs:316, because the Y's end is laid too) and each Y track eases onto it (ends.rs:305-312). No new field, no derived state. n one-track pieces would mean parallel pieces between the same two nodes plus a second fan rule; easing the placed end breaks Track 1; a drawn lead is not real track.

**Rules and goals: PASS.** Track 1, 2, 4 and 9 hold. Track 8: R105 is +1 row, which she chose herself, so plan line 10 should say that and not "no conflict". Both directions are now one node shape, so T-6483 L2's fold could later take R105 into R66 (on the edge: the 30-word limit).

**Open cases: FAIL until the plan states them.** Each is one line, no model change. The plan promises "never refuses" and "no join is only drawn", but leaves these undefined:
1. **Wider tracks already together (shift 0).** Delete the single, redraw from the Y's point: `carry_on` answers again and `ramp_lens(0)` is 0 (lateral.rs:91-92), so a split at 0 or a Y lying on itself. Needed: shift under MEET_M links every track at the node, no piece. Add a test.
2. **First segment under 20 m.** The cap "length less BRANCH_CLEAR" (draw.rs:676) is 0 or negative; `part_route` refuses here today (route.rs:2383-2390, 2401). Say what `lay_y` does.
3. **Stroke starts on a slope longer than the cap** (single into a tunnel at the double's end). "Nearest point off it" may not exist; today that is `SplitRamp` (route.rs:2404).
4. **Old dead-end node stations.** `carry_on` and `lay_y` must read the unshifted end and lay off the stub (`shifted_orig`, route.rs:1985-1987). The plan is silent.
5. **Other-family single dead straight off a double** (tram off rail). `carry_on` excludes it, and deleting route.rs:1611-1619 changes it from unjoined to one track. Keep or accept, in words.
6. **T-3956 tests.** Plan lines 138-141 already decide the new behaviour, so name the tests and new expectations now, or the builder stops on a settled question (line 128).
7. **L2 step 4.** "Delete if no test reaches it" is the wrong test: `carry_on`'s own exclusions (old two-pair quads, other family) still reach `bundle_pick`'s one-port part (conns.rs:1106-1147). Decide by reading; I expect both stay.
8. **Builder to confirm:** the single's end at the far node is not a side join, or ends.rs:285 moves it and the Y loses its mirror.

**Player surprises** (add to "What the player will see"):
- Zoomed out, no click names a track, so the Y is the common case and too small to see there. The player notices only the price: 80 m times the extra tracks, three extra off a quad, more in a tunnel.
- Construct on the selected single leaves its Y planned (R78), so the line stays planned (R56).
- Deleting the single leaves 80 m of double whose tracks come to a point, as fewer to more does today.
- At an end station with spread tracks, each Y track owes an ease at both ends, so by my read `ramp_lens` halves them (lateral.rs:98-99): 40 m in to pitch, then 40 m together. Add it to the L1 game run.
- A station whose platform reaches the Y's far node is refused as a junction; that point used to be the double's end.

**Edit time: on the edge.** `part_route` sketches the whole batch twice per call (route.rs:2379, 2410) and the ghost runs it on every pointer move. Parting is rare; carrying on with a single is not. Take one hover timing on a big save in the L1 game run.

**Player text:** the wiki drafts say "wider run"; the project word is "segment", never "run".

Ask Anita: nothing new. Her two "Not asked for" questions stand; my read on the first is no, since Track 2 says deleting the single should leave the Y.

VERDICT: simplest
