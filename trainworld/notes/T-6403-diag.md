# T-6403 diag: shape 19, line 5 swings 6.25 m at pitch 8.8

Read-only against `.tw-trees/t6403`: one unit test run, plus a probe printing line 5's knots (scratchpad, no edits).
1. **Premise.** The run assumed that mixing two pitch functions at an ease and then cutting the mix back to two bends
   (`reduceBends`) changes nothing a reader sees, because the zoom-15 comparison with master passed.
2. **Cause: bend reduction, not easing or anchoring.** The ease is the pack-move step between the samples at 0.371 and 0.403
   along piece 3 (25 m, same walk, so slot and middle share one window: the two-window split plays no part). Between those
   samples line 5's merge with the tracks 1-2 pool slides its contact pitch from 15.31 m (below the 16.40 m fit, stored as
   bend `-15.306, +1`) to 17.60 m (above it, `+17.596, +1`). It is one merge, but the fit-anchored record files it on
   opposite sides of the fit. At f=0.375 the mix holds (-15.306, +0.957), (-3.430, -1), (17.596, +0.043). `reduceBends`
   merges only bends on the same side of the fit, so it joins -15.306 (+0.957) with -3.430 (-1): opposite slope changes,
   which cancel to (-9.238, -0.043). At 8.8 m the lost bend was worth (15.306 - 8.8) x 0.957 = 6.23 m: the swing. Both ends
   read -0.97 m at 8.8, so an unreduced mix would be flat. Line 6 swings the same 6.25 m (-9.77 to -16.02).
   The zoom-15 comparison passes because every bend is inactive at the fit pitch by construction (a positive one starts
   above it, a negative one ends below it). Only the stored tangent (slot, metres) is read there, and that is exact, so no
   reduction error can ever show at the fit. That comparison does not test the bends.
3. **The old expectation is right.** The plan's invariant (L2 and the design, T-6163-design.md "Simplest model") is one
   continuous function per line that every zoom evaluates. A line that sits at -0.97 m at both ends of a 25 m step must not
   reach -7.22 m between them at that pitch. One part of the test's premise has gone stale: it reads the tangent at 8.8 m
   and then multiplies the slot by both 11 and 27 m. Under the plan, the 27 m line width (pitch 21.6 m) must read
   `knotsOf(o, at, 21.6)`. The 11 m read, which is the one failing, is consistent.
4. **Fix direction (worker).** In `reduceBends`, never merge opposite slope changes. Pick the pair to merge by contact pitch
   |at| with the same sign of delta, whichever side of the fit each bend is on (a negative bend is a forward hinge at |at|
   with the same delta plus a linear term in the tangent). Here that joins 15.306 with 17.596. Same side: delta-weighted
   pitch, as now. Across the fit: keep the merged hinge on the side of the larger delta so the fit tangent stays exact
   (TOL 1e-4). No like-signed pair left: fold the bend that moves the offset least over z12-z18 pitches. Test: read 27 m
   at 21.6. Error left here: about 0.8 m at pitch 36 at most (the +0.043 part).
   PLAN CHANGE: T-6238-plan.md L2 and T-6163-design.md line 70 say "the two nearest merge into one". Make it "the two
   nearest by contact pitch with the same sign of slope change; never opposite signs (they cancel and lose a whole bend's
   offset)". Otherwise L3 and L4 inherit the same hole.
