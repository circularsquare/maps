# T-6403 design 2: the no-swing failures on shape 19

Read-only: an instrumented scratch copy of ribbonSlots.ts run on shapes 14, 19, 20, as the tree has it and with every bend
kept (no `reduceBends`). Equator: fit pitch 16.4 m, z12 77.5, z18 2.05.
1. **Line 3 is not the reduction** (but the stale-bend cause given here is wrong: see "Build check 12-13"). With every bend kept, line 3 still leaves its ease by 3.09 m at every pitch from 21.6 m up.
   Lines 1-2 leave theirs by 1.21 m at z17-18 (47% of a line). Cause: line 3 has stretch-only steps at 148 and 222 m (same
   lines, same slot both sides, `mL` 0), whose slot windows are 296 and 444 m long. The bends are mixed by those slot weights
   from each piece's samples, which are held past the piece's end, while the metres (`m`, the intercept the bends correct)
   follow the samples with no window. So up to 200 m of stale bends sit on a current intercept. At the fit no bend is
   active, so master's drawing and the 1e-4 comparison can't see it.
   **Lines 5-8 are the reduction.** One place needs 3 bends (4 tracks: n-1, all inside z12-z18). Mixing makes up to 10.
   The knot holds 2. The like-signed rule I gave in T-6403-diag.md made it worse. It clamps a merge that crosses the fit to
   one side, which drops the other side's whole slope: 30 m at z12 (31% of a line) and 7.7 m at z18 (3 line widths).
   Withdraw that rule. Shapes 14 and 20 never need more than 1 bend per place or 2 per mix, so they lose nothing.
2. **Simplest model that removes the error.** Never mix functions on the CPU where the lines carry on.
   - Inside a walk (stretch-only steps and pack moves), a knot takes its whole function from the samples, as `m` already
     does. Only the Traffic recipe keeps its S window. This fixes lines 1-4 and changes nothing at the fit.
   - Each knot then holds its own place's exact function. The shader evaluates both segment ends at the pitch and mixes
     linearly, which is a convex mix at every pitch, so no swing is possible.
   - The bend count per knot is n-1 for n tracks: 3 here, up to about 12 on the LIRR main line. No fixed stride fits that,
     so store bends once per knot in a table. The record per end: base, slope, the weight between its two knots, a bend
     reference (start, both counts packed) and two ramp pitches: 8 numbers, 16 a segment as planned, plus 2 numbers a
     bend. (Corrected: an end between knots needs both knots' lists and the weight, so not 6.) Bends outside z12-z18
     fold exactly into the base and slope.
   - Cost: one texture unit and a bounded loop of texel reads in STROKE_VS. L4's train texture can share the table.
     Memory should land near or under the plan's +2.9 MB on NYC. Measure it in L3's perf_bench.
   PLAN CHANGE: L2 drops reduction and blending inside walks. Knots keep variable-length bends (CPU now, a table in L3), and
   L3's record keeps 16 numbers, with a bend reference in place of two fixed bends, plus a bend table.
   PLAN CHANGE (design point for the orchestrator): at real walk steps (a line joins or leaves, the order changes), the
   middle still moves on T-6147's own window, but the slope and bends move on the slot's. Off the fit that leaves a
   pitch-independent error. The design's "one S-curve weight" removes it, but that changes the zoom-15 drawing at those
   steps, so it is either an accepted exception to L2's "nothing changes" or saved for L4.
3. **The 1 m bar is the wrong unit.** At pitch 21.6 a line is 27 m wide, about 8 px. The failing 1.12 m is 0.34 px, which
   can't be seen. At z18 a line is 2.6 m wide, so 1 m is about 3.3 px, which can. Recommend allowing 0.1 of a line width at the
   pitch read (0.5-0.9 px from z12 to z18), and adding z18's pitch to the check. Under that bar, line 3's 3.09 m at 21.6 is
   11% of a line, so it still fails until fix 2 lands. That is right: the failure is real and the bar is not too strict.

## Build check 12-13 (after r-c8fe2240)
- **Rule 1 was built as designed.** Steps between pieces of one walk (stretch-only or pack move) now share one sample run
  (`runs`). The sweep adds up each run's weight and reads the whole function from that run's samples, and `m` follows the
  samples (`mL` 0 or the sample gap). Lines 5-8 pass.
- **For line 3 the premise was wrong.** The 3.09 m is not stale bends, and it is not a CPU artifact: it is in the samples.
  From f=0.259 to 0.362, line 3 sits in one pool of all four tracks with the same slot. The pool's middle drifts 3.09 m
  north of track 2, because tracks 3-4 splay at 0.6 m a metre and track 2 at 0.25. Tree values at the fit:
  -1.70 then 1.39; at 21.6: -4.30 then -1.21. The drift is the same 3.09 m at every pitch where the pool is whole,
  which is why the excursion never changed with the pitch. At f≈0.363 the pool's span passes SPAN_M (70 m), so track 1
  drops out. Line 3 then jumps south to its new pool across one 25 m sample gap: -1.21 to -6.37 at 21.6, -29 to -90 at z12.
  At the fit, the clear knot after the split (1.44) lies past the drift, so nothing reads as out-and-back there.
  Above it, the split lands lower, and the same drift reads as out and back.
- **What the test should check.** Knots that are clear at the fit mark pack events at the fit pitch only. Between them,
  the exact model may move at other pitches, because pools follow their tracks. Keep the no-swing check at the fit pitch.
  At other pitches, check the invariant instead: each knot within 0.1 of a line width of an independent pool merge of the
  shape's track places (a small reference merge in the test), plus the jump checks already there.
- **Design point (orchestrator), not a patch.** The SPAN_M cap breaks a pool at a fixed place, whatever the pitch, so the
  line jumps there at every pitch above the merge's contact. At z12 that is 61 m over 25 m: the same jog she reported,
  moved from the z15 gap to the 70 m cap. Simplest fix: make the cap part of the walk. The ribbon ends where its tracks
  would span more than SPAN_M, so the split is a real walk step, eased like a line leaving. `placeAt` then has no cap of
  its own (one owner for membership). This changes the zoom-15 drawing at such splits, so it belongs in L4, beside the
  walk-step middle.
