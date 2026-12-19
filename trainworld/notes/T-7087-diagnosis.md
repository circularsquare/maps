# T-7087 diagnosis (d7087, 12-19): why the Line view crossover is blank from z15.6 to z16.4 at Middleton

**Premise round 2 assumed:** the crossover is drawn wherever its pair's middle is open, so a blank band means the new
`shared_mid` shift lost the stroke (NaN, out of range, cull). It doesn't. The shift is right. The stroke is culled by its
own alpha gate, which reads a one-pitch double (`strokeEnd(ctx, lineK, 1.0, ...)`), while Middleton's host double is
five pitches wide.

**Observation** (temporary test on her Leeds day-26 save, `line_polylines`, since removed):

    D7087 line 18 xo piece 172 nodes 211-212 host piece 170 tracks 2 | xo ends shared_mid 10.00 / -10.00, xo lane 0.00 | pair lane at xo ends 5.000 / 5.000 (pair min 5.000 max 5.000) ...
    D7087 line 18 xo piece 176 nodes 212-211 host piece 170 tracks 2 | xo ends shared_mid -10.00 / 10.00, xo lane 0.00 | pair lane at xo ends 5.000 / 5.000 ...

The tracks are 20 m apart (lane 5.0). `shared_mid` is ±10 m, well inside `RAIL_OFF_RANGE_M` 16, so nothing is clamped.
STROKE_VS at Leeds (k 1.69, CSS px): G = 4 m = 5.67 px at z16.0, line W = 10.64 (LINE_PX 8.58 x LINE_K 1.24),
growth 0, cas 0 in the colour pass. innerGap = (pairW - W) / 2, pairW = max(lv*G*growth, lv*G - W, 0):

| zoom | pair, lv 5: innerGap | crossover alpha gate, lv 1: innerGap | midCut alpha |
|---|---|---|---|
| 15.6 | +0.11 (master's first hairline) | -5.3 | 0, culled |
| 16.0 | +3.5 (middle open about 7 px) | -5.3 | 0, culled |
| 16.4 | open | -3.1 (t 0.16, growth 0.47) | 0, culled |
| 16.6 | open | +0.42 (t 0.53, W 7.73, growth 1) | 0.85 (the pop) |

`if (max(xo0, xo1) <= 0.0)` sends the vertex off screen at every zoom up to z16.4. This matches the review frame for
frame: pixel-identical to master, then a jump to nearly full colour in one 0.2 step. The Traffic view's lines are much
thinner (riders' width, tk 1), so even the one-pitch gap opens there by z15.4.
The shift itself checks out. At z16.0, d = 10 m = 14.2 px, and the shift min(d(1 - growth), W/2) = 5.32 puts the ends at
8.85 px, which is exactly pairW/2 (17.7/2): on the pair's drawn tracks. The round 1 code review noted this lv 1.0 gap as
a nit ("only matters if pairs with crossovers can be pushed apart"). Middleton's are. Lines 8-12 in the same save also
have crossovers on 2.5-pitch (10 m) doubles.
Not explained by today's code: round 1's blue bulges in this band. The alpha gate was the same then. Those frames are
gone (overwritten by round 2), and the tree was rebased after round 1.

**What the builder changes next:** the crossover's alpha (STROKE_VS `F_PAIR_XO`) must read the pair's own lane at the
crossover's ends, not 1.0. Then it shows exactly where its pair's middle is open, because the stroke and its pair use
one gap. Suggested: in `rowStrokes`, give each crossover stroke the pair's lane (the pair row's `lane`, sampled at the
crossover's two ends, or one value per row) as its `lane`. In the shader, for `F_PAIR_XO`, use `lane0/lane1` only as
`lv` in the alpha's `strokeEnd` call. Use `lv` 0 (its own one-track width) for `e0/e1`, and set `lfm` 0 so it never
gets `LINE_GAP`. Don't derive the lane from `a_rail_off`: it is near 0 in the crossover's middle and would cut holes
there. Keep the sim's `shared_mid` change. Recheck with the Middleton sweep: colour from z15.6, no pop, nothing
outside the tracks.
