# T-6889 diagnosis 2 (d6889b, 12-17): Berlin Friesenstrasse LinePath

Premise of the failed run: with `split_pair` fixed and both singles measured at their tracks, her Berlin save gets its
automatic crossover. Guesses on why it did not: `lay_plan`'s `sketch_partial` rejects the S on curved pieces, or
`apply_offer_inner` aborts (`find_singles_for_spec` signs, `build_pending_line`).

## What actually runs

With `auto_crossovers` on, `toggle_stop` -> `add_stop` -> `commit_runs` -> `commit_order`: `route_on_track` fails,
turnbacks are enabled, so the edit goes to `run_line_turnbacks_core` -> `lay_line` -> ... `lay_turn` ->
`lay_past_split`. No offer is made, so `plan_crossovers_for_edit_inner`, `apply_offer_inner` and
`find_singles_for_spec` never run in this test. `sketch_partial` is an unchecked apply: it cannot reject geometry.

Run 1 and 2 prints (`track::wasm::mend::mend_tests::t6889_her_friesenstrasse_gets_an_auto_crossover`):

    commit_order routed_existing=true
    lay_past_split spot=SplitSpot { a: (289, 63.98, true), b: (295, 105.65, false) } keys=[0, 0] plan=Ok(nodes [340, 341], single 305)
    lay_plan=true
    core enabled=true refuse_room=false no_room=None sent_unrouted=true still_empty=false ops=11 singles=[305]
         check_line=Ok([330, 332, 329, 335, 340, 341, 321, 336, 337, 333])
    core batch commit=Ok(6) issues=[NodeHeading { node: 340, edge: 289 }, NodeHeading { node: 340, edge: 293 },
         NodeHeading { node: 340, edge: 305 }, NodeHeading { node: 341, edge: 295 }, NodeHeading { node: 341, edge: 304 },
         NodeHeading { node: 341, edge: 305 }]
    commit_order turnbacks r=1 issues=[LinePath { line: 13 }]

So the crossover is found, laid and routed (the sketched line closes through 340 -> 341). The commit's node check
refuses it with NodeHeading at both new nodes. `run_line_turnbacks_core` then commits the bare unrouted line, which is
broken, and reports `LinePath`: the real issue is hidden.

The spot is at the east split (node 321, where 289 and 295 both end), 64 m out on 289 and 5 m out on 295, not the
295/294 spot the test's own diagnostic call printed (that call starts from Friesenstrasse's platform).

Run 2, inside `plan_crossover_across` and at the two nodes on the sketch:

    across a_fwd=true b_fwd=false s0=63.98 s1_c=5.08 center_gap=0.012 o_a=6.000 o_b=5.982 o1_t=-5.971
           th_a=-3.01537 lead_a=None th_b=0.47456 lead_b=None a_curved_dth=0.34383
    node 340 h=0.18321: edge 289 off 0.05700, edge 293 off 0.05697, single 305 off 0.11473 pis=[]
    node 341 h=0.41602: edge 295 off 0.05855, edge 304 off 0.05871, single 305 off 0.11808 pis=[]

## Cause

`center_gap` (B's node measured off A's centreline) is 0.012 m, under the 0.05 m cut-off, so `plan_crossover_across`
gives the single no pis: a straight chord from 340 to 341 (heading 0.298). A's axis at 340 is 0.126 and B's at 341 is
0.475, so the chord is about 0.17 rad off at each end; the node axis averages it and all three pieces at each node
fail `HEADING_TOL` (0.003 rad).

Why the gap is 0: both legs leave node 321 on one shared centreline, each track about 6 m to its side
(`o_a` 6.0, `o_b` 5.98). Near the split the legs' centrelines coincide, and the 12 m between the tracks is all track
offset. The straight chord fallback assumes coincident centrelines mean one straight line; here A also curves 0.34 rad
between the two nodes.

The same function has a second fault that this run did not reach: in the pis branch, `crossover_s_offs` puts the first
pi on A's curve at `s0 + t`, not on A's tangent line at the node, so on a curved A the single leaves n_a off-heading too
(A turns about 0.0058 rad per m here, so a 15 m lead would be about 0.04 rad off).

Not reached by this test: `find_singles_for_spec` and the offer path. Not shown: whether a heading-correct single then
passes the commit's other checks (Geom radius, Crossing with her pieces).

## Next

Invariant: every piece at a node leaves along the node's heading (`HEADING_TOL` 0.003 rad). The single must leave n_a
along A's tangent and reach n_b along B's tangent, whatever the gap.

Fix in `plan_crossover_across`: drop the `center_gap > 0.05` / empty-pis fallback, and build the single's centreline
from the two oriented ends (n_a, A's tangent) and (n_b, B's tangent): its first pi on A's tangent line, its last on
B's. Here the two tangent lines cross ahead of both nodes (headings 0.126 and 0.475, chord 0.298, nearly symmetric), so
one pi at their crossing is a plain curve. Straight parallel legs (the two synthetic tests) need the two-pi S. The track
S itself stays in the end offsets, as now.

Also worth a line in the next brief: when the batch commit in `run_line_turnbacks_core` is refused, the issue the
player sees is `LinePath` from the fallback commit, not the refusal's own issue. That cost this diagnosis one run.
