# T-6211 diagnosis: lines 98 and 124 drawn 2.77 m apart at Asahikawa node 2183

**Premise.** I5 (drawn equals routed, `app/src/workers/railPolylines.ts:185` `i5Breaks`, sim copy
`sim/src/track/wasm/polylines_tests.rs:142`) says consecutive routed rows of a line end and start within 0.5 m.
A line that changes track at a node where the two track ends are drawn apart is joined only by a **lead**
(`ends.rs:369` `Network::leads_at`), which `polylines.rs:202` `lead_ends` uses to move the row's end onto the
track it leaves from. R9/I5: every stored move is drawn. So the question is which move has no lead.

**What is at node 2183** (her day-324 save on 8800, read-only probe in `artifacts/trainworld/scratch/diag-t6211/`,
out.json, out2.json). North side: quad 2364 (bundle 24 slot 0; middle tracks at -2/+2, outer passing tracks eased
to 0 at the node) and double 2406 (bundle 24 slot 1), nearly parallel. South side: double 2339, and two one-way
singles 2366 (into the node) and 2367 (out of it), both drawn at 0 at the node. Lines 124 (run 0, entries 7 -> 8)
and 98 (run 1, 351 -> 352) run quad 2364's +2 middle track into single 2367. Line 98's other way, single 2366 into
the -2 middle track, is drawn joined.

**Cause.** `ends.rs:381-384`: for a single's end, `leads_at` first picks one wider piece across,
`straightest(n, j, doubles)`, among **all** 2+ track pieces on the other side, then keeps only the moves onto that
piece. At 2183 the straightest is the bundled double 2406, not quad 2364 where 2367's move actually goes, so that
move gets no lead. The quad's own end cannot supply it: its branch (`ends.rs:386-388`) only leads onto 2+ track
pieces. 2366's slightly different end heading picks 2364, which is why only the 2367 side breaks.
The gap is the middle track's 2.0 m half-pitch; I5 measures in map units, and 2.0 x sec(43.76 deg) = 2.77.
`end_target` (`ends.rs:168`) already picks the straightest among the pieces the end's moves reach; `leads_at` is
a second copy of "which wider piece a single's end meets" that does not.

**Track rule.** R9 (`docs/track-rules.md`): trains take only stored moves, and `leads_at` draws them (I5).
No open task fixes this: T-6233 (singles ease to the middle), T-6166/T-6176 (bundle width), T-6195 (passing
crossovers) do not touch `leads_at`; nothing in flight edits `ends.rs`.

**Can players on live hit it?** No. Live v0.4.7.2 (12-05) predates this lead model (533aa6533, 12-06) and does
not show invariant banners (`runtimeInvariants.ts:10`: dev, 8800, `?invariants=1` only). The beta will carry it:
any single whose end faces two or more wider pieces (a quad and a double in one bundle, which old-save passing
tracks now make common) and whose move reaches one that is not the straightest is drawn with a 2 m jog there.

**Simplest fix.** In `leads_at`'s single branch, lead onto every wider piece the single's moves reach instead of
the straightest one: `reached.into_iter().filter(|v| count(v.0) >= 2).collect()`, and update the doc comment
(ends.rs:363-368). Invariant: every move between track ends drawn apart has exactly one lead, along the wider
piece it reaches. Check: her day-324 load (`t6179_day324_loads_in_time` prints the I5 breaks) shows none at 2183,
plus `t5531_real_saves_hold_invariants`. About 30-45 min with the suite.
