# T-6820 and T-6821 plan: fewer tracks carrying on a wider segment join all of them through a real Y piece

Read-only plan, 12-17, against master 571be7839, revised after Fable's review (notes/T-6821-review.md) and her answers.
Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/` or `app/`. Nothing built or run.
Her 12-17 words: "double carrying on a quads run should merge yeah. in general we want same behavior in all cases of
more -> fewer tracks and fewer -> more tracks. not just double and single.", "i think it should be symmetricc looking
tho ideally", "the short lead to finish the Y needs to be a real track". Sources: notes/T-6483-plan.md (its L1 is
replaced by L1 here), Astra's stop (t6820 run folder, report-1.md), the double-single merge review of 12-17.

**Goals.** Track 8: R105 is +1 row, by her choice ("R105 yes", 12-17). Track 1 holds (no placed rail moves), Track 2
holds (deleting the single leaves the Y, her call), Track 9 holds. Track 4: no new refusal, with one case the builder
must confirm (case 3 below); if that check fails, the builder stops and it goes to her before landing.

**Her settled calls (12-17):** R105 yes, with "run" written "segment". Deleting a merged single leaves the Y standing.
3 -> 2 and 4 -> 3 are lopsided: the middle track joins one narrower track (R66's fan, the stroke's lean), but the
narrower segment's centre line lines up with the wider one's.

## Model and invariant
**Where a wider segment's tracks meet fewer tracks with no track clicked, they meet them on a piece of the wider count
whose own ends fan onto the fewer tracks; placed rails never move, and no join is only drawn.**

Fewer -> more already works this way: the new wider piece's ends ease onto the narrower segment (`end_eases`), so its
own tracks are the Y's arms. More -> fewer can't do that without moving placed rails, so the stroke lays the arms
itself: back from the wider segment's loose end, the stroke's first stretch is a **Y piece** of the wider count and
kind. At the wider end it carries every track on one to one; it takes the wider tracks' places there as its tracks'
base offsets (`TrackRec::off`, as R90 copies a neighbour's spacing), so that end owes no ease and is a plain joint. At
its far end, a new node, its tracks fan onto the narrower tracks (R66's fan) and `end_eases` brings them together.
Both directions are now one node shape: a wider piece fanning onto fewer tracks.

**The Y piece is ordinary stored track**: one piece, about 80 m (the `ramp_lens` length for its largest shift: EASE_M,
longer past a 6 m shift), shorter on short segments. Priced per track like any piece, previewed by the same dry run
(quote equals charge), undone with the stroke, saved as pieces, offsets, eases and joins (no new field), selectable,
deletable whole or track by track (R88), constructed like any piece (R78).

**Symmetric look**, in these landings: `end_target_offs` aims the stroke at the midpoint of the wider tracks (centre
lines aligned, every count), and the fan is mirrored when the counts differ by an even number or the narrower segment
is a single (2->1, 4->1, 3->1, 4->2). 3->2 and 4->3 stay lopsided by her call.

**Nothing simpler works.** A drawn-only lead is not real track (her 12-17). Easing the placed wider end breaks Track 1.
One single piece per lead means parallel pieces between the same two nodes and a second fan rule. A "merge" flag is
not needed: "no track clicked" already says the segment carried on.

## L1 = T-6820: a single carrying on any wider segment (about 75 min, Astra)
1. **wasm/draw.rs, new `carry_on`** beside `end_pick`, the one owner of the decision: no pick, and the end (read
   through `shifted_orig`, as `bundle_ends` does) is a one-port loose end whose piece has more tracks than the stroke,
   any family, not an old two-pair quad (`bundle_end_beside`). Answers the wider piece's ends and places
   (`bundle_pick` with `include_whole`). L1 limits it to k == 1.
2. **wasm/route.rs `end_target_offs`**: first, `carry_on` answers the aim: the midpoint of the wider tracks' places.
3. **wasm/route.rs `part_route`**: split into its length choice (stays: `s_len`, 40 km/h floor, `StrokeTooShort`)
   and a shared laying core taking the cut length, the Y's kind and base offsets, and a fan (drawn track per target
   track, one id per drawn track). Parting passes the identity fan; its signature and `flyover.rs` stay.
4. **wasm/route.rs, new `lay_y`**, called from `bundle_ends` before `single_track_pick` when `carry_on` answers: one run
   over all n target tracks, fan for k == 1 every target onto the single. It sets the single's end at the far node to
   `Join::Link`, so `end_target`'s side-join branch (ends.rs:285) never moves it and the Y stays mirrored.
5. **The cases** (Fable's list):
   1. *Wider tracks already together* (largest shift under MEET_M, e.g. redrawing from a Y whose single was deleted):
      no piece; `lay_y` stores the fan pairs at the node, every track linked to the new single there.
   2. *Short segment:* cut length = the ramp length, capped at the segment less `BRANCH_CLEAR`, and never under half
      the segment (under 20 m: half). Both ends carrying on: each Y at most half. Never `StrokeTooShort`.
   3. *Slope at the wider end:* the cut moves to the nearest point off the slope, before or after it (the Y shorter or
      longer; its ease stays at its far end). If the whole segment is slope, the cut goes into the stroke's shape before
      pieces are made, as a clicked corner does (`stroke_pieces`). The builder confirms that with a test (single off a
      double straight into a tunnel is laid). If it can't be done, stop and report: the choice between today's "Can't
      branch off a ramp. Use a flat stretch of track." (a Track 4 gap) and no Y there goes to her.
   4. *Old dead-end node stations:* `carry_on` reads the unshifted end, `lay_y` lays off the stub `end_station_shift`
      made (as `bundle_ends`' stub branch writes pairs on the stub's end). No test: only old saves have them.
   5. *Other family* (tram single dead straight off a rail double): `carry_on` takes any family and the Y is the wider
      piece's kind, so it gets a Y like any single. This is what deleting the dead-straight block leaves; accepted.
6. **Delete in `single_track_pick`**: the T-3609/T-3956 dead-straight block (its condition is now inside `carry_on`,
   reached first by both callers), with its `STRAIGHT_ON_M` use.
7. **Docs.** track-rules.md: R105 added (below); R68's Check swaps the old test for the clicked one. track-and-service.md
   "Single track meeting double track": "Without a pick, the route can take the track on its side of the double or
   beside the other single there" becomes: without a pick, a single carrying on a wider segment's loose end joins all
   its tracks through a Y piece (R105); at other nodes it can take the track on its side or beside the other single.
   test-scenes.md line 49 the same. wiki/tracks.md "Merges" (then `tools/wiki_build.py`), draft: "**Merges.** Single
   track that carries on a double or quad segment with no track clicked joins all of its tracks, through a short piece
   of that track where they come together. You can select and delete it like any track. Start a single from one track,
   or draw one into it, and it carries on that track alone. Double track from older games that meets single track with
   no track picked still narrows into it over {{TAPER_M marker as now}} m."
8. **Changelog** (track): "Switching to single track while drawing on from double or quad track now joins all of its
   tracks through a short piece of that track, so the single runs both ways."

## L2 = T-6821: two or more tracks carrying on a wider segment (about 45 min, Astra, after L1 and T-6817)
1. **net/conns.rs `bundle_widen`**: its pairing (middle tracks one to one around the centre, extras to the nearest by
   place, ties to the lean) moves into one function of two place lists, `fan_pairs`; `bundle_widen` calls it.
2. **draw.rs `carry_on`**: the k == 1 limit goes. **route.rs `lay_y`**: fan = `fan_pairs(Y places, drawn places)`.
3. **Stay, decided by reading:** `bundle_pick`'s no-pick one-port subset (still reached by old two-pair quads and
   `branch_end`'s loose-end check) and `store_joins`' `narrow` window (edits other than strokes lay fresh narrower
   pieces with no ids). Neither is touched.
4. Docs: R105 generalised (below). Wiki "Merges" first sentence: "Single or double track that carries on a wider
   segment with no track clicked joins all of its tracks, through a short piece of the wider track where they come
   together." Changelog: "Drawing on from quad track with fewer tracks now joins all four, through a short piece of quad."

## Rule rows
- **R105, new in L1** (kind: exception to R66), her approved meaning with "segment": "A single that carries on a wider
  segment with no track clicked joins all of its tracks through a short new piece of as many tracks." (26 words). Code:
  `wasm/draw.rs` `carry_on`; `wasm/route.rs` `lay_y`, `part_route`; `ends.rs` `end_eases`. Check: the L1 tests.
- **R105 in L2**: "Fewer tracks that carry on a wider segment with no track clicked join all of its tracks through a
  short new piece of as many tracks." (26 words). Code adds `net/conns.rs` `fan_pairs`.
- **R66 text unchanged** (master's, or T-6483 L2's fold). Its "fewer leave the rest free" now holds where a track is
  clicked or the wider segment doesn't end there; R105 names itself the exception, so R66 gains no clause. Its fan
  clause is what the Y's far node uses. Since both directions are one node shape, a later fold could take R105 into
  R66 if it fits in 30 words.
- **Count: +1** (R105, her choice), 0 removed here; T-6483 L2 still removes two.

## Readers (grep on 571be7839, tests left out)
```
part_route        wasm/route.rs:2368 (owner)  :2136 bundle_ends  wasm/flyover.rs:368 (signature kept)
single_track_pick wasm/route.rs:1514 (owner)  :1672 end_target_offs  :1988 bundle_ends
end_target_offs   wasm/route.rs:1659 (owner)  :1646 route_end_targets
end_pick          wasm/draw.rs:837 (owner)  :1079 branch_end  wasm/route.rs:1620 :1679 :2009
bundle_pick       net/conns.rs:1052 (owner)  wasm/draw.rs:846 end_pick
bundle_widen      net/conns.rs:1154 (owner)  wasm/draw.rs:855 end_widen  wasm/route.rs:2140
shifted_orig      wasm/route.rs:1627 (owner)  :1662 end_target_offs  :1985 bundle_ends  (+ carry_on)
STRAIGHT_ON_M     wasm/draw.rs:1014 (owner)  :833 stroke_lean  wasm/route.rs:1529 :1613 (goes) :1689
end_target        ends.rs:274 (owner, unchanged; :285 side join skipped because lay_y links the single's end)
end_eases         ends.rs:360 (owner, unchanged; eases the Y's far ends from its Op::Laid)
unmet_joins       ends.rs:157 (owner)  world/reroute.rs:67 :80 lay_joins (unchanged: the Y's joins meet after eases)
store_joins       net/conns.rs:580 (owner)  world/reroute.rs:38 (skips nodes whose ends all have ids: the Y's do)
leads_at          ends.rs:488 (owner, unchanged; clicked and old cases still use it)
s_cap             net/edit.rs:173 (unchanged: it caps single S pieces; the Y is 2+ tracks, like a fewer->more ramp)
```
Pricing, delete, construct, undo, save: no reader changes; the Y is a piece like any other (`wasm/money.rs`,
`wasm/links.rs` `delete_pick` and `construct_ops_with_plan`, `world/history.rs`, `save/encode.rs`).

## Deletes
- L1: `single_track_pick`'s dead-straight block and its `STRAIGHT_ON_M` use there; the old test's bend-side
  expectation; T-6483-plan.md's L1 (superseded: no drawn lead).
- L2: `bundle_widen`'s inline pairing (moved into `fan_pairs`).

## Tests (wasm/trackedit_tests.rs, fixture `double_end`; `scenes::straight_on(api, 4, ...)` for quads)
- L1 flip `a_single_from_a_loose_end_takes_the_track_it_bends_to`, renamed `a_single_carrying_on_a_double_joins_both_tracks`:
  both hands, bending left, right and straight, no pick, also with the double constructed first: one new 2-track piece
  at the double's end, linked one to one there, both its tracks linked to the single at its far node; the single runs
  both ways; the double's rails exactly as before; at the far node both Y tracks sit on the single's offset, at the
  double's end 2 m either side (mirrored); undo leaves the network as before.
- L1 `a_single_carrying_on_a_quad_joins_all_four`; a 12 m single off a double is laid with a 6 m Y; deleting the single
  and drawing a new one from the Y's point adds no piece and links both Y tracks to it (case 1); a single off a double
  straight into a tunnel is laid (case 3).
- L1 clicked stays one: `set_route_join` naming slot 0, then 1: the single links that slot, no Y piece.
- **T-3956-shaped fixtures, decided now:** `perdir_tests.rs` `split_world` with `rail` 2 (used by
  `t3348_split_legs_stop_each_way_on_its_own_leg`) draws her split's two legs off double ends with no track clicked.
  Its setup clicks a track for each leg (as she would now), expectations unchanged. Any other test that draws a single
  off a double's loose end with no click and expects one track or a parted double: same setup change if it is about
  something else; if it states the old rule, its expectation becomes the Y. The builder lists each one changed.
- L2 `a_double_carrying_on_a_quad_joins_all_four`: tracks 0,1 onto the double's 0, tracks 2,3 onto its 1, mirrored;
  `a_double_carrying_on_a_triple_is_centred`: the double centred on the triple, the middle track on one side.
- **Stop rule:** a placed rail moving in any of these, or a test outside the cases above changing result: stop and
  report which rule it states.

## What the player will see
Draw double track, keep placing and switch to single: the ghost shows about 80 m more of double past the double's end,
its two tracks coming together onto the single, mirrored. Place it: the single runs both ways and the short double is
its own piece; select it, delete it or one of its tracks; it is charged as double. Quad to single, and in L2 quad to
double, gives a short quad piece fanning in the same way; triple to double is lopsided, centred. A clicked track, or
pointing at one when drawing into it, still joins only that track, with no Y. Fewer -> more works as now. Placed track
never moves. Things a player may notice:
- Zoomed out no click names a track, so the Y is the usual case there, too small to see; it shows in the price: 80 m
  times the extra tracks (three extra off a quad), more in a tunnel.
- Construct on the selected single alone leaves its Y planned (R78), so a line over it stays planned (R56) until the Y
  is built too (Construct all builds both).
- Deleting the single leaves 80 m of double whose tracks come to a point, as fewer -> more leaves today (her call).
- After a no-click single has carried on, the double's end is a plain joint: a second single drawn from there with a
  track clicked branches off that track. To part a double into two singles, click a track for each.
- A station whose platform would reach the Y's far node is refused as a junction; that point used to be the double's end.

## Not asked for
- Should Construct on a single also build the Y piece it carries on from?

## Edit time, derived state, overlap
- **Edit time: on the edge.** `part_route`'s core sketches the batch twice (route.rs:2379, 2410), and the ghost runs it
  on every pointer move; parting is rare, carrying on with a single is not. The L1 game run times one hover (single
  carrying on a double) on the real NYC save, against master in the same run; a step slowdown (about 2x) goes to her.
  No scan, no cache skipped, no whole-save work. **Derived state:** none: the Y and its joins are stored at laying.
- **T-6817 (taking):** both landings edit `bundle_ends`; L2 edits `bundle_widen`. Land after T-6817 and re-read.
- **T-6483 L2:** independent; if it lands first, L1's `end_target_offs` edit goes above its k == 1 pick lookup.

## Done command and production files
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`; `node trainworld/checks/gates.mjs --change feature`.
One game run each after `agent_cargo.py wasm`: draw a double (L2: quad), switch to single (L2: double) while placing,
bend it; ghost and placed track show the Y; select and delete the Y piece; L1 also: the same off a spread end station's
double (the Y should not halve its ease), and the hover timing above.
L1:
```
trainworld/sim/src/track/wasm/draw.rs#carry_on#end_pick
trainworld/sim/src/track/wasm/route.rs#part_route#lay_y#bundle_ends#end_target_offs#single_track_pick
trainworld/sim/src/track/wasm/trackedit_tests.rs#a_single_from_a_loose_end_takes_the_track_it_bends_to
trainworld/sim/src/track/wasm/perdir_tests.rs#split_world
trainworld/docs/track-rules.md  trainworld/docs/track-and-service.md  trainworld/docs/test-scenes.md
trainworld/wiki/tracks.md  trainworld/wiki/read/tracks.md
```
L2:
```
trainworld/sim/src/track/net/conns.rs#bundle_widen#fan_pairs
trainworld/sim/src/track/wasm/draw.rs#carry_on
trainworld/sim/src/track/wasm/route.rs#lay_y
trainworld/sim/src/track/wasm/trackedit_tests.rs
trainworld/docs/track-rules.md  trainworld/wiki/tracks.md  trainworld/wiki/read/tracks.md
```

## Estimate
**L1 about 75 min** (core split and `lay_y` with its cases 30, predicate and aim 10, tests and fixture setups 20, docs,
wiki, changelog 5, suite, game run and hover timing 10), about +180/-50. **L2 about 45 min** (fan move 15, tests 10,
suite and run 20), about +40/-35. Similar: T-6718 (Astra, 26 min, +107/-157), T-6491 (25 min, +161/-55), T-6476 A
(+249/-268). Builder: Astra.

VERDICT: simplest
