# T-6483 plan: a single carrying on a double joins both tracks; the last guesses go; R57, R66, R69 become one row

Read-only plan, 12-17, against master 2cbf25013. Paths are under `trainworld/sim/src/track/` unless they start with
`trainworld/` or `app/`. Nothing built or run. Sources: notes/T-6476-plan.md (landing 4), the trim proposals
(artifacts/trainworld/scratch/orchestrator/track-rules-trim/proposals.md, candidate 10), notes/T-6718-plan.md (R66's
wording), artifacts/trainworld/review/double-single-merge-options-2026-12-17.md, and her 12-17 words: "ok lets do case 2
inside and skip alt click and clikc spot. r66 addition probably needs to be its own rule cuz its too long".

**Smaller than feared: about 100 minutes, two landings.** T-6476 A and B, T-6467 and landing 3 (the app sends a pick
wherever tracks can be told apart, 6b95b3750) already did most of landing 4: `bundle_pick`'s aim, `pick_aim_at_node`,
`picked`, E29 and `StationCurve` are gone. What is left is two small deletes and a docs fold.
- **L1 first (to file as its own task, about 40 min, Neon): a single carrying on a double's run joins both tracks.**
  One condition in `single_track_pick`. Touches nothing T-6817 or t6807 holds. Can launch now.
- **L2 = T-6483 (about 60 min, Neon), after L1 and after T-6817 lands:** the two deletes and the row fold. The fold
  rewrites R66, which T-6817 (double drawn onto single at a branch point) may change; its code may touch
  `net/conns.rs` `clicked_ends` / `bundle_widen` and `wasm/route.rs` `bundle_ends` / `pair_route_ends`. L2 edits none
  of those functions, only R66's row. L1 edits only `single_track_pick`, which T-6817 (two tracks drawn) never calls.

## Model and invariant
**A track named by a click is the one fact about an end; with none named at a double's loose end, the single joins both
tracks.** "No track named" already says the run carried on (the app's `goOn` in app/src/map/trackDraw.ts sends no pick
on the next segment), so no new flag or stored state. Nothing simpler: today's "bend side" guess is the extra thing,
and deleting its condition is the whole change.

**Does the merge move a placed double?** No. `ends.rs` `end_eases` eases only ends the edit lays (`Op::Laid` from
`LaidEnds::run` of the stroke's own pieces, wasm/draw.rs), so the single's end eases onto one of the double's tracks and
the move to the other is drawn as a lead (`leads_at`). The double's rails and eases are untouched, built or blueprint.
The 40 m narrowing in the wiki is old saves' stored state (`old_ramp`, not `PushFree`), not something an edit makes.
T-6726's `apart_join` rollback reads only ends on pieces of 2+ tracks, so a single's fan never rolls back. No need to
limit the merge to blueprint doubles; L1's test proves it (stop rule below).

## L1: changes
1. **wasm/route.rs `single_track_pick`**, node branch: the T-3956 block that returns `None` (stays unjoined, so the
   double's two tracks both meet the single) drops its `mine.abs() <= STRAIGHT_ON_M` condition and keeps the rest (one
   piece at the node, it is a double). The comment becomes the rule: no track named at a double's loose end joins both.
   The split branch (a single starting mid-piece, a branch) keeps its bend side: her case is an end, not a branch.
   The T-3609/T-5194 block (a second single beside one already there) is untouched.
2. Nothing else in code: `end_target_offs` already gives offset 0 (the double's centre) when `single_track_pick`
   returns `None` at a one-piece node, as for a straight single today; `bundle_ends` and `pair_route_ends` already
   leave the end for `lay_joins`, which fans both tracks onto it (R13's fan, `pair_window`).
3. **Docs.** track-rules.md: new row (below); R68's Check column swaps the old test name for the new one.
   track-and-service.md "Single track meeting double track": "Without a pick, the route can take the track on its side
   of the double..." becomes: without a pick a single carrying on a double's loose end joins both tracks (R105);
   elsewhere it can take the track on its side or beside the other single there. docs/test-scenes.md line 49: "A single
   drawn off a double's end with a track clicked joins that track; with none clicked it joins both."
   wiki/tracks.md "Merges" (then `python trainworld/tools/wiki_build.py`), draft:
   "**Merges.** Single track that carries on a double's run with no track clicked joins both of its tracks, and runs
   both ways. Start a single from one track of a double, or draw one into it, and it carries on that track alone.
   Double track from older games that meets single track with no track picked still narrows into it over {{TAPER_M}} m."
   (keep the existing marker form for TAPER_M).
4. **Changelog** (track): "Switching to single track while drawing on from a double now joins both of the double's
   tracks, so the single runs both ways."

**Rule rows, L1: +1.** New row after R66, her wording:
`| R105 | A single that carries on a double's run with no track clicked joins both tracks. | rule | wasm/route.rs single_track_pick; net/conns.rs pair_window; world/reroute.rs lay_joins | wasm/trackedit_tests.rs a_single_carrying_on_a_double_joins_both_tracks |`
It can't fold into R66 (her call, and R66 is at 30 words).

## L1: tests (wasm/trackedit_tests.rs, fixture `double_end` there, `scenes::straight_on`)
- **Flip** `a_single_from_a_loose_end_takes_the_track_it_bends_to` (her answer covers it), renamed
  `a_single_carrying_on_a_double_joins_both_tracks`: right- and left-hand, the stroke bending left, right and dead
  straight, no pick: both double tracks reach the single across the node (assert as
  `wasm/conns_tests.rs` `t6150_a_wider_end_meets_a_narrower_one_in_a_fan` does), the single runs both ways
  (`edge_way == 0`), and the double's rails are exactly as before. Once more with the double constructed first.
- **Clicked stays one track:** the same double, `set_route_join` naming slot 0 then 1, as start and as end: the single
  links that slot only and runs one way (R68).
- **Stop rule:** if the double's rails move in either case, stop and report (then the merge would be limited to
  blueprint doubles). Any other test changing result in the full suite: stop and report which rule it states.

## L2 = T-6483: changes
1. **wasm/route.rs `carry_pick_across`:** the "Fallback when not connected: match lateral offset" half goes. A pick on
   a piece not joined to the host there answers `None`, and `drawn_tail_merge` falls back to its no-pick rule (the
   double's other track from the tail's link), as for a stroke with no pick. Since T-6476 B the slid pick moves with
   `branch_end`, so the station-slide case the fallback served no longer reaches it.
2. **wasm/draw.rs `link_pick`:** its own heading search (which end of the picked piece faces across) goes; it asks
   `Network::clicked_end`, the one function that says which end a click means, and answers only when that end is on
   the picked piece itself (as today: an own-side pick is left to `bundle_ends`), with the Loose/Link check kept.
3. **wasm/route.rs `end_target_offs`:** the k == 1 lookup of the pick among `ends` (before the single-piece fallback)
   goes if nothing reaches it: `end_pick` answers every pick at a node, the split branch of `single_track_pick`
   answers picks mid-piece, and a lone single is the next line's answer. If a case does reach it, keep it and name it.
4. **Stay, with reasons:** `link_ends` (it stores `Join::Link` on a single extending a loose single, where `end_pick`
   has nothing to choose; folding it into `bundle_ends` would change what a plain extension stores). `bundle_pick` and
   `bundle_widen` (strokes with no pick). The T-3190 block in app/src/map/trackSnap.ts `snap`: it widens where a
   pointer counts as the double's end node, a snap area, not a guess at the track; the node's track then comes from
   `withJoin`.
5. **The fold: R57, R66, R69 become R66.** Both pick paths already share `Network::clicked_window` (`clicked_ends` at a
   node, `pick_window` mid-piece), so this is docs. Draft (30 words): "New tracks join tracks one to one, side by side
   around the clicked track (else the middle), across pieces; more fan onto the outer ones, fewer leave the rest free."
   Code column: the union of the three rows' (`clicked_ends`, `clicked_window`, `bundle_pick`, `bundle_widen`,
   `nearest_pairs`, `pick_window`, `branch_end`, `pair_route_ends`, `end_target_offs`, trackSnap.ts `pointerJoin`,
   `snap`); Check: the union of their tests. Start from R66 as T-6817 leaves it. References retargeted to R66:
   net/conns.rs comments at the R57 mentions (`nearest_pairs`, the T-5121/T-6150 note), wasm/route.rs
   `end_target_offs` (R69), wasm/conns_tests.rs (R69, R13/R57), docs/track-and-service.md (R69, `pick_window`).

**Rule rows, L2: -2** (R57 and R69 removed, R66 rewritten). Both plans together: -1. "With no split or refusal" leaves
R66: "join" already says the stroke is laid, and refusals are listed under Goals Track 4.

## Deletes
- L1: the `mine.abs() <= STRAIGHT_ON_M` condition in `single_track_pick`'s node branch, and the bend-side expectation
  of the old test.
- L2: `carry_pick_across`'s lateral-offset fallback; `link_pick`'s heading loop; `end_target_offs`' k == 1 pick lookup
  if unreachable; rows R57 and R69.

## Readers (grep on 2cbf25013, tests left out)
```
single_track_pick   wasm/route.rs:1514 (owner)  :1672 end_target_offs  :1988 bundle_ends
STRAIGHT_ON_M       wasm/draw.rs:1014 (owner)  :833 stroke_lean  wasm/route.rs:1529 :1613 (goes) :1689
carry_pick_across   wasm/route.rs:1482 (owner)  :832 drawn_tail_merge
link_pick           wasm/draw.rs:977 (owner)  wasm/route.rs:1667 end_target_offs  :1819 link_ends
clicked_end         net/conns.rs:974 (owner)  :994 clicked_ends  wasm/stroke.rs:522
clicked_window      net/conns.rs:962 (owner)  :1019 clicked_ends  wasm/draw.rs:1064 pick_window
end_pick            wasm/draw.rs:837 (owner) :1079  wasm/route.rs:1620 :1679 :2009
R57/R66/R69 refs    net/conns.rs:1576 :1647  wasm/route.rs:1723  wasm/conns_tests.rs:287 :342
                    docs/track-and-service.md:1144  docs/test-scenes.md:49
```

## What the player will see
L1: drawing a double and switching to single while placing, the single joins both tracks of the double and runs both
ways, whether it bends or runs straight (today it took the track on the side it bent to and ran one way). Starting a
single from one track of a double's end, or drawing a single into one, still joins only the track clicked. Zoomed far
out, where a double draws as one line and a click names no track, a single from or into its end also joins both (the
0.4 behaviour; her Option A listed it). Placed track doesn't move. L2: nothing.

## Not asked for
- Should a double carrying on a quad's run with no track clicked (switching 4 to 2 while placing) also join all four?
  Today it takes the middle pair and leaves the outer two free. Not built.
- Should the single's end ease onto the double's track on the side it bends to? Today a straight merge picks one
  arbitrarily for the drawn end (the lead goes to the other); looks only. Not built.

## Edit time, derived state, overlap
- **Edit time:** L1 removes a test; L2 removes a loop. No scan, cache or whole-save work. **Derived state:** none.
- **t6807** holds net.rs `Derived`, net/derive.rs, world.rs `Dirty`, world/history.rs, world/reroute.rs
  `merge_derived`, world/impact.rs: neither landing touches them (`lay_joins` is only named in a row).
- **T-6817:** see the top. If its plan edits `single_track_pick` or `link_pick`, land it first and re-read.
- **Goals:** no new refusal or rollback; Track 1 holds (tested), Track 5 untouched (no click), Track 8 helped.

## Done command, both landings
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`; `node trainworld/checks/gates.mjs --change fix`
(L1) / `--change delete` (L2). L1 also one game run after `agent_cargo.py wasm`: draw a double, switch to single while
placing, bend it; ghost and placed both join both tracks. L2: no game run (nothing a player sees).

## Production files
L1:
```
trainworld/sim/src/track/wasm/route.rs#single_track_pick
trainworld/sim/src/track/wasm/trackedit_tests.rs#a_single_from_a_loose_end_takes_the_track_it_bends_to
trainworld/docs/track-rules.md  trainworld/docs/track-and-service.md  trainworld/docs/test-scenes.md
trainworld/wiki/tracks.md  trainworld/wiki/read/tracks.md
```
L2:
```
trainworld/sim/src/track/wasm/route.rs#carry_pick_across#end_target_offs
trainworld/sim/src/track/wasm/draw.rs#link_pick
trainworld/sim/src/track/net/conns.rs#nearest_pairs
trainworld/sim/src/track/wasm/conns_tests.rs
trainworld/docs/track-rules.md  trainworld/docs/track-and-service.md
```

## Estimate
**L1 about 40 min** (change 5, tests 15, docs, wiki and changelog 10, full suite and game run 10), about +45/-20.
**L2 about 60 min** (deletes 20, fold and references 20, full suite and gates 20), about +15/-45 code, -2 rows.
Similar: T-6718 (Astra, 26 min), T-6491 (25 min), T-6476 A (+249/-268). Builder: Gemini Neon for both.

VERDICT: simplest
