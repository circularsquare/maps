1.
VERDICT: simplest
Removing the family filter in [spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L463) and [trackSnap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackSnap.ts#L515), narrowing `tracks > 2` in [route.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L227), and folding [lanes.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread/lanes.rs#L239-L260) into `for_each_group` reuses the existing multi-node `Station` and `lanes_around_in` model with no new stored fields or repair pass.

2.
edit time ok
`lanes_around_in` keeps its `self.grid.in_box(b)` spatial gate ([spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L460-L462)); `for_each_group`'s longest-platform pass is over `plats` only; `expand_cluster`'s second `lanes_around_in` read runs only when a partner platform is longer.

3.
derived state: none
No new stored or derived fields; existing stored spreads stay until edited.

4.
visible: as asked
Matches Anita's 12-14 and 12-17 answers; the two minor consistency additions (3+ track pieces joining bundles, busways snapping symmetrically) are documented in "What the player will see" and changelog.

4b.
limits: ok
No fixed speed/memory numbers in stop rules; no penalty or rule removed (only two tests in [spread_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/spread_tests.rs#L338-L373) that used tram as an immovable neighbour switch to busway and gain a tram-pushed case, covered by her 12-14 yes).

5.
gaps: three code gaps to fix before launch:
- **Mixed-family bundle readers `bundle_end_beside` and `piece_beside`:** the plan's Readers table lists [stroke.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stroke.rs#L433) and [stroke.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stroke.rs#L456) but leaves them unfiltered. `bundle_end_beside` ([stroke.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stroke.rs#L423-L447)) iterates `net.across` without checking family or `tracks == 2`; extending a 2-track train piece beside a bundled 2-track tram piece with the 4-track tool triggers `quad = true` in [route.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route.rs#L1159-L1172) and tries to extend the tram end as train track, and [draw.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs#L941) (`carry_on`) suppresses single-track fan carry-on. Similarly `piece_beside` -> `pair_beside` ([stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L1120-L1135)) makes [crossings.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossings.rs#L565) (`double_run`) refuse with `Alongside` beside a bundled tram piece, and [platpic.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platpic.rs#L109) (`station_picture`) show a bare tram piece as a parallel pair to add a platform to. Filter `bundle_end_beside` (and `piece_beside`, or its two-pair callers) to the same family (and 2 tracks for two-pair quad carry-on).
- **`for_each_group` / `expand_cluster` asymmetry on short-corridor pieces:** using `max_plen` in [spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L1044-L1072) fixes tracks that *curve apart* before `max_plen / 2`, but `lanes_around_in` requires `whole` from `corridor_span` on `f` ([spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L470-L472)) while ignoring `whole` on `e` ([spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L458)). If a 40 m tram stop sits on a 100 m piece ending at junctions beside a 200 m train station on a 400 m piece, `lanes_around_in(e_train, ..., 200.0)` skips `e_tram` (`!whole`), while `lanes_around_in(e_tram, ..., 200.0)` sees `whole == true` for `e_train` and clamps `project_span` to `e_tram`'s ends, still putting `e_train` in two groups. Check `whole` for `e` over `half` when testing neighbours (or guard `seen` in `for_each_group`).
- **Minor naming / busway filter details:** [spread.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/spread.rs#L463) has `self.edge_kind[f as usize].is_busway()` (not `edge_busway`), and should also guard `self.edge_kind[e as usize].is_busway()`; in [trackHover.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackHover.ts#L266-L273) (`countIcon`), family filtering should distinguish rail (`!e.kind`), tram (`e.kind === 2 || e.kind === 3`), and busway (`e.kind === 4`).
- Done command, fixtures, no new off-by-default setting, no post-edit pricing step: all ok.

6.
T-6318 carries no goal head tag in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L785).
goals: none further away
Track 9 loses a refusal (`NoRoomToSpread` beside tram); Track 1's pushing of neighbouring tram track matches R16 for rail and has Anita's 12-14 approval (`a-2026-12-14-63`); Track 4/5 stay safe once `bundle_end_beside` is filtered to same family (gap 1 above).

CHECK: PASS WITH FIXES
