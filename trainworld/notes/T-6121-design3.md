# T-6121 L2 design 3: one walk, the stored pushes as the track filter

**Calls before build (orchestrator 13, 12-13, the Neon check's three gaps, notes/T-6121-design3-check.md):** (1) `t6070` case 7 (spread_tests.rs, calls `compute_station_spread_in` with `&[ne, next_e]`) relied on the 20 m clearance this design drops at unadmitted forks: update its call to the `Covered` form and change only its setup so the spread still fails for a real reason (a next piece shorter than the S's least length); keep its assert, and if no setup keeps it meaningful, delete it and say so. (2) The S is capped at the end of any admitted way whose outgoing tracks are all unadmitted, nested branch ends included, not only where `way.main` ends. (3) `Network::covered` takes `planned`, so a refresh with `planned = true` (ops.rs) covers held blueprint platforms too.

Written 12-13 against master 755ecaa79 and tree t6121b (uncommitted on 273f6bd88), read only; nothing run. Called by
notes/T-6121-diag3.md. Settles its question; notes/T-6121-plan.md (L2 sections and both mid-build calls) still
holds except where this file says otherwise. Paths under `trainworld/sim/src/track/` unless they start `trainworld/`.

## The fault
Which tracks a station's curve covers is decided by a walk, and there are three walks with different rules:
- the full walk (platform edit, `compute_station_spread_excluding`, held plans): `way_out` with `allowed` None; at a
  fork the main way ends and every connected track becomes a branch way (L1);
- the restricted walk (`refresh_stored_spread_s_with`, `compute_station_spread_in` for opened ends and old cluster
  partners, `stored_subset_pushes`): `allowed` is the stored *pieces*; at a fork it first tries `Through::PastTurnout`
  onto an allowed piece, so the main way runs on and the other arm is never walked; otherwise only allowed pieces;
- legacy load (`!spreads_known`) and pricing (`allow_turnout`): `PastTurnout` everywhere.
The stored push list already says, track by track, what the curve covers, but the restricted walk keeps only its
pieces and works the tracks out again. Rerun 7 (the single dropped) and rerun 9 (a double track dropped) are both
the restricted walk taking a different shape from the walk that stored the curve.
**This is live on master, not only in the tree:** after L1, a station whose curve runs through a single branch off a
double has pushes on both arms; a neighbour's edit refreshes it (ops.rs `process_s_only`), `past_turnout` runs the
main way on along the double, the single's push is dropped, and its rail comes off by the push. L1 must not ship
without this landing.

## Simplest model and invariant
- **Invariant: a station's stored pushes are the one record of which tracks its curve covers; every re-spread walks
  the same `way_out`, and a restricted one pushes a track past a branch only if that track is in the record or on a
  newly laid piece. So a refresh with nothing changed returns exactly the stored pushes.**
- One walk: `way_out` loses `allowed` and `allow_turnout`. It walks every track it carries on to (plain joints and
  crossovers always: same track, her 12-13 principle) and makes a branch way of every track connected at a fork, for
  every caller. The full and restricted walks then see the same ways and the same stops.
- One filter, applied where the ways are used (`spread_group`): `allowed: Option<&[u32]>` becomes
  `Option<&Covered>`, a sorted list of (piece, key) built by one function from the stored group's pushes, every track
  of its members' platform pieces, and every track of extra laid pieces. A branch way is admitted when its first
  track is covered (or there is no filter); an admitted branch way carries on along its whole length (one track from
  its real start to its real end). Unadmitted branch ways get no push, but their stops still count in `room_out`.
- **A fork where no branch way is admitted caps the S at the fork node** (the S may reach the node, not run past
  it; no 20 m clearance, since no rail there moves). This is what the stored curve had: a full walk pushes every
  branch the S reaches, so an unadmitted fork lay at or beyond the stored S end. Needed once L2 lets a branch be
  clicked within 20 m past a curve's end (the slide that kept it 20 m out goes): today a later refresh would read
  that fork as a hard stop, shorten the curve by up to 20 m, and could refuse the neighbour's edit.
- Piece-level readers stay piece-level, reading the same `Covered` (`has_piece`): `lanes_around_in` and
  `expand_cluster` (lanes at the platforms include unpushed tracks, which are never in a push list) and
  `spread_clear`'s skip of unpushed track drawn since. One builder, two questions; no second list.
- **`PastTurnout` goes from `way_out`** except the legacy arm (`!spreads_known`, saves older than stored spreads,
  computed once at load and stored). Keeping that arm is the one exception, so those saves load as they do now; the
  lie: such an old curve that ran its main track through a branch may refit slightly at its first refresh (branch-way
  stop rules). `track_step`'s `PastTurnout` stays for stubturn.rs.
- **`Forks` goes; the sibling rule stays (mid-build call 2) but is derived from the pushes.** Tracks that leave one
  branch are not each other's neighbours within the S (T-6416's plan says the same: that crossing is the branch's).
  `spread_clear` works it out from its own `pushes` argument: a fork is a node where one pushed track connects to
  tracks of two or more other pushed pieces (`node_at` pairs, crossover singles excluded, as `way_out` reads them);
  each arm is the pushed pieces reached from one of those pieces away from the node; two pieces in different arms of
  one fork are skipped as pieces sharing a node are. Legs can't carry the fork: `spread_clear` sees pushes only, also
  for held plans (`spread_clear_pushes`), which is why the tree threaded `Forks` through 15 call sites.
- **Why nothing simpler:** no filter at all (A) pushes old saves' kept branch ends twice (T-6070, the reason L1
  added the filter) and lets a neighbour's refit grab track it never moved; the tree's patch (shortcut only when no
  other allowed branch connects) keeps two walks and repairs the second; walking only covered tracks (the diag's
  wording) hides an unadmitted branch's stops and can lengthen a curve at a refresh.

## First step of the run (before any code change, about 10 min)
On the tree as it is, put `(width, tracks)` in the "refresh lost branch track" message and print once, for the
failing fixture: br's stored pushes (piece, key, s, d, l) and the stored and refreshed pushes of the main tracks
feeding br at the node (their l either side). Record in notes/T-6121.md which holds: (a) stored has br key 1, the
feeding track's refreshed l equals stored, refresh lacks br key 1 (the walk never reached it); (b) refreshed l is
shorter than stored; (c) stored has no push on br key 1 and the feeding track is unpushed at the node. The change
below is the same for all three. If none holds, stop and report. Remove the print.

## Changes (one landing, tree t6121b kept)
- **Tree:** keep ends.rs `opened_spreads` (per track, `branched`), draw.rs `branch_end`, reroute.rs, load.rs,
  mend.rs, net.rs comment, ops.rs `SpreadPlan` comments, docs, strings, changelog, tests. Revert to master: all of
  net/spread.rs (only `Forks` and the emit loop for it), net/spread/way.rs (the `past_turnout` patch), and ops.rs's
  held-plan loop (`compute_station_spread_for_check`, `forks` tuples). Rebase on master first (no master change to
  spread.rs, way.rs, ops.rs, ends.rs or spread_tests.rs since 273f6bd88).
- **net/spread/way.rs `way_out`:** drop `allowed`, `allow_turnout` and the `past_turnout` closure; `through` is
  `PastTurnout` only when `!spreads_known`. Branch ways for every connected track (crossover singles excluded) as now.
  Each branch `Way` already knows its first leg; nothing new on `Leg`.
- **net/spread.rs `Covered`:** new small type (sorted (piece, key); `has_track`, `has_piece`) and one builder
  (`Network::covered(owner/members, extra_pieces)`) replacing the piece lists built in `compute_station_spread_in`,
  `refresh_stored_spread_s_with`, `stored_subset_pushes`, ops.rs's opened loop and `plan_spread_edits`' old-partner
  list. `SpreadPlan::old_partners` carries a `Covered` built at plan time (before the edit), as its pieces are now.
- **net/spread.rs `spread_group`:** `walk` combines stops as now over all branch ways; adds the cap where the main
  way ended at a fork with branch ways but none admitted. The emit loop pushes admitted branch ways only.
  `own_way` (:1117) and `spread_affected_by` call the one `way_out`. The parted check (:1169) keeps reading
  `stored_spread(n)` per track: it asks "already pushed", not "admitted".
- **net/spread.rs `spread_clear`:** derive fork arms from `pushes` as above; skip sibling pairs beside the shared-node
  skip. `spread_clear_pushes` keeps its master signature. `lanes_around_in`, `expand_cluster`, `lane_shifts`,
  `spread_groups_raw`, `compute_station_spread_with` take `Option<&Covered>`.
- **Docs:** docs/track-rules.md R72: "A track crossing a station's moved tracks on one level, a branch's own tracks
  included, never stops the spread; only a crossing at the platforms is refused." R1 and R3 name the invariant's
  code (`spread_group`, `Covered`); the worker's R8, R59, E29 text stays. DECISIONS.md Track: the store-once filter,
  the legacy `PastTurnout` exception and its lie.

## Readers, from a search (master unless "tree")
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `allowed` piece list, built | net/spread.rs:494-500 (`compute_station_spread_in`), :514-533 (refresh), :944-952 (`stored_subset_pushes`); world/ops.rs:309-311 (opened, incl. tree `branched`), :1120-1140 (`old_partners`), :350 (old partner re-spread) | becomes `Network::covered` |
| `allowed`, read per piece | net/spread.rs:187/:208 `lanes_around_in`; :666/:686 `expand_cluster`; :739/:741 `lane_shifts`; :1264/:1361 `spread_clear` | `Covered::has_piece` |
| `allowed`, read in the walk | net/spread/way.rs:66, :81 (`past_turnout`, goes), :97 (branch arm); net/spread.rs:1117, :1149 | moves to `spread_group`'s emit and cap |
| `allowed.is_some()` + stored per track | net/spread.rs:1169 (parted check) | unchanged |
| `way_out` | net/spread.rs:571 `spread_affected_by`, :1117 `own_way`, :1149 `walk`; way.rs:58 `pushed_pieces` (test) | net/spread/way.rs |
| `Through::PastTurnout` | way.rs:74 (legacy kept, `allow_turnout` goes), :81 (goes); net/corridor.rs:75-121; stubturn.rs:276 (unchanged) | net/corridor.rs |
| refresh | world/ops.rs:295 (`process_s_only`: hit_others :339, s_refresh :354, resized :357, seam waves :372), :459 (held plans, planned) | net/spread.rs |
| `compute_station_spread_in` | world/ops.rs:311, :350; spread_tests.rs:3813 | net/spread.rs |
| `stored_subset_pushes` | net/spread.rs:1620, :1629, :1638, :1645, :1652 (pricing) | net/spread.rs |
| `spread_clear` | net/spread.rs:586 (`spread_clear_pushes` <- world/ops.rs:441), :1023 | net/spread.rs |
| `Forks` (tree, goes) | tree net/spread.rs `Forks`, `compute_station_spread_for_check`, 12 `Forks::default()` sites, emit loop; tree world/ops.rs:402-452 | none |

## Deletes
- `Forks`, `compute_station_spread_for_check`, the `forks` parameter on `spread_groups_raw`, `spread_group`,
  `spread_clear`, `spread_clear_pushes`, and the held-plan tuple change in ops.rs (all tree-only).
- `way_out`'s `allowed` and `allow_turnout` parameters, its `past_turnout` closure (master) and the tree's patch to it.
- The five hand-built "stored pieces plus platform pieces" lists (one builder instead).
- The test's "every branch track has a refreshed push" assertion (replaced, below).

## What the player will see
Nothing new beyond L2's plan: a branch clicked on a station's curve starts there and stays joined. This landing
makes "stays joined" hold when a *neighbouring* station is edited, deleted or lengthened (today, on master, that
refit drops a single branch's push and its rail comes off by up to the push), and keeps a curve whose end lies just
before a branch at its length when a neighbour is edited, instead of shortening it or refusing that edit. No text.

## Edit time
Restricted re-spreads now walk unadmitted branch ways too (bounded by the S's reach and the one visited set), and
`spread_clear` does one `node_at` per node of its pushed pieces. No whole-save scan, no loop over stops, pairs or
lines, no cache skipped. Fewer calls than the tree (no `Forks` maps per call).

## Derived state
None kept. `Covered` and the fork arms are worked out per call from `Station::spread` and the node pairs.

## Production files (for --files)
- trainworld/sim/src/track/net/spread.rs#Covered#covered#lanes_around_in#compute_station_spread_full#compute_station_spread_excluding#compute_station_spread_in#refresh_stored_spread_s_with#spread_clear_pushes#compute_station_spread_with#expand_cluster#lane_shifts#stored_subset_pushes#spread_groups_raw#spread_group#spread_clear#spread_affected_by
- trainworld/sim/src/track/net/spread/way.rs#way_out#pushed_pieces
- trainworld/sim/src/track/world/ops.rs#apply_spread_updates#SpreadPlan#plan_spread_edits
- kept from the tree: ends.rs#opened_spreads, wasm/draw.rs#branch_end, world/reroute.rs#apply_rerouted_inner,
  world/load.rs#ends_push_free, wasm/mend.rs#keeps_mend, net.rs#Issue, wasm/spread_tests.rs (tests below),
  trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json, trainworld/changelog/next.json
- trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md, trainworld/DECISIONS.md

## Tests, done command, fixtures
- `t6121_a_branch_starts_where_clicked_on_a_station_curve` (tree, fixtures `island_across_joint`, `quad_island_end`):
  the refresh assertion becomes "refresh with nothing changed equals the stored pushes" (same (piece, key) set; s, d,
  l within 0.01 m), labelled `(width, tracks)`, for all three fixtures. Add one case on `island_across_joint`: a
  single branch clicked 5 m past the stored curve's end on track 0: no issue, stored pushes unchanged, and refresh
  equals stored (master: the refresh shortens the curve by the 20 m clearance or errs).
- `t6121_a_station_curve_runs_on_through_a_branch` (L1, single case): after the lengthen, refresh equals stored
  (master: refresh drops the single's push, the rerun 7 shape).
- Stop rules: t6070 (old saves), save tests, t6183, t6197, t6394 pair, t6395, t3976/t5226 pricing, offset_tests'
  StationCurve ghost: stop at the first failure, report test, expected, got, and which is right. If refresh still
  differs from stored after the change, stop and print the two sides' stops (`room_out` per way).
- Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, `npm run check --prefix trainworld/app`,
  `node trainworld/checks/i18n.mjs`, `node trainworld/checks/gates.mjs --change feature`. Budget "Trip figures, sim"
  without `--full`; NYC figure diff at landing (pricing and S caps may move where a curve meets a branch).

## Order
- This landing first, then T-6414 L1 (which also changes `way_out` and `spread_group`): it rebases onto the
  one-walk `way_out` and must keep the filter in `spread_group`. T-6416 (crossings by drawn rails) shares no function
  here; `spread_clear` reads its crossings unchanged.

## Estimate and builder
Similar: T-6121 L1 (+145/-93, same functions, landed 273f6bd88); T-6394 71 min; T-5880 68 min. This run: print 10,
revert and rebase 10, `Covered` and its five callers 20, `way_out` and `spread_group` filter and cap 20, derived
fork arms 15, two test edits and one case 10, suite and gates 15: **about 100 minutes, one landing** (under 150, no
split). Builder: Gemini Neon (track work), in tree t6121b.

VERDICT: simplest
