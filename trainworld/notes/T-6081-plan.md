# T-6081 plan: track laid back onto loose ends meets them one to one

## Design round after the Code-written review (12-10)
Supersedes I-6081, L2's refusal and test part 2 below. From the review and the tree's diff; nothing run.

**Premise.** The build assumed the new several-piece branch of `bundle_pick` decides every multi-track join. The
review breaks that three ways: the app sends it no pick (`pointerJoin` picks only when one piece is wider than k), it
runs only at loose nodes while the deleted T-5186 zip served every node, and the badge still sees only one-way singles.

**Simplest model: the app names a track, `bundle_pick` places the window, the badge reads pairs.**
- **I-6081:** where k >= 2 drawn tracks meet track ends on several pieces across, each drawn track pairs with exactly
  one, k neighbours in the node's compiled order (`TrackEnd::pos`): all of them when they number k (any node), else at
  a loose node the k around the track(s) the pointer names; a paired track end no move uses shows the badge.
- **Owner of the window: `Network::bundle_pick`, several-piece branch.** It finds the pick in its list by identity
  (piece and key, plus key2); no `aim` and no `place` decide there. Of the k-wide windows holding every named end, the
  one whose middle index is nearest theirs (none named: the list's middle), ties toward the lean. An explicit pair is
  just two named ends, so the tree's separate pair branch and its place-based window go.
- **The app only names a track:** `pointerJoin` (app/src/map/trackSnap.ts), when k >= 2 and 2+ pieces end at the node
  with none wider than k, sends the track end nearest the pointer `{piece, slot, s}`, plus `slot2` when the next
  nearest is on the same piece (T-5255's gap pick). Its ring sits on that end; the window shows as the sim's preview
  dots (toolMarks.ts draws them, T-4994). The one-piece `wideMulti` path is unchanged.
- **Badge:** `node_unusable` checks every compiled end whose end id has a pair in `conns_at(n)` and that no move uses
  (IN if it arrives, OUT if it leaves), in place of `one_way_single`. Unpaired ends (loose, a narrowing's stubs) say
  nothing. So a dead 1:1 join shows the badge under R55 (an automatic double keeps its running side) or a set track.
- **Non-loose nodes keep the T-5186 zip** (`nearest_pairs`): same compiled `pos`, so it and the pick can't disagree.

**Keep:** `PickedEnd` and `side_by_side` in `BundlePick`; the several-piece list in compiled order, `place` from
`track_off_at` for targets and dots only; `end_target_offs`' per-entry push and its "places fall strictly" escape;
`bundle_ends`' per-piece ids, dedup and Loose to Auto reset; test part 1 (her quad); the singles badge test.
**Undo:** the zip's deletion (restore it and its doc sentence word for word); the several-piece branch's `aim`/`place`
window and explicit-pair branch; `end_pick` passes the pick's identity to that branch, not `aim`.
**Add:** `pointerJoin`'s named track; `node_unusable`'s paired-end test; track-rules R57 (one to one, `bundle_pick`)
and R58 (a paired end no move uses is badged, `node_unusable`), as T-5687 took R56. No refusal row, issue or string.

**Tests,** picks as the app sends them: `pointerJoin` → clockEdits.ts `pk` → `set_route_pick`, `[piece, slot, s, slot2]`.
- F1, `t6081_quad_rejoins_loose_ends_one_to_one`: part 2, pointer between east_d's rails `[.., east_d, near, s, far]`:
  east_d only, no crossing, preview dots on its rails. Part 3, pointer on s1 `[.., s1, 0, s, -1]`: the window holding
  s1 toward the lean. Part 4, no pick (zoomed out, pointer on the node): the middle two. Plus one `play.mjs` run on
  own Vite: a double onto her shape, pointer on the east double, dots and ghost on it.
- F2, `t6081_a_quad_into_a_junction_pairs_one_to_one`: `straight(4, ..)`, far node with two doubles leaving east and a
  double on the quad's own side (not loose); quad drawn there with the pick `pointerJoin` sends (ignored at a
  junction): one pair per quad track, `junction_crosses` false. t5186 still passes.
- F3, `t6081_opposite_ways_join_shows_unusable_badge` adds the 2+ case: her shape, east double set one way into the
  far node, a double drawn with the east-double pick: laid, one pair per track, `node_unusable(far) != 0`. t3164 and
  T-6085's loose-node test unchanged; any other test that newly flags: stop and ask.

**Estimate.** About +130/-60 after a rebase onto master (T-6082, T-5687 touch none of these files); like T-5127
(79 min) and T-5860 (71 min): **about 75 min, one Neon run**; budget "Trip figures, sim" plus "App logic".
Not covered: with more loose ends than k the pick lays a window, never a fork; that case drew an X before, so no loss.

VERDICT: simplest

## The plan the tree was built from (12-10)

**Her call, 12-10 (overrides this plan wherever it says refuse):** "i dont think joining tracks with opposite ways shoudl be refused. it should go through and itll just show the "converging tracks" or "diverging tracks" icon." So no `OppositeEnds` issue, no `issues.oppositeEnds` string, no refusal test, and no both-ends check (Neon gap 3 falls away). The join is laid as drawn; the node where the ways meet shows the existing converging or diverging badge, as any such join does today. Her-case test: asserts the badge is there instead of a refusal. The 1:1 pairing, ordering and push fixes stand.

Revised 12-10 after Neon's check (notes/T-6081-check.md section 5, PASS WITH FIXES): its four L2 gaps are folded in
below ("Neon's check" at the end); its L1 guard went to T-6085's worker.

Written 12-10 against master ecf944be5 (T-5880 landed at 368fd8dc9: `end_target_offs` already reads push-free
offsets, so the station-end push copy in the diagnosis is gone). From reading only; nothing run. Paths are under
`trainworld/sim/src/track/` unless they start with `app/`. Sources: artifacts/trainworld/review/t6081-diagnosis-2026-12-10.md,
her shots her-8800-2026-12-10/quad-rejoin-1..4. Rules: track-rules R5, R9, R13, R36, R55; notes/track-single-unit.md.

## Simplest model and invariant
- **Decide the far end once.** Today three steps each read their own view: targets from one piece
  (`end_target_offs`, "narrower shifted piece across"), pairs from every end (`nearest_pairs`), ways from the laid
  default. At a loose node (nothing on the route's side), `bundle_pick` reads every piece there as one list of track
  ends, left to right; the k picked ends are the targets, the pairs (one each, `bundle_ends`) and the preview dots.
- **Ways are not written.** The pairs are the one stored truth; an automatic track's way already comes from what it
  connects to (`bundle_ways`, 3+ today, doubles after T-6082). A copy of the far end's ways onto the new tracks would be
  a second owner of the same fact, and T-6080's set mark would then call them set.
- **Invariant I-6081:** every track of a 2+ route ending at a loose node is paired with exactly one track end there,
  the k ends side by side in the node's lateral order, ends on that end's rail (R5), and runs the way its pairs give;
  where a new track's two ends make it run into a track running the other way, the route is refused naming that track.
  A node with no track on one side shows no converging or diverging marker.
- **Why nothing simpler:** fixing the targets alone (centre on all ends) leaves the double's X (per-port pairs) and,
  when there are more ends than tracks, a second choice of which ends; fixing the pairs alone (1:1 for 2+) leaves the
  rails on one piece's middle, so they cross. Both read the same pick, so the pick is the thing to make once.
- **Single track is left as it is:** a single drawn to several pieces is a turnout onto each (wiki "Single-lead
  junctions"); only 2+ tracks are tracks side by side that meet ends one to one.

## Two landings (110 min together, over one run, so split; the marker first)
- **L1, new task "A loose track end shows no converging marker" (about 20 min, Neon, any time).**
- **L2, T-6081 "Track laid onto loose ends meets them one to one" (about 90 min, Neon) {after: L1, T-6082}.**
  Before T-6082 a new double keeps the running side's ways whatever it joins, so a 1:1 join against them would be
  refused where today it lays an X. T-6082 must carry the unvoted-unit rule below, or L2 refuses her own case.
  If L2 runs long, the refusal (issue, string, its test) splits off as a third landing.
- **Unvoted units belong to T-6082, not here.** Once doubles take their way from connections, a unit of automatic
  tracks with no voter falls back to each piece's own laid way, so a 1:1 join of pieces whose defaults disagree runs
  head on. T-6082 alone makes this happen (t5186 part 2 hits it with today's `nearest_pairs` zip, before any T-6081
  code), and `bundle_ways` is its file. Line for the top of notes/T-6080-plan.md:
  > **T-6081's check, 12-10 (L1 takes it):** an automatic unit nothing votes for runs the laid way of its longest
  > track (ties: the lower piece id) along the whole unit, not each piece its own laid way (`bundle_ways.rs` `unit`
  > returns that fallback, `derive_bundle_ways` uses it in place of `laid[q]`), so pieces joined one to one never run
  > head on; `pin_old_ways` then sets any old track this moves. Test: t5186 part 2 still gives W E W E.

## L1 changes
- **compile.rs:** new `Network::one_sided(n)`: every port of node n lies on one side (true for 0 or 1 port). Beside
  `port_links`. `node_unusable` returns 0 when `one_sided`, which replaces its `p.n < 2` test ("a bare end says nothing"
  becomes "a loose end, however many pieces end there").
- **net/validate.rs `check_node_with`:** the station check's inline side count (`NodeOneSided`) reads `one_sided`,
  keeping its `p.n >= 2` guard so a 1-port dead-end station is not refused.
- **Test `t6081_a_loose_node_of_several_pieces_shows_no_marker`** (wasm/lanes_tests.rs, built like t3164 there: two
  singles leaving node b on its east side, the west piece deleted, both set one way into b): `node_unusable(b)` is 0,
  and t3164's converging and diverging cases still flag.

## L2 changes
- **net/conns.rs**
  - `BundlePick`: each picked end names its own piece and piece end (today one `edge`/`w` for all), and the pick says
    whether its ends are side by side (consecutive slots on one piece, or neighbours in the list at a loose node).
  - `bundle_pick`: when the node is `one_sided` and the route comes from its empty side, every port is across (crossover
    singles aside, as now); the list is every track there, ordered by the compiled node's lateral order (`TrackEnd::pos`,
    which separates the pieces; drawn offsets alone interleave two unshifted doubles), each placed as now
    (`track_off_at` with its push, sign by piece end, so the preview dots sit on the spread rails). k >= 2 only. With several pieces: k ends or more → the T-5255 window rule (k side by side, nearest
    the pointer, ties toward the lean); fewer → None, as now. One piece across keeps its current rule unchanged
    (count > k; explicit pair, outer parting, A A B B).
  - `nearest_pairs`: the T-5186 lateral zip goes; the pick serves that case (t5186 part 2 is exactly it).
- **wasm/route.rs**
  - `end_target_offs`: the k >= 2 pick branch subtracts each entry's own piece's `spread_push_at` once; the
    side-by-side test is the pick's. A several-piece pick gives targets only when its places rise strictly in list
    order; otherwise none, and each new track's end eases onto the rail it is paired with (`end_eases`), which is R5.
  - `bundle_ends`: target ids, `convert_node` ids, "every track end of the picked piece has an id" and the loose to Auto
    reset go per picked piece; runs read the pick's side-by-side test. A several-piece pick is always one run, so
    `part_route`, `PendingSplit` and the k == 1 double rule only ever see one piece.
  - `route_op`: when either end was a several-piece pick, sketch the finished batch once, after the `ramp_tries` loop
    returns Ok (not once per ramp length), and refuse with the new issue when a drawn track's end at either route
    end (`ra.node` and `rb.node`) has a pair but no compiled move through it (the dead join I-6081 names; with ends
    that disagree, the fallback way agrees with one end, so the dead one can be the other). Release the new nodes
    and edges on the refusal. Reads the compile's moves, so no second copy of the way rule.
- **net.rs `Issue`:** `OppositeEnds { node, track }` (track counted from 1 at the left, looking the way you draw, as
  T-6080's arrows count). **wasm.rs `issue_kind`:** `OppositeEnds:{track}`. **wasm/copy.rs `named`:** its node.
- **app/src/game/issues.ts `describeIssue`:** the `OppositeEnds:` prefix, like `OneWayNoWay:`. i18n en.json and
  context.json (other languages per the i18n rule).
- **Docs:** track-rules.md new rows R56 "A route of 2+ tracks drawn to loose track ends meets them one to one, in
  order across" (`net/conns.rs` `bundle_pick`; check below) and R57 "A new track whose two ends meet tracks running
  opposite ways is refused" (`wasm/route.rs` `route_op`). track-and-service.md 6.1 "Into a wider end": several pieces
  at a loose node are one end. DECISIONS.md: the refusal (orchestrator's call, reversible).

## L2 tests (what each must show)
- **`t6081_quad_rejoins_loose_ends_one_to_one`** (wasm/lane_preview_tests.rs, beside t5858, whose rail helpers it
  uses). Her shape by the player's path: `straight(4, ..)` with an island station near its east end, extended as a
  quad to a far node; there a double east and two singles north-east, the left single one way arriving; the quad
  between station and far node deleted. Then:
  - the far node shows no marker;
  - the quad's preview rails end within 0.05 m of the four loose ends' rails, left to right;
  - placed rails = preview rails within 0.05 m (I4);
  - at the far node each new track has one pair, to its own end, and `junction_crosses` is false;
  - the new quad's `slot_ways` are in, (its unit's fallback), in, out (taken from the ends), and no `OppositeEnds`;
  - after `construct_all`, built rails = placed rails within 0.05 m.
  - The same with a double instead, pointer on the east double: it pairs with those two tracks only, no crossing.
- **`t6081_a_track_whose_ends_run_opposite_ways_is_refused`:** a double laid between two loose nodes of two one-way
  singles each, where the singles meeting track 1 run opposite ways: preview and `add_route` both refused with
  `OppositeEnds:1`, nothing changed.
- **Expected:** t5186 part 2 still passes through the new path (W E W E, ordered by compiled position; its doubles'
  places tie, so it pins no targets). Any other existing test that fails: stop and ask.
- **Stop rule:** if built rails differ from placed while placed = preview, stop and report it as a third piece (the
  Construct jump); don't fix it in this landing.

## Readers, from a search (owners in bold)
- **`Network::bundle_pick`** (net/conns.rs:244): wasm/draw.rs:931 (`end_pick`) only.
- **`end_pick`** (wasm/draw.rs:926): wasm/route.rs:1742 (`single_track_pick`, k = 1, unaffected), :1815
  (`end_target_offs`), :2129 (`bundle_ends`).
- **`BundlePick`** (net/conns.rs:59): wasm/route.rs:1743, :1816-1818, :2123-2126 (made from a `SingleTarget`), :2135,
  :2140, :2150-2152, :2160-2187, :2194, :2245, :2269 (`PendingSplit.places`), :2271 (`part_route`);
  wasm/flyover.rs:370 (`part_route` from `PendingSplit`), :402 (`plan_flying_split`). `PendingSplit.places` keeps its
  type (a one-piece pick's slots), so flyover.rs is read only.
- **`nearest_pairs`** (net/conns.rs:664): wasm/route.rs:2020 only.
- **`node_unusable`** (compile.rs:1159): wasm/flip.rs:28, :44 (fewer flip reports, correct); wasm/lines.rs:1303 (no
  ends across at a loose node, no change); wasm/snapshot.rs:806 (the badge); wasm/lanes_tests.rs:595-626.
- **The side count** (net/validate.rs:288-289) folds into `one_sided`.
- **`Issue`** (net.rs:913): new variant read by wasm.rs `issue_kind`, wasm/copy.rs:81 `named`; other matches have a
  catch-all.

## Deletes
- `nearest_pairs`' T-5186 branch (conns.rs:680-691) and its doc sentence in track-and-service.md 6.1.
- `bundle_pick`'s "none where several are across" (its doc and the one-port-only rule at loose nodes).
- `node_unusable`'s `p.n < 2` test (replaced by `one_sided`) and validate.rs's inline side count.
- `BundlePick`'s shared `edge`/`w`.
- The diagnosis's third file (copying ways onto new pieces) is not built.

## What the player will see
After L1, a loose end where several tracks stop, as after deleting the track that joined them, has no red converging
badge. After L2, laying a quad or a double back onto those loose ends joins each new track to one loose end, in order
across, so the ghost sits on the ends and the built track matches it: no skew, no rails ending in open ground, no X
between two doubles, and each new track runs the way the track it joins runs. If a new track would join tracks running
opposite ways at its two ends, the ghost is refused and the message names the track. A single drawn to such a node
still joins each piece there, as before.

## Edit time
- The list is built from one node's ports per route end (tracks at that node), no whole-world scan, inside no loop
  over stops, pairs or lines; no cache skipped.
- The refusal adds one sketch of the route's batch per preview, only after a several-piece pick (a loose node of 2+
  pieces); every other preview is unchanged. No whole-save work per edit.

## Derived state
None new. The pick lives for one `route_op`. Pairs are stored as now (node conns); ways stay derived by
`derive_bundle_ways` (owner unchanged).

## Production files
- **L1:** sim/src/track/compile.rs#node_unusable#one_sided; sim/src/track/net/validate.rs#check_node_with;
  sim/src/track/wasm/lanes_tests.rs#t6081_a_loose_node_of_several_pieces_shows_no_marker.
- **L2:** sim/src/track/net/conns.rs#bundle_pick#nearest_pairs; sim/src/track/wasm/route.rs#end_target_offs#bundle_ends#route_op;
  sim/src/track/net.rs (Issue); sim/src/track/wasm.rs#issue_kind; sim/src/track/wasm/copy.rs#named;
  sim/src/track/wasm/lane_preview_tests.rs#t6081_quad_rejoins_loose_ends_one_to_one#t6081_a_track_whose_ends_run_opposite_ways_is_refused;
  app/src/game/issues.ts; app/src/i18n/messages/en.json, app/src/i18n/context.json;
  docs/track-rules.md, docs/track-and-service.md, DECISIONS.md.
- **Read only:** wasm/draw.rs (`end_pick`), wasm/flyover.rs, bundle_ways.rs.
- **Overlap with open trees (12-10):** t5861 and t5978 edit net.rs, t5861 edits wasm/copy.rs: one enum variant and
  one match arm, rebase only. No tree edits route.rs, conns.rs, compile.rs, validate.rs, lanes_tests.rs or
  lane_preview_tests.rs. T-6080 L2 edits route.rs's two `push_pieces` calls; either order, rebasing.
- T-6068 (a single onto a quad's outer track) is k = 1 and does not close with this.

## Strings, changelog, ack
- New: `issues.oppositeEnds`: "Track {num} would join two tracks running opposite ways. Reverse one of them first."
- Changelog: L1 one `--fix` item (track area: no converging badge on a loose end); L2 one `--fix` item (track laid
  onto loose ends joins each in order, as the ghost shows).
- L2 changes what track can be laid (the refusal): the orchestrator files an ack for her.

## Done command, fixture, budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (L1 and L2; no `--full`: no route or capacity moves
  on existing track)
- L2 also: `npm run check --prefix trainworld/app`; `agent_cargo.py wasm`, then `node trainworld/checks/boot-smoke.mjs --city nyc`
- `node trainworld/checks/gates.mjs --change fix`
- **Fixtures:** `straight(4, ..)` (wasm/tests/scenes.rs, docs/test-scenes.md) plus player edits; t3164's helpers in
  lanes_tests.rs; t5858's rail helpers in lane_preview_tests.rs. If her shape doesn't come out in 2 tries, stop and
  report the shape needed.
- **Budget:** "Trip figures, sim"; no figure diff (no line's route moves), no benchmarks.

## Estimate
- Similar: T-6074 (one function, +14/-3) 20 min launch to landing; T-5127 (end eases, +133/-108) 79 min; T-5860
  (+154/-118) 71 min; T-5914 (+289/-79) 81 min (launches.jsonl to landings.jsonl).
- **L1:** about +30/-5 with its test: **20 min**. **L2:** about +200/-70 with two tests and one string: **90 min**.
- Builder: Gemini Neon for both (track work; nothing needs vite-node).

## Neon's check, finding by finding (notes/T-6081-check.md section 5)
1. **Unvoted unit across disagreeing laid defaults:** right. It goes to T-6082 (line above); L2 waits for it.
2. **Order and monotonic targets:** right. The list is ordered by the compiled lateral position; targets only when
   the places rise strictly, else the ends ease onto their paired rails.
3. **Check both ends:** right. Both route ends, once after `ramp_tries`, nodes and edges released on refusal.
4. **Push subtracted twice:** right. `bundle_pick` keeps `track_off_at` with its push; `end_target_offs` subtracts once.
5. **L1 guard:** right, in L1 (`p.n >= 2` stays in `check_node_with`); already with T-6085's worker.

VERDICT: simplest
