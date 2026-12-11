# T-6111 plan: ghost crossing links (grey X marks) on lines 4, 2 and 17

## Design round 3: platforms kept (12-11)
Wins over round 2 where they differ. Read on master 4eb978108 and the tree's diff (worker report r-db8b47a9). No code run.

**1. t4772's Line 2 stop is automatic, so the cheapest is right and the test encodes the old hidden switch.** Line 2 is
made by `set_line_with_trains(l, [w, s, e], ..)` (trackflip_tests.rs `line`), which writes `Pin::Auto` stops
(lines.rs:1478: `Pinned` only on an exact line); nothing in the test clicks a platform. Its "takes the other platform"
was the 1.5 s lean toward the platform fewest lines use (track-rules.md, "What the player set stays"), which only
splits platforms about equally quick. With track for track at X, k2 is reached from W only through new crossovers, and
D1 lays one only where it saves more than 20 s; a 1.5 s lean can't buy one. So Line 2 on k1 is the rule's answer.

**2. No production change.** The one owner already does the set case: a clicked platform is `Pin::Pinned`
(`wasm/platforms.rs#plan_click` -> `pin_with_twin`), and `commit_line_in` lays the crossovers it needs (t6030's
`platform_stop` now lays one). In T-6111, rewrite t4772's middle (comment: "T-6111: k2 needs crossovers; an Auto stop
doesn't buy them, a clicked platform does"): Line 2 runs at `(s, 0, k1)`; then `platform_stop(l2, s, 0, k2)` with
auto crossovers on (accept `crossover_offer_info` if one shows, as t6030 does) -> Line 2 runs at k2 and a crossover was
laid; then the existing tail (Line 1 adds t, still k1; Line 2 untouched). Capture k2 before the way flip. If that
click is refused or Line 2 doesn't run, stop and report: a set stop kept at any cost is rule 1, and T-6111 removed
the only way there, so the fix would be T-6111's (owner `platforms.rs#commit_line_in`).

**3. Judging the other six.** For each, find on master whether the line's path changes rank between two same-count
2+ pieces at a node with no crossover (the move `off_track_pairs` now forbids).
- Yes, and the test claims something else: reach the same state with real crossovers (`construct_all` after an
  auto-laid one, or a drawn crossover), keep every claim, one comment "T-6111: no track change without a crossover".
  Expected: t5121_s4 (diamond marks; the pinned ways were only fixture), t4897 and t5665 (construct the laid
  crossover, then `line_constructed`), t6030 (R48 pins; the turn at M needs a turn offer on track: lay what it needs
  in the fixture, or don't make the loop's doubles two-way if the turn doesn't need it).
- Yes, and the asserted value was the hidden switch's effect: update the value with that reason. Expected:
  stop_tiers' C going tier 1 -> 2 only if no other assert still covers "a branch past an end is tier 1"; else move
  the branch onto the line's own track so the claim keeps.
- Anything else (a player act refused where crossovers fit, an I1-I6 break, a rail moving): stop and report.
  t6013 is this kind: I3, piece 4's rail moved 27.2 cm in the preview of a crossover the router now lays at a branch
  (R3, R36). If the move comes from T-6111's own `crossings.rs#segment_ops` end-id clear or `loops.rs` change, fix it
  there; else report the trace and the orchestrator files it as its own task (owner: crossover laying in
  `crossovers.rs`), with t6013 ignored naming that task, since the hidden switch was only masking it.

**4. Loose-node fixture:** draw the middle double from `free(2100.0, 0.0)`, inside the 2000-2500 m gap that deleting
quad_ext leaves; the tree already has it, and rerun 4's 11 failures don't include this test.

**5. Estimate:** about 80 min from the tree: t4772 10, the five 25, t6013's trace 15, wasm + typecheck + i18n + gates
+ full suite 30. If t6013's move is in T-6111's diff, about 30 more.

VERDICT: simplest. The rules already settle it (Auto stop -> cheapest; set platform -> crossovers), and the code does
both; only tests that leaned on hidden switches change, and one masked rail move is reported, not patched here.

## Design round 2 (12-11, after the Code-written review)
Wins over the steps below where they differ. Lines are master's unless marked (tree).

**1. One predicate, checked where every write lands.** A ranking by place across the whole side (the review's fix) fails
too: the T-6081 window pairs a drawn double with A's inner and B's inner track (side ranks 1, 2 against 0, 1), and at a
double junction M1's meetings with M2 and the branch cross in side order. What every good shape keeps and the X breaks:
- **Invariant (R13, R9):** between two pieces of the same count (2+) on opposite sides of a node, the tracks that meet do
  so one to one and in order: no track meets two of the other's, and no two meetings cross (order within each port, as
  `EndAt.pos`). Auto's rank to rank keeps it; so do the T-6081 window and a double junction.
- **Owner:** `net/conns.rs` new `Network::off_track_pairs(n)`: for each such piece pair whose meetings
  (`connector(.., true)`: stored pairs, else Auto) break it, its stored pairs between unequal ranks. It replaces the
  tree's `is_same_count_cross` test in `drop_cross_pairs` (which cuts the window's pairs: finding 1).
- **Every write is checked, not routed:** about 20 sites write pairs (`Op::Conns`: crossovers.rs:835/1199/1806,
  flyover.rs:304/318, links.rs:1167, rebuild.rs:766/835/1643, route.rs:1063/1942/2071/2235/2305/2390/2478/2583,
  loops.rs:383, oneway.rs:427, copy.rs:322), all applied at world/ops.rs:614. New **I6** in `invariants.rs`
  `EditProbe::after` (:421) runs `off_track_pairs` at the end nodes of the pieces an edit touched, noted like I3, so
  every edit test and 8800 catch a writer's slip in the session.
- **Writers that choose pairs between same-count pieces, and how each meets it:** `auto_rank`/`connector` (conns.rs:160,
  :181; tree's 3+ port rank rule) for compile.rs:625, `convert_node` conns.rs:213, `way_conns` oneway.rs:354,
  `loop_link_ops` loops.rs:328, `bundle_pick` :335, partner lookups :621/:656/:672, route.rs:1580, `through`
  bundle_ways.rs:39. The drawing tool `nearest_pairs` (conns.rs:741, from `pair_route_ends` route.rs:2022): same count
  read from the port's piece (loose ends counted, taking no pair), drawn i-th to the port's i-th by pos (finding 3).
  The T-6081 pick (`bundle_pick` window conns.rs:268-325, stored route.rs:2185-2195, :2235): drawn[i] to picked[i],
  already in order, no change. `wire_crossover_end` (crossovers.rs:111): straight pairs. Old bytes come only through
  decode (`set_conns` decode.rs:1753, :1818) and paste (copy.rs:319-323): the gated drop below.

**2. Load step, gated.** `decode_at` sets `net.conns_old = level < save::TRACK_FOR_TRACK_LEVEL` (decode.rs:77, beside
`faces_old`; `save-levels/T-6111.level`; the constant a fixed literal, as `OLD_CYCLES`). `drop_cross_pairs` takes the
flag (`std::mem::take`, as `faces_onto_pieces`) and drops `off_track_pairs` at every node. Called from `TrackApi::load`
right after `TrackWorld::loaded` (saves.rs:122; ports derived), and from `paste` after `src.derive` (copy.rs:161). A save
or clip this build wrote is never touched. Lines: those passing `check_line` before the drop and failing after it go to
the old-cycles mend as extra lines (`mend_old_cycles` mend.rs:60 takes them beside its own): `mend_cycles` lays the
crossovers the router picks (D1, built like their hosts, free, off the undo, as old cycles were), keeps a line only if
it then passes, else rolls it back and it stops (`mend.stopped`). **It lays crossovers** because line 2 changed track
with none at 3-4 nodes: `on_track` routes on existing track only and would leave it broken (finding 4), and her rule is
crossovers from the router; the mend is the one load path that already does that. New `load_stopped_links()` lists the
stopped ones (`load_stopped` keeps NoWayBack only) for a load notice. `reroute_against_ways` goes back to master
(finding 5). Pasted lines need nothing: paste is an edit (R33).

**3. Keep / take out (tree t6111).** Keep: `auto_rank`/`connector` 3+ rule, `port_ranks`, `order_by_pos`,
`nearest_pairs`' `pair_by_pos` (count test fixed), `through`'s rank scan gone (now safe: I6 plus the drop), the doc
edits, the trackflip, conns_tests and t4772 changes. Take out: `drop_cross_pairs`' `is_same_count_cross` test, the drop
in `world/load.rs` `reload_with` and `TrackWorld::dropped_cross_nodes` (world.rs), the widened `reroute_against_ways`.

**4. Tests.** (a) Her save moves beside `T-007-real-nyc.save` (`trainworld/T-6111-helsinki-day105.save`, test-scenes
row, finding 7); the test runs unignored if one load takes under about 20 s in the normal suite, else stays ignored and
the report says so. It asserts: 449 drops at least one pair; each dropped pair was in the decoded save's
`off_track_pairs`; no same-count lead; lines named 2, 4 and 17 not broken; `load_stopped_links` empty (else stop and
report the printout); no I1/I2/I5 break; its own save reloaded drops nothing. (b) T-6081 shape with two side-by-side
doubles (`t6081_loose_quad_setup`'s scene, doubles for the quad): a double drawn into the middle window, saved, loaded at
this level and with `set_load_level(TRACK_FOR_TRACK_LEVEL - 1)`: `conns_at(far)` unchanged, no I6. (c) Old clip:
trackflip `scene()`, the full X stored at X with `net.set_conns` (an old build's pairs, not an edit), clipped, pasted at
the old level: rank pairs only, no I6. (d) t5531 NYC and Tallinn, t6098 Bastioni: 0 breaks, nothing stopped.

**5. Production files.** `trainworld/sim/src/track/net/conns.rs#off_track_pairs#drop_cross_pairs#nearest_pairs`,
`save/decode.rs#decode_at`, `net.rs` + `net/store.rs` (`conns_old`), `save.rs#TRACK_FOR_TRACK_LEVEL` +
`trainworld/sim/save-levels/T-6111.level`, `wasm/saves.rs#load#reroute_against_ways#load_stopped_links`,
`wasm/mend.rs#mend_old_cycles`, `wasm/copy.rs#paste`, `invariants.rs#after`, `world.rs` + `world/load.rs#reload_with`
(revert), `trainworld/app/src/workers/clockMain.ts`, `app/src/ui/ToolNotes.tsx`, `app/src/i18n/messages/en.json` +
`context.json`. **Estimate:** about 110 min from its tree (55 code, 20 tests, 35 runs). If I6 fires in an existing test,
it stops at the first and reports: about 45 more.

**6. What the player will see (adds to the plan's).** On an old save, a line that used a hidden link gets the
crossovers it needs laid as it loads, free and built; one that can't stops and is named in a notice after loading.
Draft string (new key `toolNotes.linkLoadNotice`): "Some lines changed track where no crossover was built. The game
couldn't add one, so they stopped running. Add a crossover to fix." Pairs drawn at a loose node keep after a reload,
and an old copied clip pastes without hidden links.

VERDICT: simplest. One predicate in conns.rs, one check (I6) at the point every write lands, and a level-gated drop
shared by load and paste whose broken lines go through the existing old-cycles mend; no second ranking.

**Call before build (12-10, orchestrator 20, from notes/T-6111-check2.md item 5):** step 2's `drop_cross_pairs` runs
after node ports are derived, never between `decode_at` and `TrackWorld::loaded`: on every save at body level 8 or
more, ports keep `side = 0` until `derive_node` runs inside `TrackWorld::loaded` -> `reload_with`. Call it from the
load path after derive (beside the other load steps in `reload_with`), and add one assert to the real-save test that
her copy drops at least one pair at node 449 and cuts no through track. This wins over step 2's placement below.

**Neon check folded (notes/T-6111-check.md, PASS WITH FIXES):** all four gaps were checked on master and her save,
and all four hold: step 2 ranks directly (not via `connector`, which would cut every crossover node's through
tracks), `nearest_pairs` is step 1b, step 5 deletes only the rank scan, and track-and-service.md and two doc
comments are in step 7.

Written against master b3ed93199, read only. Paths are under `trainworld/sim/src/track/` unless they start with
`trainworld/`. Her save was read with a scratch copy of readsave.py and loaded into the track model in Node (her
build's WASM from .tw-snap; the 16:42 12-10 build, before T-6098) to list `leads_at` (`track_rows`). No game run.

## What her save shows (corrects the brief's read)
- **The crossovers are fine.** All 91 crossover singles on her save are `Join::Link` at both ends, each end paired
  with exactly one track. None is joined "to both tracks".
- **The X is a pair of leads between the two tracks of a double that carries on as a double**, at nodes where a
  third piece also meets (a crossover end or a branch single). Each is `leads_at`'s second branch (multi-track to
  multi-track, "an old save's junction"), e.g. node 449: from piece 331 along 332, -2 m to +2 m and +2 m to -2 m.
  On lines 2, 4 and 17: nodes 300, 303, 402, 449, 450, 451, 454, 458, 460, 494, 503, 505. Also 817 and 821 (lines
  37 and 39).
- **They draw real stored moves.** Node 449's pairs went from `331.0-332.0, 331.1-332.1` on day 97 (bastioni save) to
  all four `331.i-332.j` on day 105. 402, 450, 451, 454, 458, 460, 494, 505 the same. 300 and 303 hold no pairs
  (Auto), and compile every end across. In both cases the corridor's track 0 is now two-way and set (`w3s`; day 97:
  `w2`), so ways no longer hide the cross moves.
- **Trains take them.** Line 2 changes track without a crossover at 450 (59 slot 1 to 332 slot 0), 454, 303 and
  300, line 17 at the first three (pieces running the same way, slot changes). A hidden crossover at each such node.
- **How it got there.** A track made two-way along a corridor (D5's exact-stop flip, `platforms.rs`
  `flex_way_ops_for`, or Reverse, `oneway.rs` `set_tracks_way`) calls `oneway.rs` `way_conns`. That pairs the changed
  track with every end `Auto` connects across (T-4949, on purpose: "so lines keep running as at old saves'
  junctions"). `net/conns.rs` `auto_rank` ranks track for track only at a node of exactly two ports. Where a
  crossover or branch single makes a third port, `Auto` connects every end across, so the double gets a full X.
- **Not T-6098.** T-6098 changed only `leads_at`'s single-track branch. The X comes from the multi-track branch,
  unchanged since before it. The 16:42 build (before T-6098) draws the same X at nodes 817 and 821 on the day-97
  save. Its new leads on her save are one each at 404, 408, 417, 419 (passing-loop ends) and four at 623 (line 18).
  Putting T-6098's gate back would not remove one X, and hiding leads would break R9 while trains still take them.
  So the fix is in the stored joins and the rule that writes them. T-6098 stays.

## Simplest model and invariant
- **Invariant (R13, R9):** at any node, two pieces with the same count of 2 or more tracks on opposite sides meet
  track for track (rank to rank across the node, as `auto_rank` does at a plain joint), whatever else meets there.
  A train changes track only on a crossover single. So no stored pair and no compiled move joins different ranks
  of two such pieces, and `leads_at` never draws a lead from one along the other.
- **Store once:** the rule lives in `auto_rank`'s ranking. What writes or reads `Auto`'s connections goes through
  `connector`: the compile (no ids), `convert_node`, `way_conns`, `loop_link_ops`, which follow without their own
  change. The one writer that pairs on its own, the drawing tool's `nearest_pairs`, takes the same rank rule (step
  1b). Old saves' stored cross pairs are dropped once on load by the same ranking (step 2).
- **Why nothing simpler works:** drawing the leads differently leaves the hidden crossovers that trains use. Fixing
  only `way_conns` leaves 300 and 303 (Auto, no pairs), and old saves' pairs that `convert_node` wrote. Narrowing to
  "the one same-count piece across" leaves double junctions (503, 516) cross-paired, and needs geometry.
- **Cost:** this reverses T-4949 and the A A part of T-4772. A reversed or two-way track is no longer fed at a
  branch by both tracks across. A line reaches it through crossovers, which the proposer lays (D1) when its cycle
  needs them. That is a rule a player reasons about (how lines route): the orchestrator files an ack.

## Steps
1. **`net/conns.rs` `auto_rank` / `connector`:** keep the two-port rule as it is. Add: at a node of 3+ ports, the
   ends of any two pieces on opposite sides with the same track count (2 or more) connect only rank to rank (order
   by `pos` within each port). Ends of other pieces (singles, different counts) connect as now: every end across,
   joins and ways deciding, explicit pairs first. Reword the doc of `auto_rank` and the module doc. The ranking
   (all of a port's track ends by `pos`, loose and linked included, as the two-port rule does when counts match) is
   one helper that steps 1b and 2 also use.
1b. **`net/conns.rs` `nearest_pairs`** (the drawing tool, called from `wasm/route.rs` `pair_route_ends`): today a
   drawn double pairs each track with the nearest track across *each way*, so a double drawn onto a double at a 3+
   port node (a branch, a crossover node) stores all four pairs. Where the drawn ends on a side and a port group
   across have the same count of 2 or more, pair them 1 to 1 in `pos` order (as its T-5186 branch already does for
   merges). Different counts keep today's rule (`draw.rs` `bundle_ends` relies on it: its comment at the
   `nearest_pairs` call).
2. **Load step, `net/conns.rs` (new `Network` fn, e.g. `drop_cross_pairs`):** for each node with pairs, drop a
   pair between ends of two same-count (2+) pieces on opposite sides whose ranks differ, read with step 1's ranking
   directly. **Not through `connector(.., false)`:** it returns false for any linked end, and every crossover node
   laid by `crossovers.rs` `wire_crossover_end` has `Join::Link` on all host slots (her save: node 516's
   `512.0-419.0`, node 707's `596.0-597.0`), so that filter would cut every through track at every crossover. It
   returns the nodes it changed. It is called in `wasm/saves.rs` `load` after `decode_at` and before `TrackWorld::loaded` (node ports are
   built by then; `fold_links` reads them). It runs on every load and does nothing on a save written after this
   landing. No save level.
3. **Lines on dropped moves, `wasm/saves.rs` `reroute_against_ways`:** its test widens from "an entry runs against
   its way" to "or its route check fails (`check_line`) and its path or return passes a node step 2 changed or one
   with no pairs and 3+ ports". Same handling: `on_track`, else left broken (as now).
4. **Stop rule (real saves):** add an ignored test in `wasm/mend_tests.rs` (`t6111_her_day105_crossover_nodes`, path
   from env `T6111_SAVE`, as `T6098_BASTIONI`). It loads her save, then prints the pairs dropped per node, the lines
   rerouted (old and new path pieces at 300, 303, 450, 454), and the lines left broken. It asserts no `Lead` whose
   piece and single both have the same count of 2+, and no new I1/I5 break (`load_breaks`). Run it and
   `t5531_real_saves_hold_invariants` (NYC, Tallinn). **Stop and report the printout** if any line ends broken that
   ran before, on any of the three saves. Lines 2 and 17 not reaching their stops on track then goes to her.
5. **Delete the second copy of the ranking:** in `bundle_ways.rs` `through`, the `rank` scan (counting ends below
   `x` in its port and finding the same count on the other) goes: the one same-count port across now holds at most
   one end `x` connects to, so take that one. The same-count `ports` filter stays: a 4-track piece meeting a 4-track
   and a 3-track branch across still connects to several taking tracks.
6. **Tests that change on purpose** (stated here, so not an unexpected failure):
   - `wasm/trackflip_tests.rs` `t4949_a_track_reversed_past_a_junction_pairs_with_every_track_across`: renamed for
     T-6111. At X (a double, a double and the bypass single) the reversed track pairs with its own rank across
     only. No compiled move joins different ranks of W-X and X-M. `leads_at` at X returns no lead along W-X or X-M.
     Undo still gives back every byte.
   - `t4772_lines_keep_their_platforms_at_an_aa_station`: the scene turns auto crossovers on for this test, as the
     game has them. Line 2 still takes the other platform, now through crossovers the router lays. If it can't,
     stop and report.
   - `wasm/conns_tests.rs` `t4913_a_double_from_a_crossover_node_skips_its_single` (a double drawn onto the half
     at a crossover node: step 1b's shape) gains one assert: each drawn track pairs with exactly one track of the
     half, and none with a different rank.
   - Any other failing test: stop at the first, and report the test, what it expected and got (CLAUDE.md).
7. **Docs:** `trainworld/docs/track-rules.md` R13: "A crossover is an ordinary single track joining two tracks,
   laid by the player wherever it fits; pieces of the same track count meet track for track, so it is the only way
   from one of their tracks to another." Code: add `net/conns.rs` `auto_rank`. Check: the renamed t4949 test and
   the real-save test. `ends.rs` `leads_at` doc, second bullet: "pieces of different counts". `DECISIONS.md` track
   area: T-6111 reverses T-4949's feed at junctions and T-4913's both-ways pairing for same-count pieces (line 98
   is reworded). `trainworld/docs/track-and-service.md`: the T-4949 sentence ("paired at the junctions its ends
   reach with every end across ... fed as at an old save's junction") becomes the rank rule; the plain-joint
   paragraph's "No track change appears there without a crossover" covers any node; the drawing paragraph says a
   drawn piece meets a same-count piece track for track. Doc comments of `wasm/oneway.rs` `way_conns` (its Bundles
   bullet) and `nearest_pairs`. `trainworld/docs/test-scenes.md` "Her saves": a new row (below).

## Readers (grep, master b3ed93199)
| Thing | Readers | Owner |
|---|---|---|
| `auto_rank` | net/conns.rs:172 (`connector`) | net/conns.rs |
| `connector` | compile.rs:625 `compile_node`; net/conns.rs:203 `convert_node`, :265 `bundle_pick`, :544 `home_mate`, :579 `has_track_partner`, :595 `track_partner_inner`; bundle_ways.rs:39 `node_at`; loops.rs:328 `loop_link_ops`; wasm/oneway.rs:410 `way_conns`; wasm/route.rs:1580 `carry_pick_across` | net/conns.rs |
| node pairs (`node_conns`) | written by `set_conns` (net/conns.rs:98), `fold_links` (save/decode.rs:1792), `wire_crossover_end` (wasm/crossovers.rs:111, straight pairs, Link on all slots); the load step is a new writer | net/conns.rs |
| `nearest_pairs` | wasm/route.rs:2020 (`pair_route_ends`); comment at wasm/draw.rs:969 | net/conns.rs |
| `reroute_against_ways` | wasm/saves.rs:137 (`load`) | wasm/saves.rs |
| `through` rank scan | bundle_ways.rs:62-63 (`through`, its only use) | bundle_ways.rs |

Every `connector` reader gets rank-to-rank at 3+ port nodes for same-count pieces. `bundle_pick`, `home_mate` and
the partner lookups ask "which track across carries on", which this answers more exactly. `way_conns` and
`convert_node` store fewer pairs.

## Deletes
- `bundle_ways.rs` `through`: its rank scan (step 5); the same-count port filter stays.
- Nothing in `leads_at`: its multi-track branch still draws moves between pieces of different counts (quad to
  triple at her nodes 692, 693, 968).

## What the player will see
The grey X marks go from lines 2, 4 and 17 (and lines 37 and 39) on load. Lines 2 and 17 no longer jump between
the two tracks of the double at the three or four places where no crossover is built. On load they are routed again on the track
that is there: through the real crossovers near Bastioni, or on the other platform. Step 4 shows which, and stops if
either can't run. Making a track two-way or reversing it no longer joins it to the other track at crossovers and
branches, and a double drawn onto a double there joins it track for track. A line that needs to reach the other
track gets crossovers from the router, as anywhere else. Changelog draft (area
track, `--fix`, note "fixes hidden switches since T-4949"): "Changing a track's direction no longer links the two
tracks of a double where a crossover or branch meets it, and the grey X marks there are gone". No other player
text.

## Edit time
`auto_rank` counts tracks per port at the node it is asked about, which `compile_node` and `connector` already
walk: no new scan. The load step reads each node's own pairs once per load. The reroute test runs per line on load
only. Nothing per edit or per preview.

## Derived state
None new. Pairs stay stored once. The load step rewrites them by the one rule, and writers obey it after.

## Production files
- trainworld/sim/src/track/net/conns.rs#auto_rank#connector#nearest_pairs#drop_cross_pairs
- trainworld/sim/src/track/wasm/oneway.rs#way_conns (doc only)
- trainworld/sim/src/track/wasm/saves.rs#load#reroute_against_ways
- trainworld/sim/src/track/bundle_ways.rs#through
- trainworld/sim/src/track/ends.rs#leads_at (doc only)
- trainworld/sim/src/track/wasm/trackflip_tests.rs#t4949_a_track_reversed_past_a_junction_pairs_with_every_track_across#t4772_lines_keep_their_platforms_at_an_aa_station
- trainworld/sim/src/track/wasm/mend_tests.rs#t6111_her_day105_crossover_nodes
- trainworld/sim/src/track/wasm/conns_tests.rs#t4913_a_double_from_a_crossover_node_skips_its_single
- trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md, trainworld/docs/test-scenes.md,
  trainworld/DECISIONS.md

## Done command and tests
- Fixture: her save, copied by the orchestrator to `artifacts/trainworld/scratch/t6111/fetched/her-helsinki-day-105.save`
  (+ `diagnostics-18.json`). test-scenes row: "X marks: doubles on lines 2, 4, 17 cross-paired at crossover and
  branch nodes after a track was made two-way; lines 2 and 17 change track there". Unit scene: trackflip_tests
  `scene()` (doubles W-X-M-Y-E, single bypass X-Y), the same shape as node 449.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6111_her_day105_crossover_nodes -- --ignored --nocapture`
  (step 4's printout in notes/T-6111.md)
- `agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture` and
  `t6098_bastioni_last_stop_round_trips` (stay at 0 breaks)
- `agent_cargo.py test --full` (routes move: her 12-08 budget row "Trip figures, sim")
- `node trainworld/checks/gates.mjs --change fix`. The orchestrator runs the NYC figure diff at landing.

## Estimate and builder
About 100 min: about 50 for steps 1-3 and 5, the rest for the real-save runs, the two tests and the full suite.
Similar: T-5880's invariant fix 68 min, T-6098's plan 70 (notes/agent-tokens.jsonl). If step 4 stops: about 45.
If more than t4949 and t4772 fail, it stops at the first. Builder: Gemini Neon (track work).

## Also seen (not this task)
Node 623 (line 18): linked singles 529 and 531 and double 528 each pair with both tracks of double 780 (8 pairs; on
day 97 a quad stood there and each paired once). T-6098 now draws four crossing leads there. Rule 1 drops 528's
cross pairs. A linked end paired with two tracks is a different fault (a link means one track). Worth a task only if
she sees it on line 18; the orchestrator can ask.

VERDICT: simplest. One rule in `auto_rank` that every writer already reads, a load step by the same rule, and one
deleted copy. The cost is reversing T-4949's hidden feed, which goes to her as an ack.
