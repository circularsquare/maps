# T-6416 plan: flat crossings only where tracks really meet

Written 12-13 against master f19815dfe, read only; nothing was built or run in the sim. The Neon check's fixes
(notes/T-6416-check.md section 5) are folded in, checked against master 66f0c5b2b. Paths are under
`trainworld/sim/src/track/` unless they start with `trainworld/`. Sources: notes/T-6416.md, her two screenshots
(artifacts/trainworld/review/her-8800-1213-quad-singles.png, -shape19.png), her save
`artifacts/trainworld/scratch/t6416/fetched/trainsworld-niigata-day-5.save`, DECISIONS Track 12-13 (each track as if
stored separately as a single track), track-rules R1, R4, R9, R10.

**This task is L1 (flat crossings).** Junction marks are a separate task, written at the end of this file under
"Follow-up task (file separately)" for the orchestrator to file on the same line. They share no function, so the
follow-up can be built beside this one, but it lands after (it extends this task's two tests). Each is one worker run.

## What the save shows (read from the file; scripts in the planner's scratchpad, not kept)
- Quad e329 (406-407) to quad e330 (408-409). Between 407 and 408: **e331** (407->408) holds her 1st and 2nd single,
  own offsets +6 and +2, and the 2nd carries a whole-piece profile of -8 m (LTE2), so it is drawn at **-6**. **e332**
  (408->407) holds her 3rd and 4th, drawn at -2 and +2. So the four rails are +6, +2, -2, -6: e331 has the outer
  two, e332 the inner two, and the two centre lines lie 0.2-0.4 m apart and cross. Rail against rail: no hit.
- Island station (Higashinakanoyama 1-chome, node 401 inside double e324): double e326 ends at 400; singles e327
  (+2) and e328 (-2) leave it. Their centre lines cross about 76 m and 260 m out. Whether their **drawn** rails
  meet is not settled from the file (control-point polylines say yes at about 136 m and 216 m; fitted arcs cut
  corners, and her screenshot shows no swap): step 1 settles it.
- Junction (Y) at 407 and 408: the follow-up task's, below.

## Invariant and model

**Invariant:** a crossing between pieces e and f exists only where a drawn rail of e meets a drawn rail of f (as
`rail_polylines` draws them: own offset, stored profile, spread push, linked end) on one level, more than
`SHARED_NODE_CLEAR` from a node they share. One owner: `Network::find_crossings`.

**Model (simplest that holds it):** the centre lines still propose (they give every real crossing its place, so no
real crossing moves or changes count), the rails decide. A centre-line hit is kept only if some rail hit of the
same pair lies nearer to it, along e, than to any other kept centre-line hit of the pair. Both kinds of hit pass the
same two filters first (not within `SHARED_NODE_CLEAR` of a shared node; heights within `LEVEL_H`), through one
helper, so a bridge's rail hit can never keep a same-level centre-line hit elsewhere on the pair. Rail hits are
worked out only for pairs that have a centre-line hit left after those filters, so nothing is added for the many
pairs that never cross. This applies to every kind (`Flat`, `Overlap`, `Bad`): tracks that stay apart cannot clash.

Why nothing simpler: widening `SHARED_NODE_CLEAR` or skipping pairs that share nodes would drop real crossings of
pieces that share a node and cross later; per-track crossing records (one per rail pair) would turn one double x
double crossing into four marks, four prices and eight resources. Why not rails alone: a single branching off the
far track of a double crosses the near rail a few metres out; that conflict is the junction's (its move order), and
a rails-only search would add a second, flat-crossing charge for it. The lie (DECISIONS): rails that cross where
the centre lines don't (two pieces running together, one track drifting across the other) make no crossing.

## Steps
1. **Repro first, about 10 min, on master in the worker's tree.** Write the real-save test (step 6), run it, see it
   fail on the e331/e332 crossing. It also prints, for e327/e328, the closest approach of their drawn rails and any
   point where they meet. Stop rules: if master shows no crossing between the 407-408 pieces, stop and report (the
   loaded save differs from the file read). If e327's and e328's drawn rails meet more than `SHARED_NODE_CLEAR`
   from node 400, that crossing is real: keep it out of the test's asserts and report the point with `Ask Anita:`
   (her shape-19 X would be right and the rails are drawn too close).
2. **drawn.rs owns sampling a rail.** Move `Rail::chainages` and `spaced` (with `SAME_S`) from wasm/polylines.rs and
   `render_chainages` from wasm/stroke.rs (to geom.rs) without change; every caller imports them from there:
   wasm/polylines.rs (`mid_chainages`, `lead_into`, `Rail::sample_into`), wasm/stroke.rs (:842 and its own two
   uses), wasm/draw.rs:684, and wasm/polylines_tests.rs:354-356 (`spaced_keeps_both_ends`, which calls `spaced`
   directly: change its import, no re-export left behind). Add `Network::rail_hits(e, f)`: every point where a drawn
   rail of e meets one of f, as (s on e, s on f, overlap, x, y), from the sampled rails as straight segments, with
   `cross::same_copy`'s wrap shift applied to f. Chainage on e of a hit is read from the sample chainages either side
   (rail chainage is the centre line's, so `height_at` on the piece's profile gives its height). For e == f, each
   unordered rail pair (r1 <= r2) is tested once and the near-diagonal skip `intersect_alignments` uses
   (cross.rs:179, `(s - t).abs() < 1.0`) applies to every rail pair, not only r1 == r2: two tracks of one piece
   meeting at one chainage (tapering to a node) are not a self-crossing.
3. **net/derive.rs `find_crossings`:** the shared-node and level tests (derive.rs:431 and :434-439) become one helper
   that both centre hits and rail hits pass. After it, call `rail_hits` once for the pair (only if a centre hit is
   left), filter the rail hits through the same helper, and keep a centre hit only if it is the nearest kept centre
   hit of at least one kept rail hit. Kind, place and the crossover exemption stay as they are.
4. **net/derive.rs `derive_with`, the crossing refresh:** today it re-tests only `edges` (touched edges and their
   nodes' ends, derive.rs:76-85, :242-262). A station spread edit (`set_station_spread`, stations.rs:1000-1012;
   `leave_station`, stations.rs:118-120) records the pieces it pushes only in `touch.spread_edges`, which the
   refresh skips; once rails decide, a spread edit can make or end a crossing. The refresh set becomes every live
   piece whose drawn rail can change in this derive: `edges`, live `t.spread_edges`, and 1-track pieces whose E16
   linked end reaches a touched piece (`linked_end_offs` reads the wider track's `stored_at`), if not already in
   `edges`. Those extra pieces are not re-fitted: they drop their old crossings and are tested against
   `grid.near` like `fresh`, with the same smaller-id rule for pairs both in the set.
5. **Unit test (default suite)** in wasm/connect_tests.rs, built the player's way from the T-6186 fixture
   (`t6186_two_singles_double_to_quad_make_one_double`): two quads end to end with a gap, four singles drawn across
   it in her order (quad tracks 1, 4, 3, 2 from the left). Must show: no crossing of any kind on the pieces between
   the quads; every single's drawn rail lands on its quad track. Then the same with a real crossing (a double drawn
   across the gap at an angle): exactly one `Flat` crossing at the centre-line place it has on master.
6. **Real-save test** `t6416_her_niigata_parallel_tracks_cross_nothing` in wasm/mend_tests.rs (`#[ignore]`, save
   path from env `T6416_SAVE`, default the fetched path, as `T6118_SAVE` does). Find the pieces by end nodes as
   loaded (print their ids). Must show: no crossing between the two 407-408 pieces; none between the two singles
   from 400 (unless step 1 found their rails meet); every crossing left in her save has a rail hit nearest to it (the
   invariant, checked over the whole save after the fix). It also loads NYC and Tallinn (`city_saves`) and prints
   each save's crossing count and every crossing as `e1 e2 x y`: run on master in step 1 and again at the end, and
   list in the report each crossing that went away (each must be a pair whose drawn rails don't meet; the test
   asserts that for her save only).
7. **Docs:** track-and-service.md 6.2 "found from their geometry" -> found where their tracks' drawn rails meet;
   track-rules.md R10: rule "Two tracks whose drawn rails cross on one level ...", Code `net/derive.rs`
   `find_crossings`, `drawn.rs` `rail_hits`, Check the two new tests; DECISIONS Track: the lie above.

## Readers of `crossings` (from grep; all follow the owner, none changes)
| What | Where | Effect of a false one today |
|---|---|---|
| Train delay | capacity.rs:843-848 `build_crossings`, :1735 (whole), :1989-1990 (incremental) | a crossing resource on both pieces |
| Price, built value | net/costs.rs:91, :172, :204, :235, :287, :323, :380, :421; wasm/money.rs:243; world/history.rs:1515 | a flat crossing's cost |
| X marks | wasm/snapshot.rs:209 `crossings_info`, :215, :224; wasm/kept.rs:1364, :1403-1432 -> app gradeMarks.ts | the X |
| Preview marks | wasm/stroke.rs:957 `trial_crossings` (derive's dirty list) | X while drawing |
| Refusals | net/validate.rs:16, :67 (Overlap, Bad); net/stations.rs:1104, :1167 (`PlatformCrossing`); wasm/stations.rs:596 | a station or edit refused |
| Other | net/spread.rs:1287 `spread_clear` (R72); wasm/service.rs:614, :730; wasm/crossovers.rs:332; wasm/rebuild.rs:1195; world/history.rs:756, :1209; bin/realsave.rs:563; bench.rs:248 | follow |

Same fault, not changed here (planned routes before their tracks exist, centre lines only): wasm/bridges.rs:230
`flat_spans`, wasm/flyover.rs:584, wasm/beside.rs:369 `route_crosses`. A player meets it only where a flat
crossing would be refused (near platforms, on ramps) and a needless flyover is tried; file only if seen.

## Deletes
- Only the moved copies: `Rail::chainages`, `spaced` and `SAME_S` leave wasm/polylines.rs, `render_chainages`
  leaves wasm/stroke.rs. The two inline filters in `find_crossings` give way to the one helper.

## What the player will see
The X between tracks that only run side by side goes: her four singles between two quads, and past her island
station unless their rails really touch. Trains there lose the delay the crossing added, and the track's price and
built value lose the flat crossing's cost. Real crossings keep their marks, places and delays. An edit that was
refused as overlapping track only because two pieces' centre lines overlapped while their tracks stay apart is now
allowed. That last is a rule a player reasons about (what track can be laid): **file an ack** ("tracks that stay
apart are never refused as overlapping, even where their pieces share a centre line"). The two Y marks at the ends
of her four singles stay until the follow-up task. No new player text; changelog item: "Tracks drawn side by side
no longer show a flat crossing between them, or slow trains there" (`--fix`, track area).

## Edit time and derived state
- Rails are sampled only for pairs that already have a centre-line hit near an edit (once per such pair at load); no
  whole-world scan, no loop over stops, pairs or lines. `Network::rail` reads the cached spread index, which is
  dropped at derive start whenever `t.spread_edges` is non-empty or a touched piece is a spread piece
  (derive.rs:87-93), so the extra refresh pieces of step 4 read fresh pushes. Step 4 adds a `grid.near` pass for the
  spread-pushed pieces of a station edit: a handful. The real-save test prints NYC's load seconds (as `t5414`
  does): compare with master's from step 1.
- Derived state: none new; crossings are derived on every compile as now. Step 4 closes the one way they could go
  stale once spread pushes count.

## Production files (for --files)
- trainworld/sim/src/track/net/derive.rs#find_crossings#derive_with (helper for the two filters, new)
- trainworld/sim/src/track/drawn.rs#rail_hits#Rail::chainages#spaced
- trainworld/sim/src/track/geom.rs#render_chainages
- trainworld/sim/src/track/wasm/polylines.rs#Rail::chainages#spaced (moved out; imports)
- trainworld/sim/src/track/wasm/stroke.rs#render_chainages (moved out; imports)
- trainworld/sim/src/track/wasm/draw.rs (import only)
- trainworld/sim/src/track/wasm/polylines_tests.rs (import only)
- trainworld/sim/src/track/wasm/connect_tests.rs#t6416_four_singles_between_quads_cross_nothing (new)
- trainworld/sim/src/track/wasm/mend_tests.rs#t6416_her_niigata_parallel_tracks_cross_nothing (new)
- trainworld/docs/track-and-service.md, trainworld/docs/track-rules.md, trainworld/DECISIONS.md

## Done command, budget, overlap, estimate
- `agent_cargo.py test --full` (crossings move capacity figures); `agent_cargo.py test
  t6416_her_niigata_parallel_tracks_cross_nothing -- --ignored --nocapture`; `node trainworld/checks/gates.mjs --change fix`.
- Budget "Trip figures, sim": no benchmarks in the tree; the orchestrator's NYC figure diff at landing (no change
  expected unless step 6 lists NYC crossings that went away). Fixtures: the T-6186 scene and her save.
- Overlap: T-6405 edits wasm/polylines.rs `sample_mid`, `Rail::sample_into` and `LINE_PT_STRIDE`, beside the
  `Rail::chainages` this task moves out: either order, the later one rebases a few lines. No other open plan
  touches `find_crossings` or `derive_with`'s crossing refresh.
- Builder Gemini Neon. Similar: T-6186 about 100 min launch to landing (+378/-92), T-6150 about 140 (+237/-181),
  T-6394 71 (+119/-71). **75-90 min** (step 1 included; the refresh set and the shared filter add about 5).

VERDICT: simplest
edit time ok
derived state: none
visible: no X between tracks that only run side by side, nor its delay and cost; overlap refusals of tracks that stay apart go (ack)
gaps: rails crossing where centre lines don't make no crossing (DECISIONS lie); planned-route centre-line tests (flat_spans, flyover, route_crosses) unchanged; e327/e328 settled by step 1

---

# Follow-up task (file separately): a junction reads where its tracks are drawn

For the orchestrator to file on line track-rework. Title: "Parallel tracks show false junction marks". Context: her
12-13 save (niigata-day-5) shows two Y marks at the ends of four singles running between two quads; T-6416 removed
the flat crossing there. Cause, by hand from `compile_node`: e331 and e332 rank tied (same far node), so they sit as
two blocks 8 m apart and their ends are placed at `tr.off` (+6/+2; the -8 m profile is not read); the quad's moves
then swap order across the node and `junction_crosses` fires. Goal: junction marks, and their train delays, appear
only where tracks really cross at a node. Notes: this section.

**Invariant:** two moves through a node cross only if their tracks' drawn order swaps across it. One owner:
`compile_node`'s `TrackEnd::pos`, which every junction reader takes.

**Model:** each track end lies at its piece end's place plus its drawn offset at the node (`Network::track_end_offs`:
own offset, stored profile and E16 linked end; no station push), not `tr.off`. Piece ends on one side that run
together share one place, so their tracks interleave by where they are drawn: two ends run together when their rank
laterals (`derive_node`'s `lat`, read at min(len, `RANK_D`)) differ by less than half a track pitch
(`TRACK_PITCH_M / 2`, 2 m). Not `MEET_M`: that is 1 mm (ends.rs:24), and e331/e332's centre lines lie 0.2-0.4 m
apart, so on pieces longer than `RANK_D` they would not tie (Neon's L2 note). Pieces drawn side by side as their
own tracks sit at least a pitch (4 m) apart and stay untied. Ends at one place whose drawn offsets are equal keep
rank order. Others stay side by side in rank order with `END_GAP_M`, so a branch (two rails that meet at the node)
is still ordered by where each goes. This folds in T-3969's tie rule (parted singles ordered by the track they link
to: their drawn offset at the node is that track's) and T-4727's "own offset counted once" for crossover singles
(`onto` ends take their target's place). Piece width for the side-by-side gap uses the same drawn offsets.

Steps: (1) repro on master, about 10 min: extend T-6416's real-save test with `junction_crosses` at nodes 407 and
408 and print `node_move_places`, each end's pos and drawn offset, and the two pieces' rank laterals; it must fail
(stop and report if it doesn't). (2) derive.rs: `derive_node`'s lateral read becomes `rank_lat` (one helper) so
`compile_node` can find ties. (3) compile.rs `compile_node` and `piece_width` as above. (4) Tests: T-6416's unit
fixture also asserts `junction_crosses` false at both nodes; the real-save test asserts it at 407 and 408;
conns_tests.rs:525-526 (T-3969) and the junction tests in flyover_tests, lanes_tests, lane_preview_tests stay green
unchanged. (5) Docs: track-and-service.md 6.2 "their lanes' positions" -> where their tracks are drawn at the node;
a track-rules row under "Branches, crossings and levels" naming `compile_node` and `junction_crosses`.

Readers of `TrackEnd::pos`, from grep. Order across the node (junction marks and delay): capacity.rs:426-433
`junction_crosses` -> wasm/snapshot.rs:905-909 (Y flags), wasm/draw.rs:172 (preview), wasm/flip.rs:27, :41,
wasm/flyover.rs:747, bin/lanes_parity.rs:235; capacity.rs:754-756, :769-771 `build_nodes` via derived.rs:454
`d_move_at` -> compile.rs:1106-1107 (junction resources); capacity.rs:1234 `conflict_nodes` -> snapshot.rs:189;
net/stations.rs:1687-1699 (platform walk `Meets::Junction`); compile.rs:1113-1121. Numeric, within a port or for
pairing: compile.rs:597 (straightest move first), net/conns.rs:129, :835, :1154-1205 (`nearest_pairs` when track is
drawn), net/derive.rs:534 (nodes info), wasm/flyover.rs:495, wasm/oneway.rs:425, wasm/rebuild.rs:702,
wasm/route.rs:1979. Only ends on eased or linked tracks, and tied pieces, get new values.

Deletes: the T-3969 block in `compile_node` (`shared_other` and its sort by `linked_target`; `linked_target` stays for
`linked_onto`); the `onto` offset arithmetic (T-4727 "counted once").

What the player will see: the two Y marks at the ends of her four singles go, and trains there lose the junction's
delay. Real junctions keep their marks and delays. No new player text; changelog: "Tracks drawn side by side no longer
show a junction mark where they meet other track" (`--fix`, track area).

Edit time and derived state: one `Rail` per track end of each compiled node, only at nodes already compiled; no new
scan. Derived state: none new; node track ends are derived on every compile as now.

Production files:
- trainworld/sim/src/track/compile.rs#compile_node#piece_width
- trainworld/sim/src/track/net/derive.rs#derive_node#rank_lat
- trainworld/sim/src/track/wasm/connect_tests.rs#t6416_four_singles_between_quads_cross_nothing
- trainworld/sim/src/track/wasm/mend_tests.rs#t6416_her_niigata_parallel_tracks_cross_nothing
- trainworld/docs/track-and-service.md, trainworld/docs/track-rules.md

Done: `agent_cargo.py test --full`; the real-save test with `--ignored --nocapture`; `gates.mjs --change fix`. Budget
"Trip figures, sim". Lands after T-6416 (it extends T-6416's two tests). Builder Gemini Neon. **55-70 min.**

VERDICT: simplest
