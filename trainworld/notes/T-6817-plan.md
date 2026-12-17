# T-6817 plan: a double drawn onto single track where a branch meets joins both tracks

**Call made mid-build, 12-17 10:21 (orchestrator, to t6817):** The fixture's endpoint order is your own test setup: fix it (ask piece_between in stored order, or look the piece up the way the test helpers do) and keep going; that needs no review. Then run the four shapes (at most 2 runs). If all four pass, the bug doesn't reproduce on master: stop and report Fate: done with what the player's save would need to show. For the gate: R66 holds 5 names; replace the weakest one with your test and say which. Ask before changing any other test's expected result.

Written 12-17 against master 094a7fb09, read only. Paths are under `trainworld/sim/src/track/` unless they start
otherwise. Nothing here was run. The player's report: artifacts/trainworld/review/discord-controls-2026-12-17.md
(complaint 2); their build was the beta 0.5.0.3 (release branch ea259a95e, cut from 9a1e5d8fc on 12-15).

Goals: nothing here adds a refusal, a rollback or an undone edit, and no Track goal gets less true (T2: the joins
are the drawn double's own; T5: the double ends on the track clicked).

## The player's shape, as the code sees it
Single S from L to R. A branch C drawn off S at J cuts S into A (west) and B (east); C leaves J westward, on A's
side (her picture: the curve meets the line heading east). A is deleted, so J holds C (west) and B (east), joined
to each other. A double D is drawn from the west up to J: J then holds C and D on one side, B alone on the other.
The line from L (on D) to 227th St (on B) was refused with the "one-way track" tier (stopMarkers.ts hover tier 11:
track joins it, ways block it), which is what one D track joined to B gives.

## Cause: what reading master finds
I followed every writer of the joins at J for this shape and each one joins both tracks on master:
- `wasm/route.rs` `pair_route_ends` (no track named at J): `net/conns.rs` `nearest_pairs` pairs each drawn track
  with a lone single across "if it carries a train either way", so D1-B and D2-B. `keep_on_track` keeps both:
  `pair_window(D, B)` is a taper, because no piece with D's track count meets on B's side (C is a single, on D's side).
- `wasm/route.rs` `bundle_ends` (B or C named at J): `net/conns.rs` `clicked_ends` follows C's join to B, and pads
  the one-track window to `[B, B]`, so both D tracks are linked to B.
- `ends.rs` `end_target` eases both D ends onto B's centre. Its one exception (`kept`, via `holds_double_apart`)
  needs B to have a counted Left/Right join at J, which a split half never has.
- `world/reroute.rs` `lay_joins` drops only unmet joins between two pieces of 2+ tracks, never a single's.
- `ways.rs` `run_way` keeps B two-way (its end at J votes Both; its far end is a station on a bare tail).
The 0.5.0.3 copies of these functions (artifacts/trainworld/scratch/p6817/*_0503.rs) read the same for this shape.

So I could not find the one-track path by reading. The places in master that do leave a 2+ piece with one track
joined to a single are all a different shape, and each is deliberate:
1. `pair_window` `carries_on`: a piece with as many tracks as the wider one meets on the single's side, so the single
   is a branch beside a through piece and meets one track (R13, R69).
2. `store_joins` `added_here` (Add a track, R90): an added track joins only a free end; B, joined to the old track,
   is never free, so the new track stays loose at J (T-6612, her call). This is her top picture's "asymmetric".
3. `bundle_ends`' T-3344 clause (k = 1 only): a second single drawn off a double-to-single joint takes the first
   single's second join (the gap T-6612's close names). The mirror of our case, but a single, not a double.
None of these is the player's shape, so step 1 decides whether there is a bug on master at all.

## Invariant (I-R66b)
Where a piece of 2+ tracks meets a single across a node and no piece with as many tracks as the wider one meets on
the single's side, every non-loose track of the wider piece is paired with the single and eased onto it, whatever
else meets at that node. This is `pair_window`'s taper rule, already the one owner; the writers above must agree
with it. Nothing simpler: the rule is already stored once (pairs at laying); a writer that disagrees is the bug.

## Steps
1. **Test first (about 10 min).** In `wasm/conns_tests.rs`, `t6817_a_double_onto_a_single_where_a_branch_meets`,
   built the game's way from the shape of `t5186_bare_quad_defaults_wwee_and_double_merges_preserve_directions`
   part 2 (same file): `add_route` a single (0, 0)-(4000, 0); `add_route` a single from (0, -500) ending on it at
   (2000, 0) (an `End::Edge`, so it splits there); `delete_edge` the west half; then draw a double. One loop over:
   (a) double from (0, 0) to `at_node(J)`; (b) the same drawn from J out to (0, 0); (c) as (a) with B named at J
   (`set_route_pick`); (d) as (a) with C named at J. Each must show: both double tracks' ids at J pair with B's id
   (`mates`), J has a move from B onto one double track and from the other onto B (`moves`), and `edge_way(B)` is 0.
   **Stop rule:** if every shape passes in 2 runs, stop and report "doesn't reproduce on master" with the four
   shapes; the shape needed then is the player's save or her first picture (Shubun's 1.png, not downloaded).
2. **Only if a shape fails**, fix the writer its failing check names, so it reads `pair_window` as I-R66b says:
   - pairs missing after the route edit: `nearest_pairs` (no pick) or `clicked_ends`/`bundle_ends` (a pick);
   - pairs stored but no move: `pair_window` (a window wrongly made a branch by the other single);
   - pairs and moves but the rails apart: `end_target` (`kept`).
   No new branch in an if/else chain: the writer drops its own reading of "a track end" and asks `pair_window`.
3. **R66 wording** (only with a fix in step 2): its tail becomes "more fan onto every track there, whatever else
   meets at that point". Rows added 0, removed 0: this is the only sane reading of R66 with R13. It must survive
   T-6483's merge of R57, R66 and R69 (her pending answer there is separate). The new test joins R66's test column.

## Readers of what may change (grep, owner first)
- `nearest_pairs` (owner net/conns.rs): wasm/route.rs:1902 (`pair_route_ends`).
- `pair_window` (owner net/conns.rs): conns.rs:344 `beside_through`, :352 `off_track`, :427 `off_track_in`,
  :713 and :741 `store_joins`.
- `keep_on_track` (owner net/conns.rs): wasm/rebuild.rs:818, wasm/route.rs:1916.
- `end_pick` / `clicked_ends` (owner wasm/draw.rs, net/conns.rs): draw.rs:840 (`clicked_ends`), draw.rs:1079
  `branch_end`, route.rs:1620 `single_track_pick` area, :1679 `end_target_offs`, :2009 `bundle_ends`.
- `end_target` / `holds_double_apart` (owner ends.rs): ends.rs:311, :408 (`end_eases`).

## Deletes
None planned. If step 2 lands in `bundle_ends`, the duplicate-pad path in `clicked_ends` goes only if
`pair_window` then covers it; say which in the report.

## What the player will see
Drawing a double up to single track where another track branches off joins both of the double's tracks to the
single, the single keeps running both ways, and a line through it is accepted. If step 1 passes on master, the next
update already behaves this way and the reply to the player can say so (plus Add point, key P, for cutting track).

## Not asked for
- Add a track on a section ending at a lone single: should the new track also join that single (a narrowing), so
  "make this section double for an island station" works without drawing? Today it stays loose on purpose (R90,
  T-6612), which is her top picture's "asymmetric". It would add a join to the single and remove none.

## Edit time and derived state
- Edit time: no whole-world scan, no skipped cache, no per-edit save work; `pair_window` is per node, per port pair.
- Derived state: none; pairs are stored at laying and the fix only changes which pairs a writer stores.

## Production files
- trainworld/sim/src/track/wasm/conns_tests.rs#t6817_a_double_onto_a_single_where_a_branch_meets
- Only if step 2 runs, the one the failing check names: trainworld/sim/src/track/net/conns.rs#nearest_pairs#pair_window#clicked_ends,
  trainworld/sim/src/track/wasm/route.rs#pair_route_ends#bundle_ends, trainworld/sim/src/track/ends.rs#end_target
- Only with a fix: trainworld/docs/track-rules.md (R66 wording and test column)

## Done command, tests, fixture
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6817` (step 1, twice at most), then after a fix
  `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (full sim suite) and
  `node trainworld/checks/gates.mjs --change fix`.
- Fixture: t5186 part 2 in wasm/conns_tests.rs (draw, branch onto a piece's middle, delete a half, draw from the
  joint), with its helpers `api_rich_side`, `ends`, `free`, `at_node`, `node_near`, `piece_to`, `mates`, `moves`.
  The closest library scene, `single_off_double(None)` (docs/test-scenes.md), has no branch at its joint.
- Budget: "Trip figures, sim" without `--full`; no figure diff (no route or capacity rule changes).

## Estimate and builder
- Builder: Gemini Neon (track work).
- About 15 min if step 1 doesn't reproduce. If it does, about 50 min: T-6183 (a comparable one-writer join fix,
  +38/-4 lines) ran about 50 min launch to landing (launches.jsonl, landings.jsonl 12-11).

VERDICT: simplest (reproduce first; reading predicts master already keeps I-R66b in the player's shape)
edit time ok
derived state: none
visible: both double tracks join the single at a branch point; nothing new if master already does
gaps: the player's exact shape is unconfirmed; their save or first picture settles it if step 1 passes
