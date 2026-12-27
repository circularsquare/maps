# T-8013 (landing 2 of T-7751): a drawn merge is laid by the crossover code

Plan of 12-27, by reading master 0908e0d6a, with the fixes of `T-8013-check.md` folded in. Nothing was built or run. "Read" = seen in the code; "guess" = not proved.

**The rule: one piece of code cuts and joins track for a crossover, whoever asks for it, the drawing tool's merge included.**

A merge here is single track drawn with no corners from the end of a double (or wider) onto the single track that carries on from
another of its tracks. `drawn_tail_merge` in `wasm/route.rs` finds that single track, then has its own copy of the cutting and joining.

**In short:** most of T-7751 is solved, or belongs to another task. This landing removes the one real copy that is left. After it come
one landing the player sees (offers after track edits) and one small one (honest reasons). The "one function for the spot" part waits for T-7970 landing 2's count.

## What is still open

| Item | Now | Code that shows it (read) |
|---|---|---|
| Turning track back to both ways warns about a line it fixes | **Solved** | `wasm/oneway.rs` `effect_rows` skips a line with a `Mended` row |
| A direction change lays a crossover | **Struck**: Anita 12-26, T-7497 closed | |
| Broken line whose stops a drawing connects | **Solved**, landing 1 | `wasm/draw.rs` `cut_off_lines`, `relay_connected`, from `add_route` only |
| The same after `add_track` or `join` (`T-7751.md` listed both) | **Dropped** | neither can connect stops that were cut off. `addtrack.rs` widens or splits the pieces there and links no separate ones, so a part of the track (`net/paths.rs` `track_part`) stays as it was; `wasm/joins.rs` `join_station` joins two stations and lays no track. A second track a line lacked is the next row's case |
| Broken line whose stops were connected all along | **Left as it is, on purpose** | `cut_off_lines` skips it, or a crossover the player removed would come back (R63). Its panel says what to build (T-7845), and editing its stops lays it. Close |
| T-7406, a running line gets the crossover at a junction | **Solved for line edits** | `net/cycle.rs` `search` prices `join_cands` for every `MidRun::Lay` search, running or not, with the 20 s charge. After a track edit: open, as T-7769 |
| T-7769 and offers after track edits | **Open** | the only offer code, `wasm/detour.rs` `check_detour_offer` and `wasm/crossovers.rs`, runs from a line's own edit. T-7960 only moves a line onto track that exists |
| T-6898, a refused crossover hides its reason | **Open**, small | `run_line_turnbacks_core`, last `match`: a refused batch is dropped and the line committed without it, so the player reads that commit's answer |
| T-6903, a Terminal's crossover doesn't fit | **Open**, small, needs text | `wasm/turns.rs` `ensure_terminal_scissors`: `if !laid ... unlay_to`, no word |
| T-7338, no room at one end drops the other end's | **Open**, rare | `wasm/turns.rs` `relay_broken` takes back all it laid for a line that doesn't close at the end |
| One function for the spot | **Open, stays in T-7751** | the search estimates (`net/xo_room.rs` `turn_room`), the placer finds (`wasm/crossovers.rs` `spot_past_split`). T-7970 landing 2 makes them agree on whether there is room, and is built only if refusals are a tenth or more of the search's work. Whether the quote and the build pick the same spot stays open here either way: look again after that count. Saves 50-100 lines at medium to high risk (T-7746-crossovers.md) |
| `drawn_tail_merge` repeats the crossover code | **Open: this landing** | `wasm/route.rs` 651-1021; from about 823 on it is a second `lay_along` + `cut_end` + `join_crossover` |

## Later landings (not planned here)

- **3. An offer after track edits** (T-7769, the rest of T-7406): a line the edit touched gets the offer a stop edit would give. One lay-and-price
  function for both offers. After T-7993 and T-7973 part B, which hold `crossovers.rs` and `platforms.rs`. Goal already Anita's; it needs a work count.
- **4. Honest reasons**: T-6898 and T-6903 (its message drafted for Anita then). T-7338 only if a player meets it.

## Design

`drawn_tail_merge` keeps its search (which single track, which track of the double, where it ends). It then builds the same request
a crossover does and calls `lay_along`:

- `segs`: `ChainSeg`s in the direction drawn; `slots` are read only by checks `lay_along` doesn't run (read).
- The end at the double: `XoEnd::Node { node: n_bundle, outer_edge: e_host, outer_w: w_host, outer_slot: slot_src, slot_map: vec![] }`.
- The end on the single track: `XoEnd::Split { edge, s, slot: 0 }` with its `split_plan_at` result as `snapped`, or, at an existing node,
  `XoEnd::Node` with the piece past it as `outer_edge` and an empty `slot_map`.
- A new `XoCut::Merge`: cuts like `Planned`, and leaves the joins it finds alone (difference 1).

**The three differences T-7801 left, settled:**

1. **Joins.** The crossover code marks every track end it touches as linked by hand (`Join::Link`). A merge must not. A single linked by hand
   takes its way only from doubles it is linked to (`ways.rs` `link_vote`), so a cut half linked only to singles would lose its vote.
   `net/paths.rs` `split_plan_in` already states the rule: "its tail keeps automatic joins". So under `XoCut::Merge`, `wire_crossover_end` writes ids and
   pairs, and changes a join only from `Loose` to `Auto`. On master only the double's end is freed; now the single's end past the merge is too. I think
   that is a fault on master that nobody meets (guess).
2. **Converting the node first.** Dropped: on master it has nothing to do (read). `convert_node` acts only at a node of two or more pieces with a
   track end that has no id. Loading an old save gives all of those ids (`settle_old_joins`, no node skipped), and every edit does the same at the
   nodes it touched (`world/reroute.rs` `lay_joins`, `store_joins`). I6 (`invariants.rs`) reports an end without one; it doesn't refuse the edit.
3. **Track kind.** Take the crossover's rule: the slowest kind it runs beside. The same as today when the tail is all one kind. **Changes only** where the
   tail has mixed kinds: today the drawing tool's kind, then the slowest. The length check also drops the tool's own radius, so a high-speed tool
   beside regular track needs only the room regular track needs, as a drawn crossover does.

## Steps

1. Before changing anything, a scratch test on master's code. Draw the merge from the double and towards it, each onto: built single track, planned
   single track, an existing node, a planned junction, and a tail of two pieces. Print rails (every metre), joins, node pairs, one-way
   directions, the price, and whether either `convert_node` returned something: only a backstop, no full test run for it.
2. `XoCut::Merge` in `manual_crossover.rs`: the `match` in `cut_end`, and the join rule in `wire_crossover_end`. In `join_crossover`,
   `cuts.next_id = cuts.next_id.max(net.next_end)` goes after its sketch and **before `self.w.unsketch(inv)`**, as in `route.rs` today: the pieces
   and pairs are read from the sketch, so ids taken later could collide with the split's.
3. `drawn_tail_merge` builds the request and calls `lay_along`. `TailSeg` and `TailTarget` give way to `ChainSeg` and `XoEnd`.
4. The length check (offsets apart, shortest S for the radius) is one helper used by it and `plan_manual_crossover`.
5. `crossover_ops` and the merge share the few lines that set the drawing tool's state from a `PlannedCrossover`. `route_is_crossover` stays
   false for a merge, and the merge alone sets `route_tracks = 1` and clears `preview_dots`.
6. Run step 1's cases again and compare. Update the doc comment of `XoCut` and `drawn_tail_merge`.

## What goes away

About 200 lines of `route.rs` (its own stretch, fit, cut, sketch, ids, pairs, single) become about 45, and `manual_crossover.rs` gains about 20:
**about 130 fewer lines** (estimate; T-7801 guessed 110). `route.rs` is 1,737 lines.

## Traps

- **Must come after T-7964**: its tree rewrites the `route_bridged` and `route_express` lines inside this function (read in its diff).
- **Drawn towards the double**: today the pieces are kept from the double outwards and turned at the end; `lay_along` wants them in the direction drawn, `fwd`
  flipped. Offsets are then from the first drawn piece's line, with `line_asides` of the turned chain. Compare rails, not stored corners.
- **`edge_ramp` then comes from the merge's end**, not the double's. Neither is more right, so leave it: the ramps themselves are copied from the tail
  with their lengths (`Line`). The number only says whether a 200 m ramp has no speed limit (0, track from before T-3027) and how a later
  reshape lays ramps. It differs only on a tail of two pieces laid with different ramp settings, and shows only with a ramp under the merge.
- **The merge's node is new**: for a planned junction the pairs start empty, for a real split they come from the sketch. `join_crossover` does both.
- `lay_along` runs no platform, ramp or loop checks. The search's own refusals (`SplitRamp`, `CrossoverOnPlatform`) stay before it.
- The merge carries the crossover mark but isn't one: `merges_tail` tells them apart by the node pairs, so a wrong pair makes it a crossover.
- `XoCut::Real` and `Planned` must write exactly what they do now: turnbacks and Terminal scissors go through the same lines.

## Rules (docs/track-rules.md)

Touches R6 (one smooth line), R9 (moves are the stored pairs), R13 (joins stored at laying) and R82 (a merge counts as a track). **No row's wording
changes**, and none is added. R63, D1 and R80 aren't touched. Stops and waypoints: neither is touched.

## Tests and counts

- Extend `t7617_crossovers_and_tail_merges_are_one_curve` (R6): each merge drawn both ways. Extend `t7631_a_tail_merge_counts_as_a_track` (R82):
  the tail's joins stay automatic and its one-way direction stays the same. No new test, so no row grows.
- Must pass unchanged: `t7118_a_merge_that_meets_is_joined`, `t7400_crossover_and_branch_at_one_node_connect`, `t7422_a_joint_keeps_planned_junctions_planned`.
- `agent_cargo.py test --full`, then `agent_cargo.py wasm` and one `edit-work.mjs <tree> --saves typical`: no step does more work. No timed run.
- **Stop** if a rail, pair, direction or price in step 1's cases differs, other than for mixed kinds or a loose end past the merge.
- Player text: none. Changelog: none.

## Order

- **After** T-7964 (holds `route.rs`). Nothing else in flight lists these files: not T-7970 landing 2, T-7973 part B, T-7993, T-8011 or T-8006
  (read in their plans). It can run beside all of those.
- It makes none of them smaller or needless. T-7970 landing 2's count comes before anyone looks at "one function for the spot" again.

## Production files
- `trainworld/sim/src/track/wasm/route.rs#drawn_tail_merge#crossover_ops`
- `trainworld/sim/src/track/wasm/manual_crossover.rs#wire_crossover_end#plan_manual_crossover#lay_along#cut_end#join_crossover` (and the `XoCut` list)
- `trainworld/sim/src/track/wasm/stroke_direct_tests.rs#t7617_crossovers_and_tail_merges_are_one_curve`
- `trainworld/sim/src/track/wasm/offset_tests.rs#t7631_a_tail_merge_counts_as_a_track`

## Size
About 70 lines written, 200 removed. About 75 minutes with the full run (guess). Opus: a wrong pair or join would be quiet.
