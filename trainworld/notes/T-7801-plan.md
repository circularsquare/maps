# T-7801 plan: one way to join drawn track to what it meets

**Call made mid-build, 12-25 10:06 (orchestrator, to t7801):** The review passed everything except one spot, and it is right: a dead-end station's stub no longer starts with empty pairs (route.rs:1822, helper at 27-30), because take_node_ids returns conns_at for a node that isn't in the network yet, which can carry a deleted junction's pairs. Fix it in the helper: return an empty list when !net.node_ok(node), so the caller needs no stub case. Full review: artifacts/trainworld/review/t7801-T-7801-code-written-20261225100222942818-opus.md. T-7752 and T-7799 are on master now: rebase once, then agent_cargo.py test --full and gates.mjs --change refactor, and report ready to land.

Written 12-25 against master 9cb6efd1e, by reading only: nothing was built, tested or played. Paths are under `trainworld/sim/src/track/`
unless they start with `app/`. Source: `notes/T-7745-a.md` item 2.

## Is the claim right
- **About five ways: yes.** Five functions write a drawn track's joins: `bundle_ends` (five cases inside it), `pair_route_ends`, `link_end`,
  `drawn_tail_merge` and `wire_crossover_end`. The last belongs to the crossover code and is the one the tail merge should use.
- **430 lines: about 300 to 330.** Landing 1 saves about 90, not 125: the write block's identical part is about 33 lines each time, not 80, and
  the shared helpers cost about 45 lines. Landing 2 saves about 110 to 130, landing 3 about 110. All three are counts by reading.
- **"The preview and the joining disagree": not the ghost.** The ghost is a dry run of the same `route_op_as` as the click (R36), so the ghost and the
  laid track agree. What can differ is what the stroke aims at (`end_target_offs`) or the yellow rings, against what is joined. Two shapes a player can meet:
  - **A. Rings on the wrong pair.** Draw a double and end it partway along a 4-track piece, with the pointer within half a pixel of one of the two inner rails.
    The app rings the pair on the side the pointer is off by a fraction of a pixel (`pointerJoin`, `nearestWindow`). The sim takes the pair on the side
    the stroke leaves to (`clicked_window`), which can be the other one, and sends no rings for a join partway along a piece, so the app's stay up. The player sees rings on one
    pair while the ghost, and then the track, goes to the pair next to it.
  - **B. A double off centre.** A double splits into two singles. Zoomed out until its rails are within a pixel of each other, draw a second double from
    the split point, out on the first double's side. No rail is picked at that zoom (`pickTrackEnd`), so the aim takes the middle of
    the straighter single, while the join connects both singles. The new double starts half a track gap (2 m) to one side. Zoomed
    in, a rail is picked and it starts on the middle of the two.
  - **Not worth chasing:** picked rails on several pieces whose left-to-right order and drawn places disagree make the aim fall back to the node
    while the join keeps the picks. I found no way to draw that shape. For one track with no pick, the two answers read different points (clicked
    against fitted), but the fitted stroke starts on the aimed rail, so it leans the same way.
- Neither shape has a player report that I know of. Landing 1 changes neither; landing 2 fixes both.

## Simplest model and invariant
**Each end of a drawn track gets one answer, the track ends it joins and where they lie, worked out once before the stroke is fitted. The stroke aims
at it, the rings show it, and one function writes it.**
- Nothing simpler works: keeping two choices and testing that they agree leaves both to maintain. Choosing after the fit can't work, because the fit needs the aim.
- Landing 1 makes the one writer. Landing 2 makes the one answer. Landing 3 moves the tail merge onto the crossover code's writer.
- **Track rule rows:** 0 added, 0 removed. Landing 2 updates the code column of R66 and R105. No goal gets less true: no new refusal or rollback.
  Track goal 5 ("Drawing or extending track starts and ends on the track you actually clicked") gets a little truer with landing 2.

## Landing 1 in full: one writer
Goal: a drawn end's ids and joins are written by one set of helpers. No result changes.

**`wasm/draw.rs`**
- `end_rec` (new): a track's record on a piece, in the piece's last record in `ops`, else in a fresh one put first. `set_end_id` and `set_end_join`
  become one line each on it. Find the position first and borrow second, or the borrow checker refuses it.
- `end_id_now` (new): the end id a piece's record holds in `ops`, else in the network. It replaces the three hand-made copies in `bundle_ends`.

**`wasm/route.rs`**
- `take_node_ids` (new): converts a node, puts each new id on its piece through `set_end_id`, and returns the pairs the node had. It finds the track by
  its key in the piece's pending record, as `link_end` does today, because a track added beside others moves the slots. Used by `link_end`,
  `pair_route_ends` and the three cases of `bundle_ends`.
- `join_on_trial` (new): tries the ops, lets the caller work out ids and pairs on the tried network, takes it back, then writes the ids, joins and
  pairs into the ops. Used by `pair_route_ends` and by the partway singles of `bundle_ends` (`split_picks`). Each keeps its own way of choosing pairs.

**Traps, each a way to change a result by accident**
- **Planned junctions:** ids there sit on the host piece's blueprint node, not on the piece's own end. Where the code calls `end_id_at` today, keep it.
  `end_id_now` reads only the piece's own end, as its three copies do.
- **A dead-end station's stub:** its node is not in the network yet, so its pairs are empty and nothing is converted.
- **Order of ids:** ids are handed out in the same order as today, or saves differ. The node's own come first, then the picked piece's, then the drawn track's.
- **A failed try:** both callers write nothing and carry on. Keep that.
- **Order of ops:** `set_end_id` puts a new record first, so a later split keeps its ids. `link_end` puts its last record at the end. Keep both.

**Not in this landing:** the same id loop in `drawn_tail_merge` works on its own map of pieces and goes with landing 3.

### Readers
| What | Where (file:line) | Owner after |
|---|---|---|
| `convert_node` + copied loop | wasm/route.rs:1573, 1664, 1826, 1960, 2026 | `take_node_ids` |
| `convert_node`, loop on its own map | wasm/route.rs:918, 920 | unchanged until landing 3 |
| `convert_node`, other uses | net/conns.rs:977; save/decode.rs:688 | unchanged |
| `set_end_id` | wasm/route.rs:1583, 1594, 1669, 1831, 1856, 1965, 1982, 2031, 2064 | `set_end_id` on `end_rec` |
| `set_end_join` | wasm/route.rs:1864, 1941, 2066 | `set_end_join` on `end_rec` |
| end id read from `ops` by hand | wasm/route.rs:1849, 1928, 2050 | `end_id_now` |
| try, collect, write back | wasm/route.rs:1683-1758, 2089-2166 | `join_on_trial` |
| `link_end` | wasm/route.rs:1632; wasm/crossings.rs:649 | `link_end`, same signature |
| `end_id_at` in drawing | wasm/route.rs:1824, 1958, 2109 | unchanged |

## Deletes
- Five copies of the "copy new ids from a converted node" loop.
- The second try-and-write block (in `bundle_ends`) and the first one's inline body.
- Three hand-made "end id as `ops` has it now" readers, two of them closures of the same name.
- Nothing is kept beside its replacement. The sixth loop, in `drawn_tail_merge`, is deleted by landing 3.

## Production files
- `trainworld/sim/src/track/wasm/draw.rs#set_end_id#set_end_join#end_rec#end_id_now` (last two new)
- `trainworld/sim/src/track/wasm/route.rs#link_end#pair_route_ends#bundle_ends#take_node_ids#join_on_trial` (last two new)

No docs: `docs/track-and-service.md` "Drawing" names `pair_route_ends` and `bundle_ends`, which keep their names and what they do.

## Done, landing 1
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, then `node trainworld/checks/gates.mjs --change refactor`.
- **No new test.** These hold the cases, by their names and text: `conns_tests.rs` `t4993_tracks_drawn_off_a_doubles_end` (wider than what it meets, a
  joint, a station's stub), `t6188_t6189_branch_joins_picked_pair_and_copies_its_ways` (partway, picked), `t7286_laying_oneway_single_links_to_carrying_track`,
  `t5186...`, `t6817...`; `connect_tests.rs` `t6186_two_singles_double_to_double_make_one_double`; `lane_preview_tests.rs`
  `t6081_quad_rejoins_loose_ends_one_to_one`; `clicked_tests.rs` `t6476_separate_pieces`.
- I found no test that names the one-way singles case of `bundle_ends` (T-3344), so read that case twice.
- **Stop rule:** if any existing test changes its result, stop and report the test, what it expected and what it got. This landing changes no result.
- No game run: nothing a player sees changes.
- **Edit time:** the same number of tries per edit (one each in the two functions). No new scan, nothing per stop, pair or line.
- **Derived state:** none.
- **Estimate:** 50 to 70 min for Gemini Neon. T-7656 took 38 min and T-7654 101 min from launch to landing, both mostly deletions; T-7691, a refactor of
  similar size (+200/-121), took about 265 with its waiting.

## Landing 2, after 1: one answer per end (about 110 to 130 lines, a full run)
One new function works out each end's answer from the clicked points before `fit_stroke`: which track ends, which drawn track goes to which, where
they lie. `route_op_as` takes the aim from it, `bundle_ends` and `pair_route_ends` write from it instead of choosing again, and the rings come from it for every
joined end, partway ones included. `toolMarks.ts` then draws the app's own rings only until the sim has answered. Gone: the fallbacks in
`end_target_offs`, `route_end_asides`, `link_ends`, and the choosing halves of `bundle_ends` and `pair_route_ends`. `link_end` stays for
`crossings.rs`. The order of choices today, to be kept as one list:
1. no pick, carrying on from a wider loose end (R105);
2. one track, onto a clicked track that is loose or linked by hand;
3. partway along a piece: the picked rails, else those on the side the stroke leaves to;
4. at a node with a pick: the picked rail and its neighbours;
5. at a node without one: one track by `single_track_pick`, several by `bundle_pick`;
6. more tracks than it meets: `bundle_widen`;
7. a double onto one-way singles: each single;
8. anything left: the nearest track across, per piece.

Case 8 is the hard part: `nearest_pairs` reads the tried network today, and must read places worked out before the stroke. If a test shows it
can't, keep the pairs there, aim at the middle of all the ends it would join, and say so. Tests to extend: `t6476_separate_pieces` for shape B (its fixture already has two
singles lying apart at one node; the first double stays and no rail is picked), and `t6188_t6189...` for shape A's rings. Its plan must first
name the tests whose expected places move. Gemini Neon, or Opus if the coordinator wants the order of choices judged and not copied.

## Landing 3, after 2: the tail merge asks the crossover code (about 110 lines)
`drawn_tail_merge` keeps its search for the tail (route.rs:642-822) and hands the ends it found to `cut_end` and `join_crossover`, as `plan_manual_crossover` and
`crossovers.rs:405` do. Gone: its own stretch and fit, cut, try, ids, pairs and single data (route.rs:834-1021). Three differences must be settled in its plan, not lost:
it leaves existing joins alone where the crossover code sets every track there to linked by hand; it converts the node first; and it takes the route's
track kind where the pieces differ, while the crossover code takes the slowest. Tests: `t7118_a_merge_that_meets_is_joined`,
`t7631_a_tail_merge_counts_as_a_track`, `t7617_crossovers_and_tail_merges_are_one_curve`. It could go before landing 2, but not alongside landing 1 or 2: all
three edit `route.rs`. T-7751 (where automatic crossovers go) is about the same crossover code; I have not read its source note, so compare the two before starting.

## Other tasks that edit track code
- **T-7681:** no shared function in any landing. Its second landing edits `crossovers.rs#finalize_line_crossovers`. The crossovers that lays go through
  `join_crossover`, which landing 3 would call from one more place, so land them one after the other.
- **T-7739:** no shared function. It edits `world/history.rs`, `world/settle.rs`, `wasm/edits.rs` and `wasm/money.rs`. Landing 1 calls `sketch` and `unsketch` in `history.rs` but
  doesn't edit them, and they aren't in its list.
- **T-7799** (in work) changes `net/conns.rs#node_ends`, which `convert_node` calls. No landing 1 file is in its tree's changes.
- **T-7745-a item 3** (old-style quads can still be drawn) also edits `route_op_as`: not alongside landing 2.

## What the player will see
Landing 1: nothing. Landing 2: the rings always sit on the rails the track joins, and a double drawn from a split while zoomed out starts on the middle
of the two singles. Landing 3: nothing intended. No new player text. Landing 1 needs no changelog item.

VERDICT: simplest
