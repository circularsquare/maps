# T-7801 plan: one way to join drawn track to what it meets

**Call made mid-build, 12-25 11:46 (orchestrator, to t7801):** The review is good: every reader takes the one answer. Two findings, both real by reading: (1) preview rings must be cleared at each retry of route_op_as, or rings of a failed attempt stay; (2) end_join must hand nearest_pairs the ends sorted left to right by place, or a forced heading can cross the tracks. Fix both at their one place, add the forced heading case to a test you already extended (no new test), and name in the report the one difference from master the review found: a picked loose or linked single at a dead end station now takes Link instead of Pick; say what the player sees and whether the plan covers it. Review: artifacts/trainworld/review/t7801-T-7801-code-written-20261225114026755667-neon.md. Then rebase onto master, the ring test, agent_cargo.py test --full, wasm, typecheck, gates, edit-work.mjs --saves typical then big, the plan's one game run with a screenshot of two branches joined while zoomed out, and report ready to land. Fate: left, with landing 3.

**Call made mid-build, 12-25 12:16 (orchestrator, to t7801):** Correct the fixture, that is setup and not an expected result: draw the forced heading case through the player's own call (the one that moves route_pick to pick_at), not the inner function; keep [(0, 2), (1, 1)]. If it then still gives [(0, 3), (1, 2)], stop: that is the fault, not the test. A failure of your own new case's setup may be fixed and rerun without asking; the stop rule is for tests that existed before. Then finish everything in the last note without another stop: full tests, WASM, typecheck, gates, edit-work typical then big, the game run with its screenshot, and report ready to land.

Three landings: 1 (one writer) is built; **2 (one answer per end) is planned in full below**; 3 (the tail merge) is a paragraph. Written 12-25 by reading only:
nothing was built, tested or played for it. Landing 2 was read against tree t7801 (92587a827) for `wasm/route.rs` and `wasm/draw.rs`, and master 53859c8c5 for the rest. Paths are under
`trainworld/sim/src/track/` unless they start with `app/`. Source: `notes/T-7745-a.md` item 2.

## The invariant, all landings
**Each end of a drawn track gets one answer, the track ends it joins and where they lie, worked out once before the stroke is fitted. The stroke aims
at it, the rings show it, and the join is written from it.**
Landing 1 made the shared writer. Landing 2 makes the one answer. Landing 3 moves the tail merge onto the crossover code's writer.

## Landing 1: one writer (built, ready to land)
Net -81 lines in `wasm/draw.rs` and `wasm/route.rs`, 1,426 tests passed, no result changed. New: `end_rec`, `end_id_now` (draw.rs), `take_node_ids`, `join_on_trial` (route.rs).
Its review found one trap, fixed: a node that isn't in the network yet can carry a deleted junction's pairs, so `take_node_ids` asks `node_ok` first.
Review: `artifacts/trainworld/review/t7801-T-7801-code-written-20261225100222942818-opus.md`.

## Landing 2 in full: one answer per end
Goal: what a drawn end joins is chosen in one place, and the aim, the rings and the join all read it.

### What is wrong now
The aim is chosen by `end_target_offs` from the clicked points. The join is chosen again by `link_ends`, `bundle_ends` and `pair_route_ends` from the fitted stroke. The ghost and the click still
agree, since the ghost is a dry run of the click (R36). Two shapes a player can meet:
- **A. Rings on the wrong pair.** End a double partway along a 4-track piece with the pointer within half a pixel of an inner rail. The app rings the pair on the side
  the pointer is off by (`nearestWindow`). The sim takes the pair on the side the stroke leaves to (`clicked_window`), which can be the other one, and sends no rings for a double
  ending partway, so the app's stay up.
- **B. A second double off a split.** A double splits into two singles lying side by side. Zoomed out until the rails merge on screen, no rail is picked (`pickTrackEnd`). Draw a second double from that point,
  on the first double's side. Two things go wrong, not one as I wrote before: it aims at one single's middle, 2 m off, and `nearest_pairs` ties each new track to **both** singles, because it
  pairs per piece. That breaks R66 ("New tracks join old ones one to one") and leaves the new tracks without the singles' directions (R68), since `carried_partner` gives none where there are two
  partners. Zoomed in, a rail is picked and each new track joins one single.

Two corrections to what I wrote before:
- **The shape "picked rails whose order and places disagree" can be drawn.** `t6081_a_quad_into_a_junction_pairs_one_to_one` draws it: a quad onto two doubles leaving one point. The aim falls back to the node, which is also the middle, so nothing
  shows. Taking the middle between the outermost joined rails gives the same answer without the special case.
- **The one-way singles case of `bundle_ends` (T-3344, route.rs:1963-2037) does almost nothing.** Where every end at the node is such a single, `bundle_pick` has already answered. Anywhere else it leaves `done` false, so `pair_route_ends`
  runs at the same node and its pairs replace the ones just written. Only `Join::Link` on the singles is left. That is why no test names it. It goes.

### The model
A new file, `wasm/end_join.rs`, holds the answer and the one function that makes it, `end_join`. It is asked once per end in `route_op_as`, after both ends are resolved and before `fit_stroke`, from the clicked points.
The answer says:
- **the row**: the existing track ends the stroke lines up with, left to right, each with its place in metres from the node;
- **the pairs**: which drawn track goes to which of those ends, or to another piece's;
- **which case it is**, for the writer.

The aim is the middle between the outermost ends of the row that are joined. Nothing else works out an aim.

**The order of choices, one list in one function.** This is today's order; the first that answers wins:
1. **Carrying on:** no pick, one piece ending there wider than its ends show (`carry_on`, R105).
2. **Linking:** one track, picked onto a track that is loose or linked by hand (`link_pick`). Skipped where this stroke's other end splits that piece.
3. **Partway along a piece:** the picked rails; else, for one track, the outer rail on the side the stroke leaves to; else `nearest_pairs` as in 7.
4. **At a node, picked:** `clicked_ends`.
5. **At a node, not picked:** one track by the node half of `single_track_pick`, several by `bundle_pick`.
6. **More tracks than it meets**, one piece across: `bundle_widen`.
7. **Anything left:** the nearest track across, per piece (`nearest_pairs`). The row is one piece, chosen as the aim chooses it today: same number of tracks, else wider, else narrower, the straightest first. Where the
   pieces across pair as one bundle, the row is all of them.
8. **None:** open ground, or a plain extension of a single piece whose joins stay automatic. The row is still that piece, so the aim holds, and nothing is written.

**One rule changes, in 7.** Pieces across pair as one bundle, one to one, where their tracks add up to the drawn count and either that is 3 or more (today's rule, T-5186) or **their rails lie apart at the node** (half a track gap or more, the test `build_node_tracks` uses for
pieces side by side). This fixes B. Two singles that share a point still each take both new tracks: `t6817_a_double_onto_a_single_where_a_branch_meets` requires it.

**Why nothing simpler works:** passing today's aim to the join can't work, because the aim keeps only a distance, not which tracks. Reading the aim back from the join can't either, because the join needs the laid pieces, which need the aim.
Fixing only B's aim would leave its wrong pairs.

### Changes by file
**`wasm/end_join.rs` (new):** the answer, `end_join`, and `single_track_pick` moved here from `route.rs`.

**`wasm/route.rs`**
- `route_op_as` asks `end_join` for each end and gives its middle to `rail_end`. It then hands the two answers to the writers.
- `bundle_ends` keeps its carrying, picked and widening writers but chooses nothing. The linking case calls `link_end` from here. The one-way singles case goes.
- `pair_route_ends` becomes the writer for ends that need the trial: every partway end, one track or several, and case 7. The partway singles block at the end of `bundle_ends` folds into it. A single joined to a piece of 2 or more tracks is linked by hand, as in both today.
  Two such ends then cost one trial where they can cost two today.
- Rings are written where they are today, plus a double or wider ending partway along a wider piece. They come after the fit, so a refused stroke shows no more than now.

**`net/conns.rs`**
- `nearest_pairs` takes places in place of compiled ends, so it can run before anything is laid. At a node the ends across come from `meet_ends` with nothing drawn: their order and places don't depend on what is drawn on the other side
  (`build_node_tracks` places each side by itself). Partway, they are the host's rails at that spot.
- `MeetEnd` loses `arrive` and `leave` if a track always has at least one way, since only the one-track branch of `nearest_pairs` reads them. Check `Track::way` first; if it can be 0, keep them.

**App:** nothing. `toolMarks.ts` already drops its own end rings when the sim sends some for that end.

### Traps
- **A node not in the network yet:** ask `node_ok` before reading its pairs, ports or place. It can carry a deleted junction's pairs. This holds for a new split point and for a dead-end station's stub.
- **A dead-end station's stub:** choose at the original node (`shifted_orig`), write on the stub's new end.
- **Both ends on one piece:** the first cut renames half of it. Name the host with `split_orig` and find the halves on the tried network, never by the id chosen before.
- **Planned junctions:** the ids sit on the host's blueprint node. Keep `end_id_at`, and add no pairs between halves there.
- **Fresh ids:** convert a node once per end. A second `take_node_ids` hands out new ids and strands pairs written with the first, as the one-way singles case does today.
- **`keep_on_track` stays**, on the tried network with the node's old pairs. It reads order within a piece, not metres, so moving the aim doesn't change what it drops.
- **Track count:** `end_width` can widen the stroke first (R105). Ask with the widened count.
- **An old quad's loose end** lays two doubles. Each asks for itself with 2 tracks, writes its own pairs, and shows no rings, as today; its aim stays on the node.
- **`branch_end` stays as it is.** It picks tracks too (`end_pick`, `pick_window`), but only to keep a junction clear of platforms, and it moves the end before there is anything to ask about.

### Readers (tree t7801; `net/` on master)
| What | Where (file:line) | Owner after |
|---|---|---|
| `route_end_asides`, `end_target_offs` | wasm/route.rs:1189, 1490, 1492 | `end_join` |
| `selection_view` | wasm/route.rs:1516, 1814 | `end_join` |
| `single_track_pick` | wasm/route.rs:1511, 1793 | `end_join` |
| `carry_on` | wasm/route.rs:1502, 1791 | `end_join` |
| `link_pick` | wasm/route.rs:1506, 1679 | `end_join` |
| `end_pick` | wasm/route.rs:1465, 1517, 1815; wasm/draw.rs:1216 | `end_join`; `branch_end` |
| `end_widen` | wasm/route.rs:1930 | `end_join` |
| `pick_window` | wasm/route.rs:1561, 1567, 1712; wasm/draw.rs:1242 | `end_join`; `branch_end` |
| `leaving` | wasm/route.rs:19, 1378, 1399, 1525, 1709, 1796, 1819, 1859, 1967; wasm/draw.rs:1010, 1051 | `end_join`; `narrow_open_ends` |
| `link_ends` | wasm/route.rs:1332 | gone |
| `link_end` | wasm/route.rs `link_ends`; wasm/crossings.rs:649 | `bundle_ends`; crossings.rs unchanged |
| `bundle_ends`, `pair_route_ends` | wasm/route.rs:1338, 1340 | `route_op_as` |
| `nearest_pairs` | wasm/route.rs:1745 | `end_join` |
| `meet_ends` | wasm/route.rs:1724 | `end_join`, `pair_route_ends` |
| `shifted_orig` | wasm/route.rs:1499, 1770; wasm/bridges.rs:141 | `route_op_as`; bridges.rs unchanged |
| rings written | wasm/route.rs:1798, 1822 | the writers, from the answer |

## Deletes
- `end_target_offs`, `route_end_asides`, `selection_view`, `link_ends`.
- The choosing in `bundle_ends` and `pair_route_ends`, and the one-way singles case.
- The partway singles block of `bundle_ends` (`split_picks`).
- No old path is kept beside the new one. `drawn_tail_merge` still writes its own joins until landing 3.

## Production files
- `trainworld/sim/src/track/wasm/end_join.rs#EndJoin#end_join#single_track_pick` (new file; the last moved from route.rs)
- `trainworld/sim/src/track/wasm/route.rs#route_op_as#route_end_asides#end_target_offs#selection_view#single_track_pick#link_ends#bundle_ends#pair_route_ends`
- `trainworld/sim/src/track/wasm/draw.rs#carry_on#link_pick#end_widen#SingleTarget`
- `trainworld/sim/src/track/wasm.rs#end_join` (the new file's `mod` line)
- `trainworld/sim/src/track/net/conns.rs#nearest_pairs#MeetEnd#meet_ends`
- `trainworld/sim/src/track/wasm/clicked_tests.rs#t6476_separate_pieces`
- `trainworld/sim/src/track/wasm/conns_tests.rs#t6188_t6189_branch_joins_picked_pair_and_copies_its_ways`
- `trainworld/docs/track-and-service.md` ("Drawing" and "Without a pick": who chooses, and the pieces lying apart)
- `trainworld/docs/track-rules.md` (code column of R66 and R105; no row added, removed or reworded)
- `trainworld/changelog/next.json` (through `tools/changelog.py add`)

## Done, landing 2
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, then `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` and `npm run check --prefix trainworld/app`, then `node trainworld/checks/gates.mjs --change fix`.
- **No new test, two extended:**
  - `t6476_separate_pieces` (shape B): the stem stays, a double is laid from the same node on the stem's side, clear of it, once with a rail picked and once with none. Both times each new track joins one single, not the same one, and the middle of the new
    tracks is the middle of the two singles. With none picked, master should fail both. If it doesn't in 2 runs, stop and report the shape you need.
  - `t6188_t6189...` (shape A): one inner rail picked with no second. The preview's rings lie on the two rails the laid double then joins.
- **Existing results that may move, approved:** the drawn end's place, where the new one is the middle of the rails it joins; the joined track, where the new one is the track the stroke was already aimed at; pairs, where two pieces lying apart now join one to one. List each, old and new.
- **Stop rule:** any other changed result, above all in `t4993...`, `t5186...`, `t6817...`, `t6081...` or a test of old quads: stop and report the test, what it expected and what it got.
- If removing the one-way singles case moves a result, the cause is the `Join::Link` it set. Report it and don't put the case back.
- **One game run** with `node trainworld/checks/play.mjs`: a new game, a 4-track piece, a double ending partway on an inner rail, one screenshot with the ghost and rings on the same two rails.
- **Edit time:** never more trials than today, one fewer where both ends need one. No scan beyond the end's own node, no cache skipped.
- **Derived state:** none. The answer lives for one route.
- **Goals:** none less true, no new refusal or rollback. Track 5 ("Drawing or extending track starts and ends on the track you actually clicked") gets a little truer.
- **Estimate:** about 170 lines fewer (about 95 from the aim, 75 from the one-way singles case, 75 from the second choosing and the partway block, minus about 75 for the new answer). About 90 min for Gemini Neon, the top of one run.
  If it runs over, the safe place to stop is after `end_join` feeds the aim and both writers. Folding the partway singles block can then wait for landing 3.

## What the player will see, landing 2
- A double ended partway along a wider piece: the rings are always on the rails it joins. Its start keeps its rings while you draw, as a single's already does.
- A second double drawn from a split while zoomed out starts in the middle of the two singles, and each of its tracks joins one of them and takes its direction.
- Track already laid doesn't change. No in-game text. One changelog item, for example: "A double drawn from a split while zoomed out now joins the two tracks one to one."
- **Not asked for:** nothing.

## Landing 3, after 2: the tail merge asks the crossover code (about 110 lines)
`drawn_tail_merge` keeps its search for the tail and hands the ends it found to `cut_end` and `join_crossover`, as `plan_manual_crossover` and `lay_along`'s callers do. Gone: its own stretch and fit, cut, try, ids, pairs and single data.
Three differences must be settled in its plan, not lost: it leaves existing joins alone where the crossover code sets every track there to linked by hand; it converts the node first; and it takes the route's
track kind where the pieces differ, while the crossover code takes the slowest. Tests: `t7118_a_merge_that_meets_is_joined`,
`t7631_a_tail_merge_counts_as_a_track`, `t7617_crossovers_and_tail_merges_are_one_curve`. Not beside landing 2 (both edit `route.rs`) nor T-7681's second landing, whose crossovers go through `join_crossover`.
T-7751 (where automatic crossovers go) is about the same crossover code; compare the two first.

## Trees in flight, against landing 2
- **t7802:** no shared code file. Both edit `docs/track-and-service.md` and `docs/track-rules.md`, in different places.
- **t7681:** no shared code file (`net/aims.rs`, `wasm/detour.rs`). It also edits `docs/track-and-service.md` and `changelog/next.json`.
- **t7738:** no shared function. It edits `world/history.rs`, where `sketch` and `unsketch` live; landing 2 only calls them.
- **t7764:** none.
- **T-7745-a item 3** (old-style quads can still be drawn) also edits `route_op_as`: not beside landing 2.

VERDICT: simplest
