# T-7617: drawn track is one curve between the rails it joins

**Call made mid-build, 12-24 02:49 (orchestrator, answering t7617):** two bounds of the new tests change. (1) A lead-in is no tighter than 0.8 of the S that fits by hand where that S is under the widest curve the speed setting allows, and no tighter than 0.75 of that widest curve where it isn't (150 m on, 3 m aside gives 1,366 m of 1,796 m, from lead_in_capped, which this task doesn't change; two loose singles give the same). The match with the reference holds everywhere. (2) Crossovers and tail merges stay as they are and aren't held to 5 cm of the reference (they stray 15 to 16 cm: one smooth ramp against two arcs). They are checked as one S with its ends on the rails, nowhere tighter than 0.65 of the S by hand.

Planned by reading and by the calculations in `notes/T-7617.md`. Nothing was built or run. For the update after 0.5.1.

Anita, 12-23: "can we drop the correction and do this the right way? and make certain we dont just patch more corrections? of course dont want to hold 0.5".

**Split 12-23 (orchestrator 23):** T-7617 is landing 1 only. Landing 2 (station edits re-lay the joining track) is T-7619: it adds a refusal goal T9 doesn't list, so it starts only on Anita's answer, asked with the count from landing 1's last step. Text about landing 2 below is there for context.

**From the last check (12-23):** a worker can't run `bin/edit_fuzz`. Keep its new cases compiling (`agent_cargo.py check`), and run the random off-centre strokes with split, join, drag, flip, undo, save and reopen inside one of the five named tests in `wasm/stroke_direct_tests.rs`. For `held-saves.mjs`, run it on the tree only; a failure you think master shares goes in the report, and the landing agent compares.

## 1. What the player sees

- Draw track from a station that spreads its tracks, or from any side of a wide bundle: it goes straight from the track you clicked to where you point, in one smooth curve. No dip or wobble.
- The speed labels on the curve are the speeds trains will do there.
- "The curve is too tight" appears only when the best curve really is too tight.
- The drawing can follow the mouse in cases where it now waits for the worker (`worker_only` in `preview_route`).
- Changing a station later re-lays the track that joins it as a smooth curve too, where it now slides the old track sideways (landing 2).
- Track already in a save stays exactly where it is, bent pieces included, until it is redrawn or one of its own ends is re-laid.

No player text changes. Changelog line, for her to reword: "fixed new track bending oddly next to stations that spread their tracks"

**The rule**, replacing R6 in `docs/track-rules.md`:

| # | Rule | Kind | Code | Check |
|---|---|---|---|---|
| R6 | A drawn stroke is one line between the middles of the rails it takes, through its clicked corners, and its tracks leave that line only where their spacing changes. | rule | `net/rail_end.rs` `RailEnd`; `wasm/stroke_fit.rs` `fit_stroke`; `net/store.rs` `line_points`; `lateral.rs` `spacing_ramps` | `wasm/stroke_direct_tests.rs` `t7617_strokes_are_the_direct_curve`, `t7617_her_helsinki_strokes`, `t7617_tracks_never_all_slide_one_way`, `t7617_crossovers_and_tail_merges_are_one_curve`, `t7617_the_same_rails_from_a_moved_line` |

29 words, of 30 allowed, and 5 tests, the most a row may name (`checks/track-rules.mjs`). It stays one row, so the rule count (goal T8) doesn't rise. The five tests R6 names today stay in the suite, unnamed, except `t6452`, which goes.
Other rows it enforces or must not break: R3, R66, R70, R104, R108. Landing 2 rewords R91 and R59 (below).
It overturns two decisions in DECISIONS.md, T-6452 (line 40) and the ramp part of T-6422 (line 45), and the text under "On the track's line" (about line 297) and line 1190 of `docs/track-and-service.md`.
No ack is needed for this: Anita asked for it herself (the orchestrator's call). Landing 2's new refusal is a separate question to her, below.

## 2. The model

**Today** a piece's line must start and end at its node points. The node is the middle of the bundle, so a track on the side gets a line it doesn't follow, plus a sideways slide to put it right.

**After:** a piece stores how far to the side of its node its line ends, once per end (0 by default). The line is then the drawn track. Length, labels, train speeds, price and the tight curve check all read the line already, so they come right with no code of their own.

- **The number** is metres to the left of the piece's own direction a to b, in 0.1 mm steps, the same as every other rail offset. It is a sideways distance and not an x, y: when a node is dragged or turned, a distance still points the right way and an x, y does not.
- **The end point** comes straight from it, with no loop: the line through the first corner that passes the node at that distance (with no corners, the line passing both nodes at their distances). If the first corner is nearer the node than the distance there is no such line; that is refused as a curve with no room, as a zero leg is now.
- **Clicked corners in between** get plain nodes on the line, with 0.
- **New strokes store no base offset** (`TrackRec::off` keeps only spacing) and no slide.

**Is there anything simpler?** Three were weighed.
- *A node of its own for each rail at a wide end:* no new number, but one station end becomes up to 16 nodes, and joining, ways, platforms and saves all count on one. Far more landings.
- *A line of its own for every rail* (T-5489): also removes this fault, but was sized at 40-65 landings with track work frozen, and closed on 12-21 with Anita's agreement. This plan doesn't stand in its way.
- *Work it out from the tracks' offsets instead of storing it:* old track has those same offsets, so old rails would move.

## 3. What is deleted

All code that exists only because the curve is drawn from the middle of the bundle. Paths from `sim/src/track/`.

| Code | What it corrects | Goes in |
|---|---|---|
| `wasm/route.rs` `route_op_as`: `blend`, `lay_clicks`, `lay_aim` | Ends on different sides: fit from node to node, slide after | 1 |
| same: the whole-stroke `TrackEase` and `starts` | The slide itself | 1 |
| same: `cm`, a shared base offset on every track | Same side at both ends: moves the tracks off the line | 1 |
| same: `moved_raw`, `bad_a`, `bad_b`, and moving an open end's node | Moves the finished line back onto the nodes | 1 |
| same: the second `lay_verts`, "fresh leads from the pinned nodes", and `laid` | The retry when moving back fails | 1 |
| same: `widen` | Extra radius for a line that isn't the track | 1 |
| `wasm/draw.rs` `on_track` | Moves an end off its node before the fit | 1 |
| `wasm/draw.rs` `moved_left` (4 callers) | Moves the clicks, the line and the labels | 1 |
| `wasm.rs` `route_shift`; its uses in `preview_route`, `drawn_added_track`, `route_op` | Tells the drawing how far off the line is | 1 |
| `wasm/draw.rs` `preview_route`: `worker_only` for ends that differ | The page can't draw the slide | 1 |
| `wasm/draw.rs` `start_rows`, `wasm/stroke.rs` `ghost_tangent`: the leading `shift` number | The page's copy of the move | 1 |
| `ends.rs` `end_eases`: folding a single's two ramps into one over its whole length, and the `n == 1` case it passes to `ramp_lens` | A station edit slides the joining track | 2 |
| `ends.rs` `end_eases`: the part of `d` that is the same for all tracks | The same for 2 or more tracks | 2 |
| `lateral.rs` `ramp_lens`, the case for one track | Whole-length slide | 2 |

After landing 2 none is left.

**What stays, and why it is not a correction**
- **Ramps where spacing changes** (`end_eases` for uneven ends, `narrow_open_ends`, `narrow_moves`). The tracks really do move apart or together, so no single line fits them all.
- **Station spread** (`Push`). Tracks parting around a platform is a real change of spacing, and it is R3's rule.
- **Crossovers and tail merges** (`crossover_single_data`, `drawn_tail_merge`, `Rail::ends`). Their line runs along the track they cross, parallel to both rails, so their one S is the only curve there. The fault needs two curves added together. The test includes both, on straight track.
- **A track added along a piece** (`drawn_added_track`, R70). It is placed against its neighbour, so it is spacing.
- **A track left on one side when others beside it are deleted** (`TrackRec::off`). A steady offset is parallel to the line and adds no bend, and R3 says that rail may not move.
- **Reading old saves** (`old_ramp`, `store_missing_ends`, `store_linked_ends`). It converts old files once on load and never runs on new track. A slide stored in an old save is still drawn, as R3 requires.

## 4. Landings

My earlier four were: the stored number, the drawing tool, station edits, and the tight curve check. Now two.
- *Number and drawing tool are merged.* The number alone shows her nothing and is untested in use.
- *Station edits stay*, since she wants no correction left.
- *The check for ramp bends is dropped.* The ramps that remain move a track a few metres over 80 m or more, and `min_ramp_len` holds the ones beside platforms. The one that built a 40 m curve was a slide, which is gone.

Neither landing adds a correction, not even for a while. Landing 1 leaves the old one running for station edits only, exactly as it is today.

### Landing 1: every stroke is the direct curve

This gives her all of the reported bug: the direct curve, right labels, no false refusal.

1. **The number and the points.** `EdgeData` gets `shift: [EndShift; 2]`. One function, `Network::line_points`, builds a piece's points. `Network::edge_vertices` and `vertices_of` (`world/join.rs`) both call it, as does the copy inside `move_plan_ops`. (My report said one place builds them. There are three.)
2. **The helper, and the search for its readers** (section 5). The builder starts here. With all shifts 0, every existing test must pass unchanged at this point. That is the first gate, before the tool is touched.
3. **Carrying it.**
   - A split keeps each outer end's shift and gives the new ends 0.
   - A reversed piece swaps the two and changes their sign.
   - A join needs the two lines to meet at the joint, which `alike_across` checks.
   - Undo, copies and blueprints carry it inside `EdgeData`.
4. **The fit.** `fit_stroke` moves to its own file and takes two `RailEnd`s and the clicks. It gives the points, and each end's node and shift. Delete everything marked 1 in section 3. The beside and two-pair paths (`beside_on`, `quad`) now skip `route_end_targets`; they get a `RailEnd` too, since there is no other way in.
5. **An open end** gets its node in the middle of the new tracks, with 0.
6. **Saves** (section 7), docs, the R6 row.
7. **Last step: count what landing 2 would refuse**, for the question to Anita. A one-off in the scratchpad, not landed. For every station in every held save, take each piece end joining it whose tracks all have a stored slide the same way, or would get one if the station were laid again. Fit that end re-laid from the rails it meets, with the lead-in code strokes use. Report: stations looked at, stations with an end that has no room, their save and name, and how tight each of those slides is today.

**What landing 1 leaves**
- Widen a station after drawing: the joining track still slides sideways as now, until landing 2.
- New track carrying on from an old track that sits off its line meets it, but the two stay separate pieces, since their *lines* don't meet there. Today they can become one. One rule for every walk along joined pieces: a walk that only follows tracks goes on across such a joint (`corridor_run`, `walk_inline`, `track_step`), and one that measures sideways from a single line stops there (`host_run`'s chain, `run_through` and `run_outer` in `wasm/beside.rs`, `unjoin_near`). So a crossover can't span that joint. A stroke between the same rails still draws the direct curve.

### Landing 2: station edits re-lay the end

When every track at a piece's end has to move the same way, the shift takes that common part and the end is re-laid. The way it is re-laid is the one a dragged node uses already (`moved_by_inner` in `wasm/edits.rs`: move the first corner, or add a lead-in), given an end point where it now takes a node. Only what is left over, a real spacing change, becomes a ramp.

- **It runs inside the edit itself**, in `end_ops` (`world/reroute.rs`), where `end_eases` runs now. So the re-laying part of `moved_by_inner` moves out of `wasm/edits.rs` into `net/relay.rs`, and dragging calls it there. It can't be added to the station tool: the quote (`trial`) and the real edit both go through `apply_checked_core`, and only work done there is in both.
- **A station's quote must equal its charge.** The joining track can now change length, which a slide never did. Both read `cost_after` and `rise` after `end_ops`, so they agree if the line above is kept. The test checks it for joining track in the blueprint and built.
- **Its curves are laid for** the joining track's own top speed, never for the speed the drawing tool happens to be set to (`edit_cap` reads the tool). An edit must give the same track whatever tool was used before it.
- A crossover or tail merge whose host's end is re-laid takes the host's new shift (section 5), or it would no longer count as one.
- An old piece's stored slide goes into the shift when its own end is re-laid this way. Nothing else touches it.
- **If there is no room for the curve, the station edit is refused**, as dragging a node is today and as R104 already says for a station's own curves. **This goes to Anita before landing 2 starts**, with the count from landing 1's last step. It touches two of her goals:
  - T9 lists the only reasons to refuse a station. "Track curves too tightly" is on it, "no room to re-lay the joining track" is not.
  - T1 says a placed track moves only in an edit of it or of its own station. The joining track already slides today; now its whole first curve moves.
- R91 is reworded: "A station edit may shorten or restore only the closing curves meeting its platforms, and re-lay the ends of track joining them, once in that edit."
- R59 is reworded: "Only loose ends may close a spread, which stays open to joints where continuing track keeps its own shift and later station edits re-lay only its end." Its Check names `wasm/stroke_direct_tests.rs` `t7617_a_station_edit_relays_the_joining_track` in place of `t6395_carrying_on_into_a_platform_just_past_a_station_says_why`, which tests a message and stays in the suite.
- Built track that joins a station moves under the same conditions as now, no wider. `t6566` (a held station leaves the built connector alone) must pass unchanged.

## 5. One helper, and how every reader is found

**First step for the builder: let the compiler make the list.** Neon found readers I had missed, and a second search found more, so no hand-made list should be trusted, this one included. My first search looked for the function names that give a drawn offset. It missed code that reads the stored parts directly (`slot_off_m`, `off`, `ease_sum`) and code that uses another function's answer (`host_run`).

Making only `slot_off_m` private isn't enough: a rail's side also comes out of `TrackRec::off`, the compiled `Track::off`, `TrackEase`, `Push`, `HostRun::offs` and `Lead`. So change the *type*, not the function:

1. Give every source of a sideways distance from a piece's line the type `LineOff`, with a private number and no minus sign, no subtraction, no comparison and no conversion to `f64`.
   - fields: `TrackRec::off`, compiled `Track::off`, `TrackEase::d`, `Push::d`, `HostRun::offs`, `Lead` `from` and `to`
   - `tracks.rs`: `slot_off_m`, `outer_off_m`, `offs_widened`
   - `lateral.rs`: `ease_sum`, `ease_value`, `value`
   - `drawn.rs`: `off_at`, `stored_at`, `laid_at`, `unpushed_at`, `push_at`, `track_off_at`, `track_laid_at`, `track_own`, `track_end_offs`, `slot_offs_at`
2. Compile, tests and `src/bin` included. Every place that does sums with a side is now an error, and the list is complete by construction.
3. Sort each error into one of three, and write the list in `notes/T-7617.md`:
   - **within one piece at one spot:** `LineOff::gap(other)`, `mid(other)` or `along(piece direction)`
   - **a point on the map:** `Rail::pos_at`, `point`, or `at_off`, which take a `LineOff`
   - **across a node:** `place_at`, below
4. **Keep the type.** Working out a side by hand (`if w == 0 { off } else { -off }`) then doesn't compile, now or later.

Do the same for points. `pis` in `EdgeData` can be read only through `line_points` (points with their ends) or `corners()` (the clicked corners alone). Then nothing can put a node's position in front of a piece's corners.

**The helper.** New file `net/rail_end.rs`. Private to it: the numbers inside `EndShift` and `NodePlace`, and `port_sign`.

- `place_at(node, port, track, layer) -> NodePlace`: where a rail is across the node, shift included. `layer` is drawn, stored, laid, unpushed or base.
- `off_for(node, port, NodePlace) -> LineOff`: back to an offset from the piece's line.
- `line_end(piece, end) -> Pi`: where the line ends.
- `lines_meet(node, port, port) -> bool`: whether two pieces' lines end at the same point.
- `RailEnd::of_rails(node, rails)` and `RailEnd::open(x, y, level)`: the only two ways to make what the fit takes.

**What stops the next correction, strongest first**
1. **It does not compile.**
   - `fit_stroke` takes `RailEnd`s and no `Network`, so a node's position can't be reached where a stroke is fitted.
   - `TrackEase::from_m` becomes private to `lateral.rs`. The maker for new track, `spacing_ramps`, takes all of a piece's tracks at once and hands back any common part as a line move the caller must use. `drawn_added_track` goes through it with the piece it joins. Reading a save has its own maker (`drawn.rs`, `save/blocks/late.rs`). Until landing 2, `end_eases` keeps one more, named for what it is; landing 2 deletes it.
   - Pairing and end targets take `NodePlace`, and offsets are `LineOff`, so sides can't be mixed or worked out by hand.
   - Every `EdgeData { .. }` written out in full must say its shift.
2. **The tests** (section 6): the direct curve, and that a piece's tracks never all slide one way. `edit_fuzz` checks the second after every random edit (for strokes in landing 1, for everything in landing 2).
3. **The R6 row.**

**What the compiler can't see:** numbers sent to the page as plain rows, and a wrong choice in step 3. For the page, `ClockEdge.offsets` is the only way in, read in four files (below). For a wrong choice there is `t7617_the_same_rails_from_a_moved_line`: the same network of straight pieces is written twice, the second time with every line moved 3 m aside (`shift` +3, offsets -3), so the rails are identical. Rail positions, pairs, joins, crossings, issues, crossovers, diamonds and line paths must be equal, also after a split, join, flip, undo, save and reopen.

**Readers known so far that compare rails across a node.** A start for step 3, not the final list.

| File | Functions |
|---|---|
| `compile.rs` | `build_node_tracks` (order and pairing), `host_run` |
| `ends.rs` | `rail_gap_at_join`, `unmet_joins`, `end_off`, `end_target`, `end_eases`, `leads_at`, `port_sign` |
| `net/conns.rs` | `end_pos_m`, `end_laid_pos_m`, `ordered_ends`, `bundle_pick`, `bundle_widen`, `end_places` |
| `net/corridor.rs` | `corridor_run`, `alike_across` |
| `net/spread/way.rs` | `laid_gap` |
| `drawn.rs` | `old_link_targets`, `store_linked_ends` (old saves, shift 0; same helper) |
| `net/edit.rs` | `s_cap`: skip a piece with a shift, whose line already has the curve |
| `loops.rs` | `extend_tracks` |
| `wasm/route.rs` | `end_target_offs`, `single_track_pick`, `bundle_ends`, `drawn_tail_merge`, `test_pick_from_point` |
| `wasm/draw.rs` | `narrow_moves`, `narrow_open_ends`, `start_rows`, `drawn_off_line` |
| `wasm/crossings.rs` | `drawn_added_track` |
| `wasm/gap.rs` | `lined_up` |
| `wasm/polylines.rs` | `lead_ends`, `off_in_host`, `crossover_spans` |
| `wasm/manual_crossover.rs` | `plan_manual_crossover`, node ends |

- **Crossovers and tail merges** (`host_run`). Their line is a copy of their host's line, and `runs_beside` checks that it lies within 0.5 m of it. So `crossover_single_data` takes the host's shift where it starts or ends at the host's own node, and 0 at a cut. `host_run` reads both rails through `place_at` and `off_for`, giving offsets from the crossover's own line. The chain stops where the hosts' lines don't meet.
- **`capacity.rs` `crossover_diamonds_on`** compares those offsets with a host track's. With the above, both are from the same line, so its sums stay as they are.
- **`loops.rs` `extend_tracks`** compares a single's offset with the loop piece's. It may do so only when `lines_meet`, and otherwise leaves the single alone. Its caller in `wasm/stations.rs` already drops the whole step when the two pieces can't be joined.
- **The page:** `map/movePlan.ts` `edgeHasShift` decides from the offsets whether a node's handle is drawn on the track or on the node. With the side in `shift`, the offsets are 0 and the handle would jump 20 m to the node. `nodeHandleLocal` must always use the middle of the drawn ends, which it already works out for shifted pieces; `edgeHasShift` goes. `map/trackSnap.ts`, `map/trackStrokes.ts` and `map/networkTypes.ts` read offsets within one piece only and are right as they are.

**Places that take a piece to end at its node, to move to `line_end`**
- `net/derive.rs` `find_crossings`: hits within 25 m of a shared node are ignored. With an end 20 m aside, two lines merging onto one rail would be reported as overlapping, so it must measure from the line ends.
- `wasm/edits.rs` `edge_pis`: after `vertices_of` it writes the planned nodes' bare positions over the first and last points, which would drop the shift. `line_points` takes the planned nodes instead, and all of `edge_pis`'s overwriting goes.
- `wasm/draw.rs` `resolve`: where a stroke starts partway along a piece with no corners, it takes the track's direction from the new cut to the far *node*. With a shift that direction is wrong, so the stroke would leave at an angle.
- `world/join.rs` `vertices_of`; `net/move_plan.rs` `move_plan_ops`; `wasm/edits.rs` `free_joint`, `moved_by_inner`; `wasm/gap.rs` `build_side_pieces`.
- `wasm/bridges.rs` line 77 builds a piece's points from its two nodes and `pis` by hand; it calls `line_points` (Neon's second check, `notes/T-7617-check2.md`).
- `wasm/draw.rs` `split_room`, `back_on_piece`, `branch_end`, `end_station_shift`; `wasm/beside.rs` `beside_ends`, `start_side_on`.
- `invariants.rs` `piece_shape`, `rails_kept`: a changed shift counts as a reshape.

## 6. Tests

**`wasm/stroke_direct_tests.rs` (new).** The rail ends and headings come from the network before the stroke is drawn.

- **Reference:** the same clicks drawn on an empty map between two loose single tracks placed at those two points. There the node is the rail and no shift exists, so the fault can't be in it. T-6452's test missed this because its reference was drawn from the same bundle.
- **And one that doesn't use the tool:** with no clicks, the tightest bend over any 5 m is no tighter than 0.8 of the S that fits by hand, (L² + d²) / 4d. On her save the direct curve reaches 0.85 (288 m of 339).
- **Must hold:** within 5 cm of the reference all along (the middle, for 2 or more tracks), nowhere tighter than it by more than 2%, ends within 1 mm, headings within `HEADING_TOL`, the same labels, and the same answer to "too tight".
- **Over:**
  - every slot of a 2, 4 and 7 track bundle, plain and spread by an island and by side platforms, held and not held
  - each side, mirrored: the same result mirrored
  - 1, 2 and 4 tracks
  - to a loose end, to another bundle's slot, and to open ground
  - 66, 150 and 600 m; target dead ahead, 3 m and 16 m aside
  - with and without a clicked corner
  - each one again drawn from the other end
  - on the flat test map and at 60 degrees north
- **Also:** a crossover and a tail merge on straight track, against the reference.

The scenes above run as cases inside the named tests, not as tests of their own:

| Test | Landing | Row |
|---|---|---|
| `t7617_strokes_are_the_direct_curve` | 1 | R6 |
| `t7617_her_helsinki_strokes` | 1 | R6 |
| `t7617_tracks_never_all_slide_one_way` | 1 | R6 |
| `t7617_crossovers_and_tail_merges_are_one_curve` | 1 | R6 |
| `t7617_the_same_rails_from_a_moved_line` | 1 | R6 |
| `t7617_a_station_edit_relays_the_joining_track` | 2 | R59 |

**Her save**, `trainsworld-helsinki-day-308.save`, high speed, 320 km/h, 1 track:

| Stroke | Now | After |
|---|---|---|
| Slot 5 of piece 1193 at node 1378, to node 1379 (the picture) | Refused; labels 35 and 45; dips 0.7 m after a 2.9 m rise; 41 degrees of turning | Accepted; labels 67 and 64; curves of 319 and 288 m; 12.4 degrees; no dip |
| Delete piece 1196, same start, to node 1382 | Built; labels 78 and 117; really about 40 m radius | Curves of 72 and 82 m; labels 32 and 34, the same as the train limits |

"Accepted" is worked out for the radius only. Another check, such as room beside a neighbour, hasn't been run on it.

**The rest**
- `edit_fuzz` with strokes from off-centre ends, then split, join, drag, flip, undo and redo, save and reopen: rails kept.
- Load path: `node trainworld/checks/held-saves.mjs` on the tree only; the landing agent has master's result. It compares rail lengths (to 1 m) and routes. That no rail moves at all follows from the first gate, since every shift in an old save is 0.
- Landing 2: widen, narrow, add and delete a platform with joining track of 1 and 2 tracks. The joining track is within 5 cm of a fresh stroke between the same ends, or unchanged beyond its first clicked corner. Undo gives the old rails. The quote equals the charge, with joining track in the blueprint and built.

**Tests whose expected result changes**

| Test | Old | New |
|---|---|---|
| `connect_tests` `t6452_...` | One smooth ease on each track of every piece; compared with a single from the same bundle | No common ease. Moves to the new file |
| `offset_tests` `t6233_single_between_tracks_runs_straight` | To +6 m: 1 ease, base offset 200 cm. Sideways place never falls | 0 eases, no base offset. The sideways check stays |
| `spread_tests` `t6479_station_start` (its inner `points`) | First number of the start rows is `route_shift[0]` | No such number |
| `spread_tests` `t6414_...` | Offsets from the line equal the station's all along | The same rail positions, measured on the map |
| `spread_tests` `t6417_...` | Page's drawing gets a shift | Same drawing, no shift |

| `app/src/map/ghostLocal.test.ts` | Start rows begin with the shift: `[0, 2, 3, ...]`, `[7, 5, -3, ...]` | The same rows without that number. The case "no centre line to shift" goes, as there is no shift |

The builder lists any others with old and new values. A change of rail position beyond 5 cm in a test not listed here is a stop and report.

## 7. Saves

- **New block `LES1`**, after `LEK1`: for each piece end whose shift isn't 0, its place in the file and the number in 0.1 mm. Not written when all are 0.
- **New save level:** `sim/save-levels/T-7617.level`, with `blocks: LES1`.
- **Old saves** have no block, so every shift is 0 and no rail moves. They are not converted.
- **An older game refuses a save from this version** and says it is from a newer one, as at every raised level (T-4014). It must: opened there, the shifted ends would jump to the middle of the bundle, and saving would lose them for good.
- `save/frame.rs` `convert_frame`: the shift is in ground metres and does not change.
- Landing 2 changes no format.

## 8. Risks
- **A missed reader**, the main one. The compiler lists them (section 5), the first gate shows nothing broke, and `t7617_the_same_rails_from_a_moved_line` catches one sorted wrongly. The first step touches many files, but each change in it is mechanical and changes no result.
- **Joints on track that sits off its line** (landing 1's second leftover). Check a station placed across such a joint.
- **A short first leg** beside a large shift makes the direction coarse: 1 mm on a 0.5 m leg is 0.002, close to `HEADING_TOL` 0.003. It is the same today. The fuzz run covers it.
- **Refused station edits** in landing 2: counted at the end of landing 1, and Anita's to decide.

## Production files

**Landing 1.** Step 1 of section 5 also touches any file that does sums with a side; the builder lists those it adds.
- trainworld/sim/src/track/net/rail_end.rs (new)
- trainworld/sim/src/track/wasm/stroke_fit.rs (new)
- trainworld/sim/src/track/net.rs#EdgeData#Network
- trainworld/sim/src/track/net/store.rs#edge_vertices#line_points#edge_data
- trainworld/sim/src/track/net/edit.rs#set_edge#s_cap
- trainworld/sim/src/track/net/paths.rs#split_plan_in
- trainworld/sim/src/track/net/derive.rs#find_crossings
- trainworld/sim/src/track/net/conns.rs
- trainworld/sim/src/track/net/corridor.rs#corridor_run#alike_across
- trainworld/sim/src/track/net/spread/way.rs#laid_gap
- trainworld/sim/src/track/net/move_plan.rs#move_plan_ops
- trainworld/sim/src/track/net/validate.rs
- trainworld/sim/src/track/compile.rs#build_node_tracks#host_run
- trainworld/sim/src/track/drawn.rs
- trainworld/sim/src/track/ends.rs
- trainworld/sim/src/track/lateral.rs
- trainworld/sim/src/track/invariants.rs#piece_shape#rails_kept
- trainworld/sim/src/track/loops.rs#extend_tracks
- trainworld/sim/src/track/tracks.rs#TrackRec#slot_off_m
- trainworld/sim/src/track/capacity.rs#crossover_diamonds_on
- trainworld/sim/src/track/params.rs
- trainworld/sim/src/track/save.rs#BLOCKS
- trainworld/sim/src/track/save/decode.rs
- trainworld/sim/src/track/save/blocks/late.rs#write_les1#read_les1
- trainworld/sim/save-levels/T-7617.level (new)
- trainworld/sim/src/track/world/join.rs#vertices_of#joined_pis
- trainworld/sim/src/track/world/ops.rs
- trainworld/sim/src/track/world/reroute.rs
- trainworld/sim/src/track/wasm.rs#route_shift
- trainworld/sim/src/track/wasm/route.rs
- trainworld/sim/src/track/wasm/draw.rs
- trainworld/sim/src/track/wasm/stroke.rs#ghost_tangent
- trainworld/sim/src/track/wasm/crossings.rs#drawn_added_track
- trainworld/sim/src/track/wasm/crossovers.rs#crossover_single_data
- trainworld/sim/src/track/wasm/manual_crossover.rs#plan_manual_crossover
- trainworld/sim/src/track/wasm/polylines.rs
- trainworld/sim/src/track/wasm/gap.rs#lined_up#build_side_pieces
- trainworld/sim/src/track/wasm/beside.rs
- trainworld/sim/src/track/wasm/edits.rs#edge_pis#free_joint#moved_by_inner
- trainworld/sim/src/track/wasm/flyover.rs
- trainworld/sim/src/track/wasm/rebuild.rs
- trainworld/sim/src/track/wasm/stations.rs
- trainworld/sim/src/track/wasm/snapshot.rs#preview_start_rows
- trainworld/sim/src/track/wasm/bridges.rs
- trainworld/sim/src/track/wasm/across.rs#own_lanes#lane_window
- trainworld/sim/src/track/net/stations.rs#crossover_touches_keys
- trainworld/sim/src/bin/edit_fuzz.rs
- trainworld/sim/src/bin/realsave.rs
- trainworld/app/src/map/ghostLocal.ts
- trainworld/app/src/map/trackDraw.ts
- trainworld/app/src/map/movePlan.ts#edgeHasShift#nodeHandleLocal
- trainworld/docs/track-rules.md
- trainworld/docs/track-and-service.md
- trainworld/DECISIONS.md

Landing 2's files are in notes/T-7619-plan.md.

## Neon's check (`notes/T-7617-check.md`): which gaps were real

| Gap | Real? |
|---|---|
| `compile.rs` `host_run` | Yes. A crossover's line must take its host's shift too, which neither of us had. |
| `capacity.rs` diamonds | No change of its own: right once `host_run` is |
| `wasm/edits.rs` `edge_pis` | Yes |
| `loops.rs` `extend_tracks` | Yes as a reader. No fault a player would meet, as its caller drops the step when the pieces can't join |
| `ghostLocal.test.ts`, `t6479_station_start` | Yes |
| R59 in landing 2 | Yes |
| Test names and the limit of 5 a row | Yes. Folding both halves back into one R6 row also saves a rule |
| `held-saves.mjs` on master | Covered by the landing agent |
| Station quote equals charge | Yes, and it decides where the code goes: inside the edit, not in the station tool |
| Asking Anita about the refusal first | Yes. It is not on T9's list |

Found in the second search, by neither before: `resolve` in `wasm/draw.rs`, `edgeHasShift` in `map/movePlan.ts`, and the drawing tool's speed leaking into station edits (`edit_cap`).
