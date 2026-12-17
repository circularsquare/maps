# T-6821 plan: fewer tracks off a wider loose end are laid at the wider count and narrow at their far end

**Call made mid-build, 12-17 15:36 (orchestrator, to t6821):** FYI from the orchestrator: t6318 (T-6318) also changes one line of sim/src/track/wasm/route.rs. Whichever of you lands second rebases over the other; no action needed now, just keep your route.rs edits where your plan puts them.

**Call made mid-build, 12-17 15:43 (orchestrator, answering t6821's question 1):** Orchestrator answer: (1). At a narrowed end all rails meet at one point, so linking every pair there is one junction, not crossing links; the plan's all-to-all stands. Teach off_track_in's non-branch arm to accept a linked pair only when both rails meet at the same point within MEET_M, sharing linked_fan's test rather than a second copy of it. t6150's full-mesh case (rails 4.5 m apart) must still be flagged: run its test and name it in your report. Say in the report that I6 changed and why. Question: "In carrying_on_from_a_narrowed_end_uses_the_narrower_count, drawing a double off a quad narrowed to 1 place links both double tracks to all 4 quad tracks (8 pairs, all 6 rails meeting at 1 point within MEET_M, as the plan specifies). Invariant I6 (conns.rs off_track_in) flags 4 of those pairs because its non-branch arm checks crosses and diag by rank without checking whether the linked rails actually meet at the same point (unlike its win.branch arm which uses linked_fan). Options: (1) teach off_track_in to allow linked pairs whose rails meet at the same point within MEET_M (preserving t6150 f"

**Call made mid-build, 12-17 16:28 (orchestrator, to t6821):** review findings: artifacts/trainworld/claude/t6821-review.md (Opus, VERDICT: FIX, 4 code findings, no plan change; screenshots PASS); fix them, run your full tests and report. Before reporting, rebase onto master (agent-tree.mjs rebase t6821; continue after resolving). Ask before changing a test's expected result, loosening a check or changing a rule; fix everything else and carry on.

**Settled by her 12-17 (a-2026-12-17-63, -59), overriding the plan's rule wording:** two rows, each under the 45-word limit. R66: "New tracks join old ones one to one, from the track you clicked or else the middle. Extra new tracks join the outermost one." R105 stays as its own row, reworded: "Carrying on from a wider end without clicking a track, the new stretch keeps that many tracks and narrows at its far end." So rows +0, -0. 8-to-7 shape: today's (two outer tracks on one side meet).

History: T-6820 (56a647301) landed a single-only Y (`carry_on`, `lay_y`, `y_length`, `lay_runs`' wider mode, R105).
The first T-6821 attempt (a Y for any count) was dropped (artifacts/trainworld/scratch/orchestrator/t6821-dropped.patch).

Read-only plan, 12-17, against master 77a95f789. Paths under `trainworld/sim/src/track/` unless they start with
`trainworld/`. Nothing built or run. Her model (12-17): "it's juts straight up 2 tracks. or like it's whatever the
bigger number is. so if we're taking 8 tracks to 7, it's just 8 plain segments, two of which happen to line up at the
end so that if u extended again it would extend as 7 ... they each extend the whole length of the segment." Still
standing: join all the wider tracks; same both ways and for every count; symmetric looking (3 -> 2 lopsided with the
centre lines aligned, a-2026-12-17-12); never cross a gap; a fresh click picks the nearer track and joins it alone;
the kind is "whatever is simpler" (here: the kind the player picked).

## 1. Model and invariant
**A stroke is laid with the largest of: the count drawn, and the width of each loose end it starts or ends on with no
track clicked. Where it ends narrower than it is (open ground at its drawn count, or narrower track), its own extra
tracks ease onto their neighbours there; placed track never moves. An end's width is how many places its tracks end
at.** The far-end merge is stored once, as the new piece's own track eases (written by `end_eases`, the writer every
other end ease uses); width is read from stored offsets when a stroke needs it, never stored.

Fewer -> more already is this rule: the drawn wider piece is the wider count, `bundle_widen` pairs it onto the
narrower end and `end_eases` bends its own end in. More -> fewer becomes the mirror: the same mapping (`fan_pairs`,
pulled out of `bundle_widen`) gives each extra track its neighbour, and the same `end_eases` path writes the bend at the
far end. One mapping, one ease writer, both directions, every count.

Why nothing simpler: a stroke laid at the drawn count must either move placed rails (Fable's option a, which breaks
goals Track 1 and 2) or add a piece the player didn't draw (the Y: length, kind, fit and two-Y questions). Laying
the drawn stroke wider answers all of those with what the player drew. The one new idea needed is "width": without
it, carrying on from a narrowed end would lay the wider count again (8 at 7 places, drawn as 7, would come out 8).

Representation of "two line up at the end": the far end's tracks keep separate ends, eased to the same place (as a
double drawn off a single meets it today). They are not joined to each other; there is nothing across to join to.
A later stroke from that end with no click sees width k and links each new track to every track at its place. A
wider stroke off a narrowed end (a double off a quad narrowed to one place) is fewer -> more onto those places: its
tracks fan onto the places by `fan_pairs` and its own near end bends in through the same moves (`end_target` can't
rank tracks that share a place, so the moves are explicit at both kinds of end).

**Rows: +0, -1.** R105 goes. R66 is reworded to cover both directions (no "except"):
- R66 old: "New tracks join tracks one to one, side by side around the clicked track (else the middle), across
  pieces; more fan onto the outer ones, fewer leave the rest free."
- R66 new: "Tracks join one to one around the clicked track (else the middle), across pieces; more fan onto outer
  ones; unclicked fewer at loose ends are laid as many, then narrow." (30 words. R57 and R69 were folded into R66 by
  T-6483, so "else the middle" and "across pieces" stay; "side by side" is dropped as implied by one to one around
  the clicked track.)
- R66 Code cell adds `net/conns.rs` `fan_pairs`, `Network::end_places`; `wasm/draw.rs` `carry_on`, `narrow_moves`;
  `wasm/route.rs` `route_op_as`, `bundle_ends`; `ends.rs` `end_eases`. Check cell adds the tests in section 6.

## 2. What the player will see
You have a double ending in open ground. You switch to single, start at the end without clicking either track (the
dot sits between them), and draw 500 m on. The ghost is a double: both tracks carry straight on the whole 500 m, and
over the last 80 m they bend in and meet at one point where you let go. You pay for 500 m of double. Draw on from
that point with single and you get a plain single; both tracks run into it. Delete that single and the double still
ends at a point; draw again and it carries on as a single again. Drawing the other way (open ground into the
double's end, single chosen) gives the same picture with the meeting point at your start.

8 -> 7: eight tracks carry on the whole length. Over the last 80 m the two outer tracks on one side meet, and the
other six shift half a track width toward that side, so seven places are left; carrying on from there gives seven
tracks. This is the same shape a 7-track segment gets today when you draw 8 off its end, mirrored. Quad -> double:
the middle two run straight, the outer two bend onto them. Quad -> single: all four meet in the middle.

Clicking one track at the end still carries on that track alone. A short stroke bends over its whole length if it
is under 80 m, with no gap and no refusal. A single between two double ends is just a double. A tight curve that a
single could take but a quad can't is refused as "curve too tight" when carrying on a quad (goal Track 4 lists it).
Compared with 8800 now: no 80 m Y piece to select separately, and the whole stroke is priced at the wider count.

## 3. Not asked for (out of the build until she says yes)
- 8 -> 7 and 4 -> 3 could instead have the middle two tracks meet, which is exactly symmetric; that would change
  today's 7 -> 8 and 3 -> 4 too, to match. Want that? (2 -> 1, 4 -> 2, 4 -> 1 are symmetric either way.)
- Idea: the price tag could say "laid as double" when the stroke is wider than the button picked. Worth adding?
- A loose end made of several pieces side by side (two singles ending at one node) keeps today's middle pick. Should it
  carry on at its full width too?

## 4. Places that change
- `net/conns.rs` `fan_pairs` (new, the dropped patch's helper minus its debug print): wide places to narrow places,
  narrow centred on the wide midpoint, core carries on in order, extras to the nearest, ties by `preferred_side`.
  `bundle_widen` calls it (no behaviour change). `Network::end_places(n)` (new): for a one-piece loose end, its
  tracks' slots grouped by end place (within `MEET_M`, as `end_target` meets), left to right looking out.
- `wasm/draw.rs` `carry_on`: drops its `k != 1` guard; returns all slots when the end has more tracks than `k` (now
  only when tracks share places). New `end_width(net, r, pick)`: `end_places` length for a one-piece loose end with
  no pick, no `r.ops`, no `bundle_end_beside`; else None. New `narrow_moves(piece data, w, targets, right_hand)`:
  `LaidEnds.moves` for each track at that end, by = its `fan_pairs` target place minus its own, in the piece's offset
  frame (as `net/spread/way.rs` writes moves). Targets are k places centred on the stroke at an open-ground end, or
  the end's own places when a wider stroke leaves a narrowed end. `preview_route`, `add_route`: every use of `tracks` after
  `route_op_placed` reads `self.route_tracks` (the laid count); `slot_ways` goes back to `pieces.first()`.
- `wasm/route.rs` `route_op_as`: right after `rb` resolves, `tracks` becomes the largest of the drawn count and
  `end_width` at each end; `quad` is false when that differs from the drawn count. After the aim/blend block sets the
  route pieces' offsets, for each open-ground end (`lift`) when laid > drawn, push `Op::Laid` with `narrow_moves` for
  the route piece end there. Player-set ways (`route_laid_ways`) are not passed to `push_pieces` when laid > drawn
  (the tracks take their ways from the end they continue, R68).
- `world/reroute.rs` `marked`: also copies `l.moves` from each `Op::Laid`. Today it drops them (moves were only
  ever filled straight into `covered`, world/ops.rs:288), so without this the narrowing is silently lost.
- `wasm/route.rs` `bundle_ends`: the carrying branch pairs on the route piece itself, no split, no new piece. It maps
  the route's k drawn tracks onto the end's places with `fan_pairs` (one to one when there are k places; a fan when
  fewer) and links each drawn track (one end id, `Join::Link`) to every track at its place. When there are fewer
  places than k, it also pushes `narrow_moves` for the route piece's near end with the end's places as targets. `carries`,
  `shifts`, `both`, `kinds`, `shared_length` go. `end_target_offs` keeps its `carry_on` midpoint.
- `wasm/route.rs` `part_route`: takes `lay_runs`' body back (one caller again), without `fan`/`wider`.

## Deletes
- `wasm/draw.rs` `y_length`; `lay_runs` (folded back into `part_route`); its `fan` and `wider` parameters and the
  zero-length direct-link branch (the 2 m gap bug).
- `wasm/route.rs` `lay_y`; the two-Y bookkeeping in `bundle_ends`; `y_length` import.
- `docs/track-rules.md` R105 row. Tests `a_single_links_both_tracks_directly_when_no_y_fits` and `check_y`.
- Kept from T-6820: the dropped dead-straight exception in `single_track_pick` stays dropped; the 13 fixtures'
  track picks stay (a pick still means only that track).

## 5. Readers (grep on master; owner in bold)
| Thing | Readers |
|---|---|
| **`carry_on`** draw.rs:935 | route.rs:1640 `end_target_offs`, route.rs:1935 `bundle_ends` |
| `y_length` draw.rs:949 | route.rs:2354, trackedit_tests.rs:168 (both go) |
| `lay_y` route.rs:2346 | route.rs:2049 (goes) |
| `lay_runs` draw.rs:573 | route.rs:2352 (goes), route.rs:2369 `part_route` (folded) |
| **`part_route`** route.rs:2360 | route.rs:2118, flyover.rs:368 |
| **`bundle_widen`** conns.rs:1154 | draw.rs:1001 `end_widen`, route.rs:2122 |
| `LaidEnds.moves` **ends.rs `end_eases`** | read ends.rs:377, :433; written net/spread/way.rs:358, world/ops.rs:288, new in `route_op_as` and `bundle_ends`; gathered from `Op::Laid` by world/reroute.rs:533 `marked` (must add `moves`) |
| `end_eases` | world/reroute.rs:432, world/load.rs:239, offset_tests.rs:65, spread_tests.rs:905 |
| **`route_tracks`** set route.rs:1311 | route.rs:1064, crossings.rs:430, getter draw.rs:476, quad_piece_tests.rs:51 |
| `tracks` in route_op_as | route.rs:1159 quad, :1162 r_min, :1204 aim, :1309 kind, :1367 push_pieces, :1455 link_ends, :1461 bundle_ends, :1469 pair_route_ends |
| `tracks` after route_op_placed | draw.rs:219, :221, :243, :280, :290, :312 (preview), :737 (add) |
| `route_laid_ways` | draw.rs:382 set, :676-680 push_pieces, :710; crossings.rs:396; stations.rs:603, :606 |
Docs: track-rules.md:81-82; track-and-service.md:286-292; ui-building.md:302; test-scenes.md:49; wiki/tracks.md:11, :24.

## 6. Tests (trackedit_tests.rs unless named; fixture `double_end` and `scenes::straight_on`)
Changed results are her 12-17 model (the Y becomes a whole-length wider stroke); no further ask for these five.
- `a_single_carrying_on_a_double_is_a_double_meeting_at_its_end` (replaces `..._joins_both_tracks`): both hands,
  built and planned, three headings, both drawing directions, and one stroke with a level change: one new 2-track
  piece continuing the old tracks one to one; old rails unchanged; the new rails meet within `MEET_M` at the open
  end; preview cost equals the same stroke drawn as a double; preview slot ways equal the laid piece's; undo restores.
- `a_single_carrying_on_a_quad_brings_all_four_together` (replaces the quad test).
- `fewer_carrying_on_more_narrow_like_more_drawn_off_fewer` (new): for (2,1), (4,2), (3,2), (4,3), (8,7), both hands:
  the carried stroke's far-end places equal, mirrored, the near-end places of an n stroke drawn off a k end.
- `carrying_on_from_a_narrowed_end_uses_the_narrower_count` (replaces `a_short_single_keeps_the_y...`): the next
  unclicked single is a 1-track piece linked to both tracks; delete it, the double's rails are unchanged; redraw,
  same. Also a 12 m stroke: laid, rails meet at its end, every joined pair within `MEET_M`. Also a double drawn
  unclicked off a quad narrowed to one place: a 2-track piece, each track linked to all four, its near-end rails
  meeting the point within `MEET_M`, the quad's rails unchanged.
- `a_single_between_two_double_ends_is_a_double` (replaces `..._equal_ys_or_direct_links`), gaps 120, 15, 8 m.
- `a_single_from_a_clicked_track_joins_only_that_track` stays as is.
- Setup only (the game's way, no expected result changes): conns_tests.rs `t6150_a_wider_end_meets_a_narrower_one_in_a_fan`,
  join_tests.rs `three_to_two`, tests/scenes.rs `chain_routes` (the `wx > xm` leg): draw the narrower piece first
  and the wider into it, as `chain_routes` already does for `my > ye`.
- Stop rules: if the narrowed end's `end_places` count is not k in `carrying_on_from_a_narrowed_end...`, stop and
  report; don't widen the tolerance. Any other test whose expected result (not setup) changes: stop and ask with
  the test, expected, got.

## 7. Edit time, derived state, goals
- No whole-world scan; `end_places` reads one node's one piece. A carried preview sketches once fewer than master
  (no Y cut trial). No benchmark needed; the T-6820 hover figure was for the Y path, which goes.
- Derived state: none. The merge is the new piece's stored eases; width is read from them.
- Goals: none made less true. Track 1, 2: nothing placed moves. Track 3: the 2 m gap goes. Track 4: only listed
  refusals (curve too tight, money). Track 8: one row fewer.

## 8. Production files
- trainworld/sim/src/track/net/conns.rs#fan_pairs#bundle_widen#end_places
- trainworld/sim/src/track/wasm/draw.rs#carry_on#end_width#narrow_moves#y_length#lay_runs#preview_route#add_route
- trainworld/sim/src/track/wasm/route.rs#route_op_as#bundle_ends#lay_y#part_route
- trainworld/sim/src/track/world/reroute.rs#marked
- trainworld/sim/src/track/wasm/trackedit_tests.rs#*
- trainworld/sim/src/track/wasm/conns_tests.rs#t6150_a_wider_end_meets_a_narrower_one_in_a_fan
- trainworld/sim/src/track/wasm/join_tests.rs#three_to_two
- trainworld/sim/src/track/wasm/tests/scenes.rs#chain_routes
- trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md, trainworld/docs/ui-building.md,
  trainworld/docs/test-scenes.md, trainworld/wiki/tracks.md (read/ rebuilt at landing)
- Changelog: replace unreleased c747 (`tools/changelog.py`, `--note supersedes c747`): "Switching to fewer tracks
  while drawing on from the end of double or quad track now carries on with all of its tracks, which come together
  at the far end." No in-game strings.

## 9. Done
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, then
`node trainworld/checks/gates.mjs --change feature`. Budget row "Trip figures, sim", plus one game run on the
builder's Vite with a screenshot each of single off a double and double off a quad (ghost and laid), for her Test.

## 10. Estimate and builder
About 90 minutes (85 plus the near-end fan and `marked`), Gemini Neon, one landing. From T-6820 (Sonnet 32 min plus Astra 10) and the dropped attempt (Astra
43 min, mostly fighting the Y's cut): this is mostly deletion, four small functions and five rewritten tests.

VERDICT: simplest
