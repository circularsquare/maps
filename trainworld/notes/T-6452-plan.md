# T-6452 plan: track drawn between two tracks runs from one to the other, no sideways jump

**Review calls 12-14 (from artifacts/trainworld/claude-reviews/t6452-code.md & t6452-code2.md):**
1. Rescale on reshape (replaces folding 2+ tracks in `end_eases`): `Tracks::rescale_eases(old, new)` shared by `net/move_plan.rs` and `wasm/edits.rs` (`reshaped_inner` / `set_edge_pis` and `move_nodes_op`), so reshaping a piece never changes an ease's value at either end and no end owes; `ends.rs` `end_eases` restores master's `if n == 1` guard on the fold. Case 7 also asserts joint headings and middle offset against the stroke blend.
2. `route.rs` `end_target_offs`: a junction end aims at the rail `link_ends` / `bundle_pick` / `nearest_pairs` will join — the pick when present (also when its piece points away), else the track nearest the leaving side skipping `Join::Loose` as `conns.rs:1162` does; Cases 4 and 6 assert the end lies on the exact rail the join chose.
3. `lateral.rs` + `save/decode.rs` / `save/encode.rs`: widen `TrackEase` `pos` and `len` to `i64` (save already writes i64/u64 varints, no format change).
4. Non-blocking carried over: carry over `t6422`'s `slope_change` check over the whole stroke, assert the clicked rail passes near `(1800, -40)`, and comment why `t6233` part 2 resets `off`. Finding 4 and Add beside left alone.

**Check2 folded in (from notes/T-6452-check2.md, Neon, PASS WITH FIXES):**
1. Keep master's constant-shift path when `aim[0] == aim[1]` (open ground / same-offset strokes, zero blend slope), and use the `shift = 0` + moved-clicks + `Shape::Smooth` `TrackEase` path only when `aim[0] != aim[1]`.
2. Trackless nodes (`r.dirs.is_empty()`) and the `Join::Auto` straight-off-a-bare-double case (`single_track_pick` lines 1679-1686) aim at `0.0`, never refuse; only apply nearest-track fallback / refusal when a node with tracks still fails to resolve.
3. Move clicks on the drawn polyline `[sa, ...pis, sb]` via `on_track` (not `[ra, ...pis, rb]`).
4. Compute `route_end_targets` before `tram_ends` and pass the same endpoints and clicks (`sa`/`sb` when constant-shifted, `ra`/`rb` + moved clicks when blended) into `tram_ends`.
**Her call 12-14 (replaces E36):** "i still dont really understand why e36 is necessary. can we possibly eliminate it? i feel like a branch should be fine to draw to cuz u can just arbitarily pick? and a tram street... i feel like it should just work". No E36 row and no ramp-or-shift fallback: every end aims at a track (at a junction, the one nearest the click; a tram street's track like any other; open ground copies the other end). An end that still has nothing to aim at is a stop-and-report case, not a fallback. R6's new wording is hers ("r6 looks fine").

**Design round 12-14 (from artifacts/trainworld/claude-reviews/t6452-diag.md):** the first model (centre line = the
drawn line moved back by a blend that is straight end to end) was wrong. Tilting the centre line by atan(gap/length)
at a node moves each rail end off x gap/length along the track (0.20 m on slot 0, 0.28 m on slot 1 in the fixture);
not tilting it kinks the rail by 1.15 deg. **Withdrawn:** the 01:45 call that had `end_bearing` and `check_node_with`
add the blend slope; it only hid the error from NodeHeading. **Replaced by:** the model below, where the centre line
leaves every node along its node heading and the blend is flat at both ends, so NodeHeading passes on master's
`end_bearing`, untouched.

**Rule row (docs/track-rules.md), as she will read it:**
- Old R6: "New track tapers smoothly, else shifts sideways, else is refused, blending two offsets across the whole
  piece for singles or bundles narrower than both ends."
- New R6: "Track you draw from one track to another starts on the track you picked, ends on the track you reach, and
  follows the line you drew between them." No E36.

Read-only plan, against master f217550d5. Paths under `trainworld/sim/src/track/` unless they start with `docs/`,
`wiki/` or `notes/`. Her 12-13: "i feel like we should not be having sideways jumps at all." DECISIONS Track 12-13
(a-50/-51): new track acts as if stored as single tracks, from its real start to its real end.

## What the code does today
`wasm/route.rs` `route_op_as` asks `route_end_targets` for **one** shift for the whole stroke, designs the drawn line
from `on_track(ra, shift)` to `on_track(rb, -shift)`, moves it back by that constant (`moved_left`) into the stored
centre line and stores the shift in `TrackRec::off`. Whatever an end still lacks, `ends.rs` `end_eases` lays as a
ramp (T-6422: smoothstep, 80 m, 160 m for 12 m). Ends on different off-centre lines, ends with no readable target,
tram leads, the two-pair quad and Add beside all get shift 0, so their start ramps off the picked rails toward the
centre line. In her Discord case (double off an 8-track's lower pair, -12 m, to a centred double) the start is in
line and the far end owes 12 m: the double runs parallel 12 m off the line between the nodes, then makes an S over
the last 160 m. The fault in every case: **one shift shared by two ends that want different offsets.**

## Simplest model and invariant
- **Invariant (I-6452):** the stored centre line runs from node to node leaving each node along that node's heading,
  exactly as a stroke between two centre-line ends would. Each track's offset from it moves once, as one smoothstep
  over the whole stroke, from the rail it joins at the start to the rail it joins at the end; flat at both ends, so
  each rail starts on its joined rail, in line with it (R5), with no end left owing anything.
- **Stored once:** per track key, per piece, one `Shape::Smooth` `TrackEase`: the stroke-wide smoothstep, sliced to
  the piece the way a split slices a record (pos `[-s0, L - s0]`, len `[L, L]`, d = each end's target minus the
  stored base; L the stroke's centre-line length, s0 the piece's start along it). `off` keeps the start target in cm
  as now; the record carries the cm remainder at 0.1 mm. Nothing else is stored or derived.
- **Ends:** each end aims at its own rails: `end_target_offs`' value (the joined rail for a single, the picked
  tracks' midpoint for 2+), open ground copies the other end (both open: 0). Her 12-14: a junction end takes the
  track nearest the click; a tram street end aims like any track (no `tram_leads` skip). Station push as today.
- **Clicks:** the centre line is laid from the two nodes (shift 0, so each end's lead-in leaves along its node
  heading) through each click moved back by the blend at that click's share of the drawn line's length. That is
  today's fallback path (`lay_verts` from the pinned nodes with moved clicks), made the only path. A click is never
  on the track exactly even today (the track rounds the corner on its arc); the rail passes the corner's arc within
  the blend's slope times the click's chainage error (a few cm on a 600 m stroke).
- **Why nothing simpler:** a straight blend can't be both exact at the ends and kink-free (the diagnosis); a stretched
  end ramp (T-6422, T-6414 L2) keeps the jump at one end of a several-piece stroke; picking the bundle pair in line
  with the far track overrides the player's pick (precedence 1). Moving the whole drawn line by a smoothstep tilts the
  first leg (the worker measured 0.0125 rad with `lead_a` 150 m out); laying from the nodes doesn't move the leads.
- **The lie:** speed limits read the centre line, so the blend's own bend (at most 6 x gap / length^2) isn't charged.
  Today's ramps have the same lie over 80-160 m; a whole-stroke blend is never sharper than today's ramp on the same
  piece.
- Rule rows: R5, R4 (profile on the track's own record), R7 (stroke record sliced per piece), R3 (`end_eases` leaves
  records that owe nothing), R9 (nodes, headings), R6 (rewritten), precedence 1 over 4.

## Changes
- **wasm/route.rs `route_end_targets`:** returns both ends' targets `[f64; 2]` (open ground copies the other) and the
  push. The "differ give 0" match goes. Also called when `tram_leads` is set.
- **wasm/route.rs `end_target_offs`:** where it returns None today (node of three or more ways, several pieces picked
  out of order), it takes the track nearest the click (`pick_at`, else the route's first point). Still None after
  that: the stroke is refused with the existing join issue, and the worker stops and reports the shape.
- **wasm/route.rs `route_op_as`:** the centre line is laid once from `ra`, `rb` with shift 0 through the moved clicks
  (`moved_left` on the clicks only); the constant `moved_left` of the whole line and its `moved_ok` end checks go.
  `route_shift` holds the two aims. The record write runs whenever the targets differ by more than `end_eases`'
  `owes` test, outside `if cm != 0`, per piece in its own a-to-b direction. Quad two-pair and Add beside keep their
  own laying (they never call `route_end_targets`).
- **wasm/draw.rs `moved_left`:** takes `[d_first, d_last]`, each vertex moved by the smoothstep at its share of the
  polyline's length. Readers: the clicks in `route_op_as`, and `preview_route` putting `verts`/`shape` on the track
  line for labels.
- **wasm.rs** `route_shift: [f64; 2]`; `route_op_at` and crossings.rs `drawn_added_track` reset it to `[0.0; 2]`.
- **ends.rs `end_eases`:** a key that owes nothing at either end is skipped, no fold, no re-lay (else the single's fold
  rewrites the stroke record). The "stack on a record reaching past the other end" rule goes with E36: no new stroke
  owes anything.
- **net/derive.rs `end_bearing`, net/validate.rs `check_node_with`:** back to master.
- Docs: track-rules R6 as at the top (Code: `wasm/route.rs` `route_end_targets`, `end_target_offs`, `route_op_as`;
  `wasm/draw.rs` `moved_left`; Check: the new test, `t6233_single_between_tracks_runs_straight`). track-and-service.md
  "On the track's line" (:289-297) and the `route_end_targets` sentence (:1121). wiki/tracks.md :5 (the "about 80 m"
  goes). DECISIONS Track 12-14: each end aims at its own rails, centre line from the nodes, one whole-stroke smoothstep;
  supersedes T-6422's "Not chosen", T-4727's one constant offset (crossings are found on rails since T-6416) and
  T-6396's ease at the plain end; the straight blend was tried and dropped (rail ends off by off x gap/length).

## Tests
- **New, wasm/connect_tests.rs `t6452_a_stroke_lays_each_track_as_a_single_would`**, t6422's fixture (8-track 0-1500,
  double 2100-4000, `set_route_join` on the lower pair), straight and with one click at (1800, -40). It must show:
  - **as single tracks:** a reference world draws two singles instead, slot 0's from the -10 rail to the far +2 rail
    and slot 1's from -14 to -2, through the same click moved by that slot's place (+2, -2). Each double rail and its
    single lie within 1 cm (the `off` grid) of each other, measured both ways: every 5 m sample of one rail to the
    closest point on the other's polyline, then the other way round, so a rail too short or too long fails;
  - each rail starts on its bundle rail and ends on its far rail within 1 mm, at the joined rail's heading within
    NodeHeading's `HEADING_TOL`, and the edit raises no NodeHeading issue;
  - each rail's offset from the centre line moves monotonically from start to end target; per key one Smooth record,
    equal in value across the click's inner joint; no ramp from `end_eases`.
  - Third case: a single off a quad's +6 m track to a centred single (t6396's second fixture), the same end and
    monotone checks. Fourth: a single drawn into a node where three ways meet, near one of its tracks: it ends on that
    track (her 12-14). Fifth: a tram route with one click off one track of a tram double: both ends on their rails.
- **The distance helper:** the test's `max_dist_to` (nearest sample) becomes closest point on the reference polyline,
  both ways. Move `polylines_tests.rs` `seg_dist`/`dist_to` (:114, :121) into `wasm/tests/util.rs` (`test_util`) and
  use it from polylines_tests.rs and the new test; `offset_tests.rs:1221` `point_to_polyline_dist` switches to it too,
  so one copy is left.
- **Expected to change** (rewrite to I-6452 at the original tolerances, 1e-3 m along the rail and 1e-6 at stored rail
  ends; the worker's loosening to 2e-3 and 1e-4 is reverted): offset_tests.rs `t6396_...`, `t6397_...` pinned case,
  `t4727_no_join_point_and_a_bare_node` (:238: now 2 m at the start, 0 at the bare node), and `t6233`'s part 2
  (:659-676, its injected `delta` assumes `off` None). `t6233`'s part 1 should pass at its original 1e-9 now that
  nothing moves its lead-in; if it doesn't, stop and report the figure. connect_tests.rs `t6422_...` is deleted.
- **Stop rules:** untouched or stop and report: `t4727_a_single_off_one_track_of_a_double_runs_straight_on_its_line`,
  `t5400_clicked_track_anchor_invariant`, every `t6433_*` and `t6414_*`, `t6070_old_station_ends_lose_the_push_on_load`,
  save/tests.rs :1947, every NodeHeading test. Any other moved expectation: stop.

## Readers, from a search
- `route_end_targets` (wasm/route.rs:1708): route.rs:1214 only. `end_target_offs` (:1732): :1715 only.
- `tram_leads` (route.rs:1206): :1214 (the skip that goes), :1230 (leads, kept).
- `route_shift` (wasm.rs:193, init :446): set route.rs:1217; reset route.rs:115, crossings.rs:547; read draw.rs:227-232;
  doc tracks.rs:133.
- `moved_left` (draw.rs:853): draw.rs:231, :232; route.rs:1270; import route.rs:7. `on_track` (draw.rs:839): route.rs:1224,
  :1225 (the aims go to 0 for the centre line; kept for the preview's track line).
- `end_bearing` (net/derive.rs:410): derive.rs:362, wasm/draw.rs:41, world/remap.rs:407, merc_tests.rs:314 (all read
  master's bearing again).
- `end_eases` (ends.rs:199): world/reroute.rs:407, world/load.rs:222; offset_tests.rs:666, :2340, :2396, :2429, :2478;
  spread_tests.rs:1497, :1584, :1630, :3656; save/tests.rs:1947.
- Distance helpers: polylines_tests.rs:114 `seg_dist`, :121 `dist_to`; offset_tests.rs:1221 `point_to_polyline_dist`;
  lane_preview_tests.rs:135 `dist_to_rails` (3-D, left alone); trace.rs:413 and diagram.rs:2746 are production copies,
  out of scope.

## Deletes
- `route_end_targets`' "differ give 0" case and the `tram_leads` skip; `route_op_as`' whole-line `moved_left` and its
  `moved_ok` checks; the worker's `end_bearing`/`check_node_with` blend slope; `t6422_...`; `max_dist_to`; the copies of
  the distance helper; the docs' "Two different off-centre lines ... keep the base on the centre line" and "about 80 m".

## The worker's tree t6452: what stays
- Stays: `route_end_targets` returning two targets; `route_shift` as a pair and its resets; the record write outside
  `if cm != 0` (shape becomes Smooth, same pos/len slicing); `moved_left` taking two ends (weights become smoothstep,
  used on clicks and the preview only); the `end_eases` skip for keys owing nothing (ends.rs:80-102 in the tree); the
  doc, wiki and DECISIONS edits, reworded to the smoothstep; the new test's fixture.
- Goes: the whole-line move with the straight blend in `route_op_as`; the `end_bearing`/`check_node_with` change; the
  loosened tolerances; `max_dist_to`.

## What the player will see
Drawn between two tracks that aren't in line, the track starts in line with the tracks you picked, makes one gentle
sideways move spread over the whole length you drew, and arrives in line with the tracks it joins. In her case the
double leaves the lower pair and drifts 12 m across the full 600 m onto the far double: no parallel run 12 m off, no
S squeezed into the end. A double between two bundles' off-centre pairs no longer bends toward the middle at its start.
A single off a quad's outer track no longer bends back over the last 80 m. Drawing into a junction joins the track
nearest your click; a tram route off a street track joins it like any track. Track on open ground, track already in
line, laid track and saves look as before. No new player text. Changelog: one raw item, area track, `--fix`.

## Not asked for
- Idea: when the pointer is between two pairs of a bundle, offer the pair in line with the far track first, so the
  stroke needs no sideways move at all. Worth a task?

## Edit time and derived state
- Edit time ok: one pass over the clicks and the new pieces; no scans, no whole-save work.
- Derived state: none; the blend is stored once per record when laid.

## Production files
- trainworld/sim/src/track/wasm/route.rs#route_end_targets#end_target_offs#route_op_as#route_op_at
- trainworld/sim/src/track/wasm/draw.rs#moved_left#preview_route
- trainworld/sim/src/track/wasm.rs#TrackApi
- trainworld/sim/src/track/wasm/crossings.rs#drawn_added_track
- trainworld/sim/src/track/ends.rs#end_eases
- trainworld/sim/src/track/net/derive.rs#end_bearing, trainworld/sim/src/track/net/validate.rs#check_node_with (revert)
- trainworld/sim/src/track/tracks.rs#TrackRec (doc)
- tests: wasm/connect_tests.rs, wasm/offset_tests.rs, wasm/polylines_tests.rs, wasm/tests/util.rs
- trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md, trainworld/wiki/tracks.md, trainworld/DECISIONS.md

## Done command, budget, builder, estimate
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, `node trainworld/checks/gates.mjs --change fix`.
- Budget "Trip figures, sim" without `--full`. The orchestrator takes one 8800 screenshot of her shape after landing.
- Builder: Gemini Neon, resumed in tree t6452. Estimate **60-75 min** from its current diff (the route and record
  parts exist; the change is laying from the nodes, the smoothstep, the end picks for junction and tram, the helper and
  the test rewrites). Similar: T-6396 68 min, T-6397 57 min, T-6422 48 min, T-6433 97 min, launch to landing.

VERDICT: simplest
edit time ok
derived state: none
visible: track between off-line tracks starts and ends in line and makes one gentle move over its whole length; the
single-off-a-quad 80 m bend goes; junction and tram ends join the nearest track
gaps: the blend's bend isn't charged in speed limits (never sharper than today's ramps); a click is passed within a few
cm, as a corner arc already is; the two-pair quad and Add beside keep their own laying
