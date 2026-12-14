# T-6452 plan: track drawn between two tracks runs from one to the other, no sideways jump

**Her call 12-14 (replaces E36):** "i still dont really understand why e36 is necessary. can we possibly eliminate it? i feel like a branch should be fine to draw to cuz u can just arbitarily pick? and a tram street... i feel like it should just work". No E36 row and no ramp-or-shift fallback: every end aims at a track (at a junction, the one nearest the click; a tram street's track like any other; open ground copies the other end). An end that still has nothing to aim at is a stop-and-report case, not a fallback. R6's new wording is hers ("r6 looks fine").

**Orchestrator call 12-14 01:45 (worker question):** the stored centre line's tilt (atan(gap/length), 1.15 deg for 12 m over 600 m) failed NodeHeading (HEADING_TOL 0.003 rad). Fix: `end_bearing` and `check_node_with` read the rails' bearing at the node, including the piece's stored Linear blend slope; HEADING_TOL and NodeHeading stay as they are for every piece. No relaxed check.

**Rule rows (docs/track-rules.md), as she will read them:**
- Old R6: "New track tapers smoothly, else shifts sideways, else is refused, blending two offsets across the whole
  piece for singles or bundles narrower than both ends."
- New R6: "Track you draw from one track to another starts on the track you picked, ends on the track you reach, and
  follows the line you drew between them."
- New E36 (exception to R6): "When an end can't follow your line onto its track (a junction of three ways, a tram
  street), the track bends onto it smoothly, else moves over, else isn't built."

**Check folded in (orchestrator, 12-14, from notes/T-6452-check.md item 5, Neon, PASS WITH FIXES):** t6233 moves to
the expected changes (its second half, and the 1 mm vertex grid on the flat lead-in); `end_eases` never strips or
folds a stroke record whose ramp reaches past the piece's other end, the E36 ramp stacks on it; the record write runs
whenever the two end targets differ, outside `if cm != 0`; E36's Check is a new case with a real no-target end. Her
words settle the single-off-a-quad question: the 80 m bend goes ("i feel like we should not be having sideways jumps
at all").

Read-only plan, written 12-14 against master f217550d5. Nothing was run; nothing on 8800 was looked at (a planner
can't play), so "what the player sees" below is read from the code. Paths are under `trainworld/sim/src/track/`
unless they start with `docs/`, `wiki/` or `notes/`. Her 12-13 (a-2026-12-13-141): "what is a sideways jump? i feel
like we should not be having sideways jumps at all." DECISIONS Track 12-13 (a-2026-12-13-50/-51): new track acts as
if stored as single tracks, straight from its real start to its real end.

## What the code does today, and the task's premise
`wasm/route.rs` `route_op_as` asks `route_end_targets` for **one** sideways shift for the whole stroke, then designs
the drawn line from `on_track(ra, shift)` to `on_track(rb, -shift)`: both ends are moved by the same amount. It moves
that line back by the same constant (`moved_left`) to get the stored centre line, and stores the shift as every
record's `TrackRec::off`. Whatever one end then still lacks is laid afterwards by `ends.rs` `end_eases` as a ramp
(T-6422: smoothstep, 80 m, 160 m for a 12 m gap). `route_end_targets` picks the shift like this:
- an end on open ground sets nothing; an end whose rails' midpoint is the node's centre line (within 5 mm) sets nothing;
- an end with no readable target (`end_target_offs` None: a node with three or more ways, several pieces picked out
  of order, nothing matching) counts as the centre line, 0;
- two ends that both set a value and differ give 0; the 4 button's two-pair quad, Add beside and tram street leads
  skip it (0).

So the piece's **start is off the joined track** in exactly these cases: both ends off-centre on different lines;
the start has no readable target; quad, Add beside, tram leads. Then the drawn line starts on the source's centre
line and `end_eases` ramps the start from the picked rails onto it.

**Her Discord case is not one of them.** A double off the 8-track's lower pair (-10 and -14, midpoint -12) to a double
centred on its node: the far end sets nothing, so the shift is -12, the start is already in line, and the 12 m is
owed at the **far** end. Today the player sees, step by step: (1) the double leaves the lower pair in line, no jog;
(2) it runs parallel to the straight line between the two nodes, 12 m to the side of it, wherever the pointer went;
(3) over the last 160 m it bends 12 m sideways in an S onto the far double. Step 3 is the sideways jump; step 2 is
why the drawn path and the laid track disagree. The fault in both kinds of case is the same: **one shift shared by
two ends that want different offsets.**

## Simplest model and invariant
- **Invariant (I-6452):** every track of a stroke runs from the rail it joins at its start to the rail it joins at
  its end, along the drawn line: the stroke's offset from its stored centre line goes evenly (straight, in stroke
  chainage) from the start's offset to the end's, stored once on each track's own record. No end owes anything, so
  `end_eases` lays no ramp for it. That is "stored as a single track from its real start to its real end".
- Each end's offset is its own target: `end_target_offs`' value as it already reads it (the joined rail for a single,
  the picked tracks' midpoint for 2+, R57/R69), 0 where it has none, and an end on open ground copies the other
  (both on open ground: 0). Station push stays as today (one number, nonzero only when the other end is free).
- The drawn line is designed from `on_track(ra, aim_a)` to `on_track(rb, -aim_b)`, so it passes through every click
  and ends on the far rails. The stored centre line is that line moved back by the same straight blend (per vertex,
  by its chainage fraction), so it still starts and ends on the nodes (R9).
- **Why straight, not smoothstep:** a straight blend moved off a straight leg is still straight, so the rails are the
  drawn line exactly on straights (a smoothstep sampled only at the vertices leaves the rails up to a tenth of the
  gap off the drawn line between them, and would fail t6233's monotone check by about 3 mm). The cost is invisible:
  the stored centre line meets the joined piece at an angle of at most atan(gap / stroke length) (1.1 degrees for 12 m
  over 600 m); the rails are tangent there.
- **Why nothing simpler:** a longer ramp (T-6422's rule stretched to the whole piece, T-6414 L2) still aims the drawn
  line at a point 12 m off the far track, so the track leaves the pointer's path and a stroke of several pieces jumps
  in its last piece. Choosing the bundle pair in line with the far track would remove the gap only by overriding the
  player's pick (precedence 1). Storing the profile in `off` alone can't hold two ends.
- Rule rows: R5 (start exactly at the clicked end, finish exactly on the rail joined), R4 (the profile lives on the
  track's own record), R7 (a stroke-wide record sliced per piece, as a split slices one), R3 (the `end_eases` guard
  below stops a re-lay of records that owe nothing), R6 (rewritten), precedence 1 over 4.

## Changes
- **wasm/route.rs `route_end_targets`:** returns both ends' targets (`[f64; 2]`, a free end copying the other) and the
  push. The "two values that differ give 0" match goes. `end_target_offs` is unchanged.
- **wasm/route.rs `route_op_as`:**
  - `lay_verts` takes the two aims (target plus push): `sa` from aim a, `sb` from aim b; `widen` is the larger aim.
  - The move back is `moved_left` with `[-aim_a, -aim_b]`; the end-on-node and lead-collapse checks stay. The fallback
    re-lay from pinned nodes moves its clicks by the same blend (there the rails meet the joint at the blend's slope,
    the T-6397 squeezed-lead case only).
  - `route_shift` is set to the two aims.
  - The record write (the `cm` loop): `off` = the slot default plus the start target rounded to cm, as now. Separately,
    and outside `if cm != 0` (cm is 0 when drawing from centred track into an off-centre pair), whenever the two
    targets differ by more than `end_eases`' own `owes` test (1e-4 m), each piece also gets one `Shape::Linear` `TrackEase` per key covering the whole stroke, shifted
    to that piece's start chainage (pos `[-s0, L - s0]`, len `[L, L]`, d = each end's target minus the stored base, so
    the cm rounding is carried at 0.1 mm), L the stroke's centre-line length. Check each piece's own a-to-b direction.
- **wasm/draw.rs `moved_left`:** takes `[d_first, d_last]` and moves each vertex by the straight blend at its fraction of
  the vertex polyline's length (radius kept concentric with that vertex's own amount). `preview_route` moves `verts`
  and `shape` back onto the track line with the two `route_shift` values.
- **wasm.rs** `route_shift: [f64; 2]` (field and init); **wasm/route.rs `route_op_at`** and **wasm/crossings.rs
  `drawn_added_track`** reset it to `[0.0; 2]`.
- **ends.rs `end_eases`:**
  - A key that owes nothing at either end (its existing `owes` test, before the single's fold) is skipped: no fold,
    no re-lay. Without it the single's fold rewrites the stroke record as its own smoothstep.
  - A record whose ramp at an end reaches past the piece's other end (a slice of a stroke of several pieces: end b's
    `pos[1] - len[1] < 0`, end a's `pos[0] + len[0] > len`) is never stripped (`kept.d[w] = 0`) or folded; an owed E36
    ramp is laid on top of it, its `d` read from the full value there as now. Stripping it would drop the piece's
    value at the inner joint and open a jump against the previous piece. A one-piece stroke's record reaches exactly
    to the other end and keeps today's handling (stripping its far term leaves the near end's value unchanged).
- **lateral.rs `Shape::Linear` doc:** also a stroke's even blend between its two ends. **tracks.rs** `TrackRec::off`
  doc: names the two-end blend instead of `route_shift`.
- **docs/track-rules.md:** R6 and E36 worded as at the top. R6 Code: `wasm/route.rs` `route_end_targets`,
  `route_op_as`; `wasm/draw.rs` `moved_left`; Check: the new test, `t6233_single_between_tracks_runs_straight`. E36
  Code: `ends.rs` `end_eases`, `lateral.rs` `ramp_lens`, `fits`; Check: the new test's E36 case (below).
- **docs/track-and-service.md:** "On the track's line" (:289-297) and the `route_end_targets` sentence in "Into a wider
  end" (:1121): the stroke blends from start to end; "Two different off-centre lines ... keep the base on the centre
  line" goes.
- **wiki/tracks.md** :5: a single carrying on from one track of a double starts on that track and runs along the line
  you drew to the track it joins (the "about 80 m" goes).
- **DECISIONS.md** Track, top: 12-14 (T-6452, her "no sideways jumps at all"): each end aims at its own rails and the
  stroke blends evenly between them; supersedes T-6422's "Not chosen: routing from the real start to the real end",
  T-4727's one constant offset (its flat-crossing worry is gone since T-6416 finds crossings on rails) and T-6396's
  ease at the plain end. Ramps stay only for ends with no target.

## Tests
- **New, wasm/connect_tests.rs `t6452_a_stroke_between_rails_lays_the_rails_a_single_would`**, copying t6422's fixture
  (8-track 0-1500, double 2100-4000, `set_route_join` on the lower pair). Reference world: the same, but the start is a
  double centred on y = -12 ending at 1500 (in line with the lower pair). It must show, for a straight stroke and for
  one with a click at (1800, -40):
  - each new rail, sampled every 5 m, lies within 1 cm (the `off` grid) of the reference world's rail;
  - each rail starts on its bundle rail and ends on the far rail within 1 mm (R5);
  - the new pieces hold no ramp from `end_eases`: per key one Linear record, values equal across the inner joint.
  - Third case, a single off a quad's outer track to a centred single (t6396's second fixture) against a reference
    single that ends at y = 6: the same rail check.
  - Fourth case, a stroke of two pieces (one click) whose far end has no rail to aim at (E36): a tram route with one
    clicked corner off one track of a tram double's loose end (`tram_leads` gives no target); if that shape doesn't
    reach `end_eases` with an owed end, a single into a node where three or more ways meet. It must show the end
    meets its rail within 1 mm on a Smooth ramp of at least `EASE_M`, and the two pieces' rails meet at the inner
    joint within 1 mm (the stacking rule). If neither shape gives an owed no-target end in two tries, stop and report.
- **Expected to change** (they pin the jump this task removes; rewrite to I-6452, don't loosen): offset_tests.rs
  `t6396_...` (`check` holds the offset to len - 80), `t6397_...` pinned case (same, both pieces),
  `t4727_no_join_point_and_a_bare_node` (:238 "on its centre line": now 2 m at the start, 0 at the bare node).
  `t6233_single_between_tracks_runs_straight`: part 1's monotone check allows `moved_left`'s 1 mm vertex grid
  (`QUANT`) instead of 1e-9, since the flat lead-in now comes from moved vertices; part 2 (:659-676) injects its
  `delta = [2, 0]` ramp assuming `off` None and a flat centre line, so it rebuilds that setup on the new base (`off`
  200 plus the stroke record) and still shows a later ease keeps the rail monotone from 2 m to the target.
  connect_tests.rs `t6422_a_double_off_a_bundle_eases_like_a_single` is deleted (replaced by the new test).
- **Stop rules:** these pass untouched, or stop and report with the test, what it expected and what it got:
  `t4727_a_single_off_one_track_of_a_double_runs_straight_on_its_line`,
  `t5400_clicked_track_anchor_invariant`, every `t6433_*` and `t6414_*` in spread_tests.rs,
  `t6070_old_station_ends_lose_the_push_on_load`, save/tests.rs :1947. Any other test whose expectation moves: stop.

## Readers, from a search
- `route_end_targets` (owner wasm/route.rs:1708): route.rs:1214 (`route_op_as`) only.
- `end_target_offs` (route.rs:1732): route.rs:1715 only; unchanged.
- `route_shift` (field wasm.rs:193, init :446): set route.rs:1217; reset route.rs:115, crossings.rs:547; read
  draw.rs:227-232; doc tracks.rs:133.
- `moved_left` (owner wasm/draw.rs:853): draw.rs:231, :232; route.rs:1270; import route.rs:7.
- `on_track` (draw.rs:839): route.rs:1224, :1225; signature unchanged.
- `drawn` / `shift` locals in `route_op_as`: route.rs:1216-1217, :1260, :1269-1270, :1306, :1394-1410.
- `end_eases` (owner ends.rs:199): world/reroute.rs:407, world/load.rs:222; offset_tests.rs:666, :2340, :2396, :2429,
  :2478; spread_tests.rs:1497, :1584, :1630, :3656; save/tests.rs:1947.
- `Shape::Linear` (owner lateral.rs:41): lateral.rs:52, :102, :318, :357, :378; save/tests.rs:1761, :1763.

## Deletes
- `route_end_targets`' "ends disagree give 0" case and its `TOLERANCE_M` "sets nothing" test (an end's value is used
  as it is).
- connect_tests.rs `t6422_a_double_off_a_bundle_eases_like_a_single` (its far ramp no longer happens).
- docs/track-and-service.md: "Two different off-centre lines or an end at a node with no track keep the base on the
  centre line"; the wiki's "about 80 m".

## What the player will see
Track drawn between two tracks that aren't in line goes where it was drawn: it leaves the picked tracks in line with
them, passes through every clicked corner, and meets the far tracks head-on. In her case the double leaves the lower
pair, curves gently across at the design speed's radius, and joins the far double, with no stretch running parallel
12 m off and no S at the end. A double drawn between two bundles' off-centre pairs no longer bends toward the middle
right after it starts. A single drawn off one track of a double or quad to plain track no longer bends back over the
last 80 m; it follows the drawn line to the track it joins. A stroke too short for the curves the gap needs is refused or gets a speed limit, as any drawn
route does. Track drawn on open ground, between tracks already in line, and all laid track and saves look as before.
Ends with nothing to aim at (a junction of three or more ways, tram street leads, the 4 button's two-pair quad, Add
beside) keep today's smooth ramp. No new player text. Changelog: one raw item, area track, `--fix`.

## Not asked for
- (Settled by her words, orchestrator 12-14: a single drawn off a quad's outer track loses its 80 m bend too and runs
  along the drawn line to the track it joins. Changelog and wiki say so.)
- Idea: when the pointer is between two pairs of a bundle, offer the pair in line with the far track first, so the
  stroke needs no sideways move at all. Worth a task?

## Edit time and derived state
- Edit time ok: one pass over the stroke's vertices and its new pieces; no scans, no added whole-save work.
- Derived state: none. The blend is stored once on each record when laid; the centre-line move happens once, at lay.

## Production files
- trainworld/sim/src/track/wasm/route.rs#route_end_targets#route_op_as#route_op_at
- trainworld/sim/src/track/wasm/draw.rs#moved_left#preview_route
- trainworld/sim/src/track/wasm.rs#TrackApi
- trainworld/sim/src/track/wasm/crossings.rs#drawn_added_track
- trainworld/sim/src/track/ends.rs#end_eases
- trainworld/sim/src/track/lateral.rs#Shape
- trainworld/sim/src/track/tracks.rs#TrackRec
- tests: wasm/connect_tests.rs (new test, t6422 test deleted), wasm/offset_tests.rs (four expectations)
- trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md, trainworld/wiki/tracks.md, trainworld/DECISIONS.md

## Done command, budget, builder, estimate
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, `node trainworld/checks/gates.mjs --change fix`.
- Budget row "Trip figures, sim" without `--full`: routes and capacity don't move. No game run; the orchestrator takes
  one 8800 screenshot of her shape after landing.
- Overlap: route.rs, draw.rs and ends.rs are shared; check `taking` marks at launch.
- Builder: Gemini Neon. Estimate **85-100 min**: about 90 lines of code, 80 of tests and expectations. Similar:
  T-6396 68 min (+14/-16), T-6397 57 min (+18/-41), T-6422 48 min (+64/-38), T-6433 97 min (+185/-96), launch to landing.

VERDICT: simplest
edit time ok
derived state: none
visible: track between off-line tracks follows the drawn line end to end, no S at the far end and no bend toward the
middle at the start; the single-off-a-quad 80 m bend goes too (her "no sideways jumps at all")
gaps: ends with no target keep the ramp (E36); the stored centre line meets the joint at up to atan(gap / length),
invisible, worth one look in the new test's reference comparison
