# T-6186 plan: two singles between the same tracks are one double

## Mid-build call (orchestrator 20, 12-11)
Replaces the new track's ramp in "What stays put" and "Changes" (Smooth `taper_lens(1, ..)` alone), which pinches
beside a Linear-ramped 2+ track P and when the picks are not side by side (notes/T-6186-design2.md):
- **The new track's ramps are its neighbour's (the kept track beside it) records copied under the new key, plus one
  `TrackEase::from_m(new_key, r, [0, len], taper_lens(1, r, len), Shape::Smooth)` for the remainder r**, where at each of
  P's ends r = the new track's `d` (picked laid offset minus its own offset) minus the neighbour's own ramp value there
  (`track_laid_at` minus `track_own`, read before the edit). None when r is 0 at both ends; side-by-side picks give 0.
- No fallback to the refusal or flat crossing. `matched_ease` goes. The stop rule on pinching stays.
- Also accepted from the code review (artifacts/trainworld/claude-reviews/t6186.md): `widen_piece` shared with Add a
  track, `resolve_plain_ends`, the call after `route_op_ramped`, and `route_added_slot` in draw.rs (finding 6: the
  ghost's direction arrow is the new track's only, in stroke order). `has_parallel_single` stays removed.

Written against master 491a62ee5, read only, nothing run. Revised after Neon's check (notes/T-6186-check.md): all
five findings were right against the code and are folded in below, each marked "finding N". Paths are under `trainworld/sim/src/track/` unless they start
with `docs/`. Her shapes: A, two corner-free singles from a double's end node D to a quad's end node Q (the second refused
`CrossingOverlap`); B, the same from double to double (the second gets a stored `CrossKind::Flat`). No save of either.

## The triage's cause, corrected
- Right: both singles join the same two nodes, so with no corners their fitted centre lines are the same (A) or a
  few metres apart and crossing once (B, the node heading at D moves once the first single is there:
  `derive_node`, or the lone lead is stretched at the other end: `end_leads`). `find_crossings` (net/derive.rs) then
  finds `Overlap` (A) or `Flat` (B).
- Wrong: "the drawn rails would sit a track apart". A single's own offset is 0, and its end ramps (ends.rs
  `end_eases`, drawn.rs `end_ramp`) ease from the joined track's offset back to 0 over `EASE_M` (80 m, smoothstep;
  lateral.rs `taper_lens`). Double +2 m to quad +2 m and double -2 m to quad -2 m are both drawn on the centre line
  from about 80 m in. So on any gap longer than about 160 m the two singles' drawn rails really do lie on top of each
  other in the middle. Finding crossings on drawn rails would refuse A just the same.

## Simplest model and invariant
- **Invariant (R70): tracks side by side between the same two nodes are one piece.** A single drawn with no corners
  between the two end nodes of a piece P whose centre line it follows is laid as one more track of P, on the side both
  its ends lie. Then no two pieces share a centre line except crossover and tail-merge singles (their exemption stays).
- This is R1 as written ("a piece only groups side-by-side tracks"): store the pair once, as Add a track does, instead of
  two pieces whose crossings are then exempted. Nothing is derived or repaired; there is no second piece to cross.
- **Why nothing simpler works:**
  - Crossings on drawn rails (the triage's rule): A is still refused past about 160 m, because the rails do meet; and
    every pair test turns from exact arcs into sampled offset curves, read by capacity, bridges, flyovers and the map.
  - A third case in `crossover_pair_exempt`: the third patch of the same fault, and it would hide a real overlap.
  - The second single as its own piece with a sideways own offset: still two pieces on one centre line, so still the
    exemption.
- **"Follows":** every sample of the new stroke's fit lies within `TRACK_PITCH_M` of P's centre line. Reason: away from
  their ends both singles are drawn on their own centre lines, so centre lines closer than a pitch put the rails closer
  than a pitch. Farther apart, they are two routes and today's path stands.
- **Side:** at each end, the picked track's drawn offset at that node in P's frame (the sign rule of drawn.rs
  `linked_end_offs`) lies left of every P track's drawn end offset (new slot 0) or right of all of them (slot n), the
  same side at both ends. Otherwise (between tracks, or crossed: rails that must cross) today's path stands.
- **What stays put (R3, rule precedence 2):** P's centre line, the kept track's key, `off`, records and way, so its
  rail and every line on it are unchanged. The new track is laid a pitch beyond it (`Tracks::laid_beside`, as
  crossings.rs `segment_ops` does). Its ends ease onto the picked tracks **as a single's do** (Smooth, `taper_lens(1, ..)`,
  `EASE_M`), the same ramp the kept track has, not the 2-track Linear `TAPER_M` that `end_eases` would give P. With
  equal ramps the gap between the two rails runs monotonically from its end value to its middle value and never pinches
  (Neon's check, finding 5: with a Linear 40 m ramp beside a Smooth 80 m one, a track added on the side the kept one
  eases toward comes to about 2-3 m of it some 40 m from the end).

## Changes
- **wasm/route.rs**
  - `route_op_plain`: call the new `drawn_added_track` after `drawn_tail_merge`, same shape (`Option<Result<..>>`).
  - New `drawn_added_track(ends, pis, tracks)`, None unless all hold:
    - `tracks == 1`, `pis` empty, a pick at both ends (`self.pick_at`), and `route_kind_of(1)` not a busway (Add a
      track refuses busways too, crossings.rs `segment_ops`);
    - both ends, resolved as `drawn_tail_merge` resolves them (`branch_end`, `back_on_bare`, `split_room`), are
      `End::Node`s D and Q, neither a station node (`platform_len`);
    - a live piece P joins D and Q: same kind as `route_kind_of(1)`, no platform on it, not `is_crossover_single`, no
      `tail_merge_host_chain`, fewer than `MAX_TRACKS` tracks;
    - P has no E16 end ramp of its own (`linked_end_offs(P)` equal to its single's stored end offsets within
      `MEET_M`; a station push across the joint would otherwise move the kept rail once P has two tracks);
    - the stroke follows P: run `route_op_ramped(ends, pis, tracks)`, fit its verts, release its nodes and edges (as
      `route_op_at`'s `viable` does), test the samples against `net.project(P, ..)`. That trial writes route fields on
      `self` (`route_shift`, `pending_splits`, `route_levels`, `bridge_refused`, `route_express_first`, `preview_dots`,
      `route_pieces` and the rest): take them before it and put them back on every None return (finding 3);
    - the side rule above gives one side.
  - Then the plan, one batch. Throughout, `w` is **P's own end** at each node (0 at `edge_a`, 1 at `edge_b`), never the
    stroke's end index: drawn from Q back to D (her B), stroke end 0 is P's end 1 (finding 1).
    - P's `EdgeData` with a new `TrackRec` at slot 0 or n through `laid_beside`: first unused key, `planned` = P built
      (T-4085), `join[w]` Link and `end[w]` the fresh id at both ends, written on `recs_mut()[slot]` directly
      (`Tracks::set_join` and `set_way` do nothing on 2+ tracks, tracks.rs). Every kept record keeps every field,
      `way` and `set` included (its way written from `net.slot_ways(P)` taken before the edit).
    - The new track's records: one `TrackEase` from `TrackEase::from_m` with `d` = the picked track's laid offset at
      each end (Laid frame, as `end_eases` reads, in P's frame) minus the new track's own offset, `taper_lens(1, d, len)`,
      `Shape::Smooth` (finding 5). `end_eases` then finds both of P's tracks already on their targets and adds nothing.
    - The new track's way (finding 2), with P left out of `LaidEnds::runs` (`Op::Laid(LaidEnds::of(&[P]))`), so
      `end_ops` copies no way onto the kept track (a single's way is stored with `set` false even when the player set
      it, oneway.rs `set_way`, so `carried_ways` would overwrite it):
      - a picked direction (`route_laid_ways`, which `finish_single_way` skips on a 2-track P): flipped `3 - dir` when
        the stroke runs P's b to a, with `set = true`, as `laid_tracks` (draw.rs) marks a drawn way on 2+ tracks;
      - else R68's way for the new slot only: `carried_ways(&[P])` read on a sketch of the widened P, then unsketched
        (one owner for R68; T-6188 may change its body, not its signature); 0 leaves the slot's default.
    - `tight_for` on P for the new outer offset (refused with its reason, as Add a track is).
    - At D and Q, the new end paired with the picked track's end: the per-end body of `link_ends`.
    - `route_pieces = [P]`, `route_tracks = 1`, `route_junctions` D and Q, `route_end` the stroke's far node, and
      `route_shift = 0.0`, `pending_splits` cleared (`preview_route` moves verts by `route_shift`, draw.rs:196), the
      other route fields cleared as `drawn_tail_merge` clears them; verts are P's control polygon.
  - `link_ends`: its per-end body (`link_pick`, `convert_node`, picked id, fresh id, `Op::Conns`, the join and id
    writes) moves into one helper taking `(piece, slot, w)` and writing `recs_mut()[slot].join[w]` and `.end[w]`. Today's
    caller passes the route piece, slot 0 and the end it finds today; `drawn_added_track` passes P, the new slot and P's
    end. No copy.
- **wasm/crossings.rs `tight_for`:** `pub(super)`, no other change.
- **wasm/connect_tests.rs:** two tests (below).
- **docs/track-rules.md:** new row in "Track placement, offsets and spread", below E16 (t6189 edits R68/R69):
  `R70 | A single drawn with no corners between the two ends of a piece it runs along joins that piece as one more
  track, on the side its ends lie. | rule | wasm/route.rs drawn_added_track | wasm/connect_tests.rs t6186_...`.

## Readers, from a search
- **`route_pieces` and the route fields the new fn sets:** draw.rs:163 (`preview_route`, ghost drawn by
  `preview_route_pieces`, every track of P), draw.rs:535-546 (`finish_single_way`, skips P: `d.tracks.n() == 1`),
  draw.rs:566 (`add_route` `route_ways`), route.rs:1901 and :2069 (`link_ends`, `bundle_ends`: not reached, the new fn
  returns first). Owner: route.rs.
- **P's track count going 1 to 2:** drawn.rs:151 (`new_rail` reads `linked_end_offs`, 1-track only, drawn.rs:186; hence
  the E16 condition); compile.rs:627/634/796 (`crossover_host_chain`, `tail_merge_host_chain`, `is_crossover_single`:
  P stops being a candidate); derive.rs:397 (`crossover_pair_exempt`, unchanged); ends.rs:199 (`end_eases`, finds
  both tracks already placed); world/reroute.rs:402-423 (`end_ops` copies `carried_ways` onto every unset slot of a
  piece in `LaidEnds::runs`, which is why P stays out of `runs`); conns.rs:1075 (`carried_ways`, read once on a sketch
  for the new slot). Owner of the record: tracks.rs `Tracks`.
- **`link_ends`:** route.rs:1509, its one caller.
- **Overlap with open trees:** t6189 (T-6188 + T-6189) edits draw.rs `branch_end`/`pick_window`, net/conns.rs
  (`carried_partner`, `carried_ways`), conns_tests.rs, docs/track-rules.md rows R68/R69, and route.rs
  `end_target_offs`/`pair_route_ends`/imports. No shared function; route.rs and track-rules.md are shared files, and this
  plan calls `branch_end` and relies on R68. **Launch after t6189 lands.** t5900, t6179, t6196: no overlap.

## Deletes
None. `crossover_pair_exempt` and `SHARED_NODE_CLEAR` stay: crossovers and tail merges are separate pieces by R13.

## What the player will see
A second single drawn with no corners beside a first one, between the same two tracks, is laid and the two become one
double: no "on top of existing track" refusal, no flat crossing, and lines on the two never wait for each other.
While she draws, the ghost shows both tracks of the double, the one already laid as well as the new one, because the
preview draws every track of the piece it lays (`preview_route_pieces`); the price counts only the new track. Keeping
the ghost to the new track would mean an edit in draw.rs, the file t6189 is changing, for no change to what is built,
so it stays. The first single stays exactly where it was, so in the middle of a long gap the pair sits up to 2 m to
one side (the new track a full pitch out from the old one), easing there over the same 80 m as the first single. Singles that swap
sides between their ends still need a corner. A flat crossing already built in her save stays until she redraws
that single. Changelog: one `--fix` item, area track. No new strings.

## Edit time and derived state
- **Edit time ok.** Two nodes' ports, one piece, then (only when they match) one more `route_op_ramped` and about 20
  `project` calls on P. No world scan, no loop over stops, pairs or lines, no cache skipped, no whole-save work.
- **Derived state: none.** The pair is stored once on P; crossings are derived from pieces as before.

## Done command, tests, fixture
- **Tests** (in wasm/connect_tests.rs, built by the player's path like conns_tests.rs `t6150_..._fan`: `api()`,
  `add_route`, picks with `set_route_join`):
  - `t6186_two_singles_double_to_quad_make_one_double` (her A): double 0..1500 and quad 2100..4000 on one line, so a
    600 m gap (longer than two `EASE_M`, where the rails would meet). Both orders, so the new track goes once on the
    side the kept one eases away from and once on the side it eases toward (finding 5): slot 0 to quad slot 1 then
    slot 1 to quad slot 2, and the same pair laid the other way round. Show: the second is accepted; one live piece
    joins D and Q with 2 tracks; no `net.crossings` entry names it; the two rails stay at least `TRACK_PITCH_M` minus
    1 mm apart at every 5 m; `assert_rails_kept` (offset_tests.rs) on the first single's rail at 1 mm; the kept
    track's way and `set` unchanged; each new end paired only with its picked track (`conns_at`, `id_of`); undo
    leaves one single again.
  - `t6186_two_singles_double_to_double_make_one_double` (her B): second double starting 600 m on and 150 m aside,
    heading 10 degrees off, so the fit bends; the first single set one way with the arrow tool; the second drawn from
    the far end back to D (stroke end 0 is P's end 1, finding 1) with a picked direction (finding 2). Show the same,
    no `CrossKind::Flat` stored, the new end ids and Link joins on P's correct ends, and the new track running the
    picked way in P's a-to-b frame with `set` true.
  - Both tests call `preview_route` before `add_route` with the same arguments and check the preview's verts start at
    the clicked node (the trial's `route_shift` and other fields restored or cleared, finding 3).
- **Stop rules:**
  - B's fit strays more than `TRACK_PITCH_M` from P, so it does not merge: stop, report the largest distance.
  - `assert_rails_kept` fails, or the kept track's way or `set` changes: stop and report.
  - The rails come closer than `TRACK_PITCH_M` minus 1 mm in either order with the Smooth ramps: stop, report the
    closest gap and where.
  - Any existing test that passes on master fails in the same run (crossover_tests.rs same-slot refusals, the tail
    merge tests): stop.
- **Done:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then one game run (`node trainworld/checks/play.mjs`,
    a new city): draw shape A, one screenshot of the ghost and one of the result.
  - `node trainworld/checks/gates.mjs --change fix`
- **Budget:** "App logic": tests plus one game run; no benchmarks, no figure diff (no existing track or line changes).

## Production files
- `trainworld/sim/src/track/wasm/route.rs#route_op_plain#drawn_added_track#link_ends`
- `trainworld/sim/src/track/wasm/crossings.rs#tight_for`
- `trainworld/sim/src/track/wasm/connect_tests.rs#t6186_two_singles_double_to_quad_make_one_double#t6186_two_singles_double_to_double_make_one_double`
- `trainworld/docs/track-rules.md`
- Read only: wasm/draw.rs, tracks.rs, ends.rs, drawn.rs, compile.rs, net/conns.rs, net/derive.rs.

## Estimate and builder
- About 230 lines after Neon's check (the new fn about 140 with the saved route fields, the sketch for R68 and its own
  end records; the `link_ends` helper about 20; tests about 90). Similar landings: t6146 (+232) 190 min and t6150
  (+237) 141 min launch to landing, both with review rounds; t6114b (+74) 54 min. **About 110 min** of one Gemini Neon
  worker. Not split: A and B are one rule and one function;
  if it runs long, the safe boundary is after the A test passes.
- A rule a player reasons about (what track can be laid) changes: the orchestrator files an ack for her.

VERDICT: simplest
