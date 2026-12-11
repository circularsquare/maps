# T-6114 plan: one end picker for building and the preview (T-5881 landing 3)

**Call made mid-build (orchestrator 8, 12-11 ~10:20, from the code-written review
artifacts/trainworld/claude-reviews/t6114b-code-written.md finding 2, Opus):** "joined" has one meaning in `ends.rs`,
paired or hand-linked (R8, the module's own definition): `opened_spreads`' `connects_key` reads the same `node_at`
pairs as end placement, not moves, so a pushed track paired with a laid end is re-spread or refused instead of left
with a gap the size of the push.

**Call made mid-build (orchestrator 2, 05:05): the plan's fallback landing.** Removing the pins broke more than the
off-centre double (stop rule): t5400 (T-6080's copied ways leave a slot with no move across, so `end_target` keeps the
old offset), t5447 (busways skip `end_eases`), and a 0.30 m lead at Tallinn node 433. This landing keeps the pins and
`LaidEnds.pinned` for the Laid frame, runs `sketch_ended` in the Drawn frame so a refused ghost starts on the drawn rails
(T-6113's goal), and keeps `leads_at` as on master. The rest (the pickers stop pinning ends; one meet test) stays on
T-6114, to be planned again from this landing.

Written 12-11 against master b20425738, planned on top of T-6113 as its plan says it lands (notes/T-6113-plan.md,
check notes/T-6113-check.md) and after T-6115 (ends.rs `opened_spreads`, per track). Paths are under
`trainworld/sim/src/track/` unless they start otherwise. Line numbers in the readers table are master's; T-6113 moves
route.rs and draw.rs lines. Nothing here was run. Rules: docs/track-rules.md R5 (a new track finishes exactly on the
rail it joins), R6, R9 (leads), R36 (a preview is a dry run of the edit).

## What is actually wrong once T-6113 has landed
- **Two owners of where a new end sits.** The route pins its anchored ends itself (route.rs `end_target_offs` ->
  `pin_end_ramps`, marked `LaidEnds.pinned`); every other laid end is placed after laying by ends.rs `end_eases`
  (`end_target`: Join / One track / Rank / Nearest, on the node's stored connections). The route connects each pinned
  end with a second set of calls to the same pickers (`link_ends`, `bundle_ends`, on the laid corners `seen`, where the
  pins read the clicked corners), so a pin and a connection can name different rails: a lead nobody meant.
- **The refused ghost skips the end step.** `trial_drawn`'s fallback `sketch` applies the op with no `end_ops`, so an
  end nothing pinned (a dead-straight single off a double's end, quads, track drawn beside) is drawn at the route's own
  line, not where it would be built (T-6113's gap). An accepted preview is the trial itself, so it already equals the
  built track (R36); only refused ghosts differ.
- **Two meet tests.** `end_target` says ends meet within `MEET_M` 1 mm on push-free offsets; `leads_at` draws a lead
  only past `LEAD_M` 0.5 m on drawn offsets. Ends 1 mm to 0.5 m apart as drawn get neither an ease nor a lead.

## Simplest model and invariant
- **Invariant: a laid end's place is decided once, by `end_eases`, from the connections the edit stores, for the edit
  and for a refused preview's sketch alike. Two track ends a move joins are drawn within `MEET_M` of each other, or
  joined by a lead.** The route's pickers choose connections (which track an end joins) and the route's sideways
  shift; they no longer place ends.
- Frames, one choice per caller (an enum beside `LaidEnds`, `EndFrame`):
  - **Laid** (every edit, mend, load): offsets as laid (`Network::track_laid_at`: own + stored profile), both sides.
    The edit's spread step re-spreads a station over the track it carries on (T-6115), and refuses a turnout, so both
    sides of every joint get the same push: equal laid offsets are equal drawn ones. Bit-identical with master's
    `end_off`.
  - **Drawn** (refused sketch only): `Rail::off_at`, both sides. Nothing adds a push afterward, so the end is eased by
    the drawn gap and the ghost lands on the drawn rail.
- **Why it works for the pinned ends:** every end the route pins today is also linked (`Join::Link` + its own pair,
  `link_ends`, `bundle_ends`) or paired (`pair_route_ends`) to exactly the track its pin names, so `end_target`'s One
  track or Rank rule puts it on that same track, with the same `taper_lens` record on the same piece. The one shape
  that moves is in "What the player will see".
- **Why nothing simpler:**
  - Keep pins, add the end step to the sketch (T-6113 + this landing's sketch step): closes the ghost gap, but keeps
    two owners, the `pinned` list that arbitrates them, and the pin/connection mismatch.
  - One picker that runs before laying (route.rs's): it has no connections to read for ends it does not pick (quads,
    beside, auto-ranked singles), and load and mend have no route.
  - Running the spread step in the sketch: a refused route has no spread that fits (T-6113's reason).
  - Moving `end_ops` after the spread step in the edit, so one frame serves both: `spread_clear` reads stored eases
    (T-5881), so the order changes refusals.

## Changes
- **ends.rs**
  - `EndFrame { Laid, Drawn }`, doc: which caller uses which and why (the two bullets above).
  - `end_off` reads `track_laid_at` (Laid) or `track_rail(t).off_at` (Drawn), plus `owed`; `end_target` and
    `end_eases` take the frame and pass it down. `end_target`'s `stored` closure (the `kept` test) reads the same frame.
  - One meet test: a small fn `meets(a, b)` (|a - b| <= `MEET_M`), read by `end_target` (stay test, `kept`) and by
    `leads_at` (a lead iff the drawn ends do not meet). `LEAD_M` goes.
  - `LaidEnds.pinned` goes; `opened_spreads` reads `laid.ends` only.
  - Module doc: ends of every laid track, route ends included, are placed here; drop "the ends the laying code eased".
  - `store_all_ends`: `end_eases(.., Laid)`.
- **world/reroute.rs:** `end_ops(laid, frame)`; the edit's call passes Laid. `marked` drops `pinned`.
- **world/history.rs:** new `TrackWorld::sketch_ended(op)`: `sketch(op, false)`, then the op's laid marks (`marked`)
  through `end_ops(.., Drawn)` as a second unchecked sketch; returns one inverse (`Op::Batch`, eases first).
- **wasm/draw.rs `trial_drawn`:** the refusal path calls `sketch_ended`. T-6113's sketch-op argument goes, and with it
  `preview_route`'s re-pin closure and the pass-through in edits.rs (`preview_edge`, `preview_moved`) and move_plan.rs.
- **wasm/route.rs**
  - `route_op_as`: the pin block (T-6113's `pin_route_ends` call) and the `Op::Laid` pinned marking go.
  - `pin_route_ends`, `EndAim.drawn`, `TrackApi.route_pins` (wasm.rs, its init and its resets) go; `end_target_offs`
    returns the one `unpushed` vector T-6113 computes, read only for `shift`. Its doc and `route_end_targets`' say so.
- **wasm/mend.rs `mend_one`:** `end_ops(.., Laid)` (mend lays crossover singles; no spread step follows, and their
  linked ends are drawn onto their hosts either way).
- **lateral.rs:** `pin_end_ramps` goes.
- **docs/track-rules.md:** R5 code column `ends.rs` `end_eases` (and `wasm/route.rs` for the clicked start); R9 text
  adds "two ends a move joins are drawn meeting, or joined by a lead"; R9 tests add the new test.
  **docs/track-and-service.md** (the `route_end_targets` paragraph): "per-end `TrackEase` anchors both ends" becomes
  "the end step eases each end onto the track it joins (`end_eases`)".

## Deletes
- lateral.rs `pin_end_ramps`; route.rs pin block, `pin_route_ends`, `EndAim`'s drawn frame; wasm.rs
  `TrackApi.route_pins`; `trial_drawn`'s sketch-op argument and its three pass-throughs; `preview_route`'s re-pin.
- `LaidEnds.pinned` and its four uses; ends.rs `LEAD_M`; "push-free" and "pinned" wording in ends.rs, route.rs docs.

## Readers, from a search (one owner each)
| Thing | Owner | Readers |
|---|---|---|
| `end_off` | ends.rs:51 | ends.rs:113, :145, :181 |
| `end_target` | ends.rs:109 | ends.rs:179 |
| `MEET_M` / `LEAD_M` | ends.rs:23 / :25 | :117, :146, :194 / :347 |
| `end_eases` | ends.rs:163 | reroute.rs:382; ends.rs:226; save/tests.rs:1864; spread_tests.rs:1374, :1461, :1507, :3203; offset_tests.rs:2233, :2289, :2322, :2371 (tests pass `Laid`) |
| `end_ops` | world/reroute.rs:380 | reroute.rs:98; wasm/mend.rs:131; new: history.rs `sketch_ended` |
| `marked` | reroute.rs:394 | reroute.rs:90; new: `sketch_ended` |
| `LaidEnds.pinned` | ends.rs:38 | ends.rs:45, :243; route.rs:1462, :2573; reroute.rs:397 |
| `leads_at` | ends.rs:318 | wasm/polylines.rs:158, :408, :625; wasm/snapshot.rs:125; crossover_tests.rs:455; mend_tests.rs:531, :732; polylines_tests.rs:467; trackflip_tests.rs:161 |
| `pin_end_ramps` | lateral.rs:264 | route.rs:1456 (inside T-6113's `pin_route_ends`) |
| `route_end_targets` / `end_target_offs` | route.rs:1767 / :1793 | route.rs:1224 / :1772, :1774 |
| `trial_drawn` | wasm/draw.rs:458 | draw.rs:168; edits.rs:479, :726; move_plan.rs:190 |
| `store_all_ends` | ends.rs:224 | world/load.rs:100 |
| T-6113 items (not landed) | route.rs `EndAim`, `pin_route_ends`; wasm.rs `TrackApi.route_pins` | route.rs `route_op_as`, `route_op_at`/`route_op_plain`/`route_op_as` resets; draw.rs `preview_route` |

## What the player will see
A refused route or reshape (red ghost) now starts every end on the rail it would be built on, including ends no click
picked: a single drawn dead straight off a double's end inside a station's curve, quad routes, track drawn beside a
line. Built track lands where it does today, with one exception: a double drawn out of the loose end of a single that
was laid off-centre now closes onto the single's line, as it already does from a centred single, where today its two
tracks end either side of the single. Where two joined track ends are drawn apart by under half a metre (none expected
in her saves; see the stop rules), a short lead is drawn instead of a kink. No new text. Changelog: none (the refused
ghosts came with T-5880, unreleased; the off-centre double is too fiddly to describe).

## Edit time
Per edit: the same `end_eases` work (Laid frame is master's `end_off`). Per refused preview only: one `end_eases` over
the op's laid nodes (a few), one more unchecked apply and its undo, and, when an end is eased, one rebuild of the
cached `spread_all` index (a per-station pass) that drawing then reuses; an accepted preview pays all of this today.
No scan inside a loop over stops, pairs or lines, no cache skipped, no whole-save work per edit.

## Derived state
None new. `TrackApi.route_pins` (T-6113's per-preview scratch) and `LaidEnds.pinned` are deleted.

## Production files
- trainworld/sim/src/track/ends.rs#EndFrame#meets#LaidEnds#end_off#end_target#end_eases#store_all_ends#opened_spreads#leads_at
- trainworld/sim/src/track/world/reroute.rs#end_ops#marked
- trainworld/sim/src/track/world/history.rs#sketch_ended
- trainworld/sim/src/track/wasm/draw.rs#trial_drawn#preview_route
- trainworld/sim/src/track/wasm/edits.rs#preview_edge#preview_moved (the `trial_drawn` calls only)
- trainworld/sim/src/track/wasm/move_plan.rs#preview_edge_plan (the `trial_drawn` call only)
- trainworld/sim/src/track/wasm/route.rs#route_op_as#route_op_at#route_op_plain#route_end_targets#end_target_offs#EndAim#pin_route_ends
- trainworld/sim/src/track/wasm.rs#TrackApi (`route_pins` field and init)
- trainworld/sim/src/track/wasm/mend.rs#mend_one
- trainworld/sim/src/track/lateral.rs#pin_end_ramps
- tests: trainworld/sim/src/track/wasm/offset_tests.rs#t6114_a_refused_turnout_ghost_starts_on_a_drawn_rail (and the
  four `end_eases` calls); spread_tests.rs and save/tests.rs (`end_eases` calls only); mend_tests.rs#t5531_real_saves_hold_invariants (one print)
- trainworld/docs/track-rules.md (R5, R9 rows), trainworld/docs/track-and-service.md (the `route_end_targets` paragraph)
- **Overlap with open trees:** t6080 (T-6080 landing B) rewrites `end_ops`, adds `LaidEnds.runs` and touches `marked`
  and route.rs:2573; t6115 rewrites `opened_spreads`; T-6113 rewrites `end_target_offs`, `trial_drawn`. Launch after
  all three land. t6122 touches history.rs and mend.rs elsewhere: rebase only.

## Test and done command
- **Unchanged and must pass:** T-6113's `t6113_a_refused_ghost_starts_on_the_drawn_rails` (now through the end step:
  the proof that the pins could go) and offset_tests.rs `t5400_clicked_track_anchor_invariant` (`assert_anchored_route`
  over clicked, inner, shifted and dead-end anchors, preview and built).
- **New, offset_tests.rs `t6114_a_refused_turnout_ghost_starts_on_a_drawn_rail`:** scene copied from spread_tests.rs
  `t5880_turnout_on_station_s_refused` part 2 (an island at a double's dead end; a single drawn dead straight on from
  it, no pick). Premise, asserted: the preview is refused `NoRoomToSpread`, rails unchanged (`snapshot_rails`,
  `assert_rails_unchanged`, 1 mm), and the push at the joint is over 0.1 m. Claim: the ghost's first point
  (`preview_polylines`) lies within 1.5 cm of one of the double's two drawn rails at the joint
  (`net.rail(e, key).point(len)`), and over 1 m from the route's centre line there.
- **Stop rules:**
  - Any existing test whose result changes is a stop: report it with expected and got and your read (pins and end
    step disagreeing there is exactly what this plan claims never happens, outside the off-centre double).
  - `t6111_her_day105_crossover_nodes` must still find no same-count leads.
  - `t5531_real_saves_hold_invariants` prints, per save, the leads and how many have ends under 0.5 m apart. Master
    draws none of those; any above 0 is a stop: list them (node, gap) and report.
  - If dropping the pins breaks more than the off-centre double, stop: the fallback landing keeps the pins and ships
    only the sketch end step and the one meet test (about 45 min), and pin removal becomes its own task.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`
- `node trainworld/checks/gates.mjs --change fix`
- Budget: "Trip figures, sim" without `--full` (stored eases are bit-identical outside the off-centre double, so no
  speeds move); the orchestrator's NYC figure diff can be skipped if t5531's lead counts match master's. No WASM
  interface change, no app change, no boot-smoke.

## Estimate and builder
- About +90 / -170 lines: ends.rs ~40 changed, history.rs ~20 new, route.rs ~60 deleted, draw.rs/edits.rs/move_plan.rs
  ~25 deleted, lateral.rs ~20 deleted, one ~60-line test, ~12 call sites. Similar: T-5881 L1 60 min launch to landing
  (+247/-285, refactor, Neon); T-5880 one 68-min run (+274/-181). **About 85 min, Gemini Neon** (track work).

## What T-6113 leaves for it, and the order
- T-6113's gap (unpinned ends in a refused sketch are not eased) is closed by `sketch_ended`.
- This plan deletes most of what T-6113 adds (`route_pins`, `pin_route_ends`, `EndAim.drawn`, the sketch-op argument)
  and keeps T-6113's `Rail`-reading helper and its test. **If T-6113 has not launched, launch this instead and close
  T-6113 with it:** the same plan minus those deletes, plus T-6113's test (its plan, "Test and done command"), and
  route.rs's `no_push` closure goes here (T-6113's Deletes). About 80 min, and one landing fewer.

## Gaps, with owners
- The route's shift (`end_target_offs`, clicked corners) and its connections (`link_ends`, `bundle_ends`, laid
  corners) still call the pickers separately. Where they disagree, the end piece now tapers onto the connected track
  instead of leaving a stray lead. Picking once per end would remove it; no case a player meets is known. Not sure
  it is worth a task.
- T-5881's leftover: net/edit.rs `s_cap` reads `linked_ends(..).first()` while drawing (`linked_end_offs`) needs
  exactly one wide target. They differ only for a single linked to two wide tracks at one end; no known case. Not
  worth a task.

VERDICT: simplest
