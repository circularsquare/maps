# T-6113 plan: route ends aim at the drawn rails (T-5881 landing 2)

Written 12-11 against master 5bbca6aa7, which has T-5881 landing 1 (4eb978108, one `Rail` in drawn.rs). Paths are
under `trainworld/sim/src/track/` unless they start otherwise. Nothing here was run. Rules: docs/track-rules.md R5
(a new track finishes exactly on the rail it joins), R4, R8/R59 (the station curve carries on or the edit is refused).

## What is actually wrong on master
- A route's anchored ends are pinned when the op is built (wasm/route.rs `route_op_as` -> `route_end_targets` ->
  `end_target_offs` -> `lateral::pin_end_ramps`), at the met rail's offset **without** its station push.
- A laid edit then carries the push onto the new piece: `opened_spreads` sends the station to `opened`, and
  `apply_spread_updates` re-spreads it over the new piece. Pin + carried push = the drawn rail, since a spread is
  continuous across the joint. So **every built end is already on the drawn rail** (t5880_station_past_extension
  shows it). Nothing built changes in this task.
- A **refused** route's ghost comes from `trial_drawn`'s fallback `sketch`, which applies the op with no spread step.
  Nothing carries the push, so the ghost starts at the push-free offset, up to the push nearer the centre line (her
  12-10 report 2). For a double the middle stroke can even sit right while both rails are off (not "apart", so drawn
  as one stroke at pitch).
- After T-6115 lands, her report-2 double (two of a quad station's four tracks carried on) is laid, not refused, and
  its ghost starts on the rails through the trial alone. T-6115's plan says that ghost stays off (its "What the player
  will see"); that line is wrong. What is left for T-6113 is every refused route meeting a station's curving tracks:
  a turnout inside the curve, or a route refused for any other reason whose end carries a curve on.

## Simplest model and invariant
- **Invariant: a pinned route end is stored at the drawn offset of the rail it meets, minus the station push this
  edit itself lays onto the new piece.** That push is all of the met rail's push when the edit is laid, and none in a
  refused preview's sketch. Both numbers come from the met rail's one `Rail` (`off_at`, `unpushed_at`); route.rs adds
  up no layers of its own.
- So `end_target_offs` returns both frames for the one pick it makes: `unpushed` (the edit's pins, the same numbers as
  master) and `drawn` (the sketch's pins). The edit stores `unpushed`; a refused preview re-pins the same end pieces
  at `drawn` before its sketch.
- **Why nothing simpler:**
  - Baking pushes into stored eases (no frames at all): rejected in notes/T-5881-sizing.md, since every station edit
    and delete would rewrite its neighbours' eases.
  - Pins always drawn, and the push taken back off when the station's curve opens onto the piece: a second writer
    of the same ease, inside `opened_spreads`, which T-6115 is rewriting now.
  - Running the spread step in the sketch: a refused route has no spread that fits, and it would add a station
    re-spread to every pointer move.
  - Moving the ghost's ends at draw time (`Rail::moved_to`): a second answer for where the ghost ends, which built
    track doesn't share; T-6114 goes the other way (ghost ends = built ends).
- Pins in laid edits must stay bit-identical to master: compute `unpushed` exactly as master does (met rail's
  `unpushed_at`, or the picker's drawn place minus that rail's `push_at`), never as `drawn - push` of a mean.

## Changes
- **wasm/route.rs `end_target_offs`:** returns `Option<EndAim>` (new small struct beside it: `unpushed: Vec<f64>`,
  `drawn: Vec<f64>`, route frame as today). The `no_push` closure goes; one local helper reads a met rail (piece,
  key, chainage, sign) through `net.rail(e, key)` into both values. Per branch:
  - `link_pick`, the 1-track `ends` branch, the same-count branch: the helper on the named rail.
  - `single_track_pick` and `end_pick` (k >= 2): `drawn` = the picker's `offset_m` / `place` (already drawn);
    `unpushed` = that minus the target rail's `push_at` times the end's sign, as master's arithmetic.
  - The narrower-piece branch (centred on a shifted narrower piece): the same centring done once on each frame's
    offsets.
  - Doc comment: says the two frames and why (the edit carries the push on; a sketch does not).
- **wasm/route.rs `route_end_targets`:** returns both frames per end. `shift` is worked out from `unpushed` midpoints
  only, as now (the sketch keeps the edit's centre line; its pins absorb the difference).
- **wasm/route.rs `route_op_as`:** the end-pin loop becomes one helper, `pin_route_ends(op, pins)`, that walks an op
  (nested `Batch` included) and re-pins every `Op::Edge` of the listed end pieces. Called here with `unpushed`; it
  also records each end piece, its fitted length and its `drawn` targets in a new `TrackApi.route_pins` (wasm.rs, next
  to `route_shift`; reset with it in `route_op_at`). The `Op::Laid` pinned marks stay as they are.
- **lateral.rs `pin_end_ramps`:** a new piece has no history, so it sets the piece's records wholesale (today it keeps
  a slot already on target with its old record, which a second call would leave stale). Doc: "targets: where each end
  must sit before any station push the edit lays onto the piece".
- **wasm/draw.rs `trial_drawn`:** takes how to make the sketch's op from the trial's op; `edits.rs` (reshape, moved
  nodes) and `move_plan.rs` pass it through unchanged.
- **wasm/draw.rs `preview_route`:** its sketch op is the finished op re-pinned at `route_pins`' `drawn` targets
  (`pin_route_ends`), so `finish_single_way`'s extra `Op::Edge`s get the same pins.
- **docs/track-rules.md R5:** "A new track and its ghost, a refused one too, start exactly at the clicked end and
  finish exactly on the drawn rail they join." Check column adds the new test.

## Deletes
- route.rs `end_target_offs`'s `no_push` closure, and its two `- sign * net.spread_push_at(..)` subtractions (now one
  `Rail` read in the helper).
- "push-free" in the doc comments of `end_target_offs` and `pin_end_ramps`.
- Stays: `Network::spread_push_at` (stations.rs:1092 and tests read it).

## Readers, from a search (one owner each)
| Thing | Owner | Readers |
|---|---|---|
| `end_target_offs` | wasm/route.rs:1793 | route.rs:1772, :1774 (`route_end_targets` only) |
| `route_end_targets` | route.rs:1767 | route.rs:1224 (`route_op_as`); its result read at :1451-1452 |
| `pin_end_ramps` | lateral.rs:264 | route.rs:1456 only |
| `trial_drawn` | wasm/draw.rs:458 (fallback clone :464, sketch :468) | draw.rs:168 `preview_route`; edits.rs:479, :726; move_plan.rs:190 |
| `route_shift` (pattern for `route_pins`) | wasm.rs:193, init :441 | route.rs:115 (reset), :1226, :1336; draw.rs:196 |
| `Rail::push_at` / `unpushed_at` | drawn.rs:85, :106 | drawn.rs:91, :107, :225; invariants.rs:257, :476; across.rs:449; new: route.rs |
| `spread_push_at` | drawn.rs:171 | route.rs:1801, :1811, :1817 (go); stations.rs:1092; branch_tests.rs:763-764; polylines_tests.rs:605-606, :745, :751; spread_tests.rs:1522, :1557, :1620 |
| `single_track_pick` (read, unchanged) | route.rs:1607 | route.rs:1808, :2106, :2125 |
| `end_pick` (read, unchanged; `place` is drawn, conns.rs:287, :347) | draw.rs:776 | route.rs:1742, :1815, :2130 |
| `link_pick` (read, unchanged) | draw.rs:884 | route.rs:1803, :1888 |

## What the player will see
When a route is refused at a station whose tracks curve apart ("No room to spread out tracks here.", a switch inside
the curve), its red ghost now starts on the station's rails, as built track would, instead of up to a few metres
nearer the centre line; a refused double is drawn as two rails there. Track that gets built lands exactly where it
does today. No new text. Changelog: none (the refusal came with T-5880, still unreleased).

## Edit time
Per preview: the same picks as now, one `Rail` per met track instead of two lookups, and one extra short vector per
end. On a refused preview only: one walk over the op re-pinning the route's end pieces (one or two). No whole-world
scan, nothing per stop, pair or line, no cache skipped, nothing per edit.

## Derived state
`TrackApi.route_pins`: per-preview scratch like `route_shift` and `route_pieces`, written by `route_op_as`, read by
`preview_route` in the same call, reset in `route_op_at`, never saved. Stored eases are unchanged.

## Production files
- trainworld/sim/src/track/wasm/route.rs#end_target_offs#route_end_targets#route_op_as#route_op_at#pin_route_ends#EndAim
- trainworld/sim/src/track/wasm/draw.rs#trial_drawn#preview_route
- trainworld/sim/src/track/wasm/edits.rs#preview_edge#preview_moved (the `trial_drawn` call only)
- trainworld/sim/src/track/wasm/move_plan.rs#preview_edge_plan (the `trial_drawn` call only)
- trainworld/sim/src/track/wasm.rs#TrackApi (the `route_pins` field and its init)
- trainworld/sim/src/track/lateral.rs#pin_end_ramps
- trainworld/sim/src/track/wasm/offset_tests.rs#t6113_a_refused_ghost_starts_on_the_drawn_rails
- trainworld/docs/track-rules.md (R5 row)
- Read only: drawn.rs (`Rail`), ends.rs (`opened_spreads`), world/reroute.rs, world/ops.rs `apply_spread_updates`,
  net/conns.rs `bundle_pick`.
- **Overlap with open trees:**
  - **t6111 (T-6111):** edits ends.rs (`leads_at` doc), bundle_ways.rs, net/conns.rs (`nearest_pairs`, new fns),
    mend.rs, saves.rs, track-rules R13. None of T-6113's files or functions. No order needed.
  - **t6115 (T-6115, notes/T-6115-plan.md):** edits ends.rs `opened_spreads`, ops.rs `SpreadPlan` docs,
    spread_tests.rs (new test), track-rules R8. T-6113 edits none of those (its test is in offset_tests.rs, its doc row
    is R5). Launch **after T-6115 lands** anyway: T-6115 decides which station-end routes are refused, which is
    exactly what this task's ghost change covers, and the test's turnout shape is checked against its rule.
  - T-6114 (next, not started) will fold `end_target_offs` into one picker; it keeps `EndAim`'s two frames.

## Test and done command
- **offset_tests.rs `t6113_a_refused_ghost_starts_on_the_drawn_rails`** (`api_rich`), scene copied from
  spread_tests.rs `t5880_turnout_on_station_s_refused` part 1 (a double in two pieces, an island on the first with the
  joint `j` inside its S; assert that premise as it does), then the branch from `j` for 1 and 2 tracks:
  - Premise: the preview is refused with `NoRoomToSpread`, and existing rails are unchanged (`snapshot_rails`,
    `assert_rails_unchanged`, 1 mm).
  - 1 track: the ghost's first point (`preview_polylines` on the output and `preview_speeds`) lies within 1.5 cm of
    the drawn position of one of the first piece's rails at `j` (`net.rail(e1, key).point(len)`), and not on the
    push-free spot (the push there is over 0.1 m).
  - 2 tracks: `preview_member()` is true and each ghost rail's first point lies within 1.5 cm of a different one of
    the two drawn rails at `j` (as `assert_anchored_route`'s `check_pts` does for members).
  - Make `preview_polylines` usable by the test where it is (same file).
- **Stop rules:** any existing test whose result changes is a stop (laid pins must equal master's); the new test
  failing in a way the plan didn't predict is a stop: report the shape, expected and got.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `node trainworld/checks/gates.mjs --change fix`
- Budget: "Trip figures, sim" without `--full`; nothing built moves, so no NYC figure diff and no real-save run. No
  WASM interface change, so no boot-smoke.

## Estimate and builder
- About 50 changed lines in route.rs, 20 in draw.rs, a field, a 3-line change in lateral.rs, a ~60-line test, one doc
  row. Similar: T-6098 (+14/-14) about 65 min launch to landing; T-5880 one 68-min run (+274/-181); T-5881 L1 about
  60 min (+247/-285). **About 60 min, Gemini Neon** (track work).

## Gaps, with owners
- Unpinned ends in a refused sketch (quad routes, `beside_on`, the dead-straight unpicked single off a double's
  end): the sketch runs no end step at all, so those ghost ends are not eased. T-6114's ("the ghost's ends are the
  built ends").
- Worth it: after T-6115 this changes only refused ghosts at stations. If the orchestrator would rather save a
  landing, it folds into T-6114 unchanged (that picker needs the same two frames).

VERDICT: simplest
