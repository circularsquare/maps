# T-6183 plan: fewer tracks off a quad end right after a station carry on (R66)

Scope as of 12-11 ~15:45 (her: "it's already done ... i think its fixed"): test first; fix only if the test fails on
master. The dead-straight unpicked single off a double station end (T-3609's `Join::Auto`, refused `StationCurve`) is
dropped: she can't reach it (the app always sends a track pick at a double's loose end, `trackSnap.ts` `joinPoint`).
Read from master 0fe44a9e9; nothing run. Background: notes/station-end-narrowing-2026-12-11.md.

## Simplest model and invariant

Invariant (R66, R59, E29): **each track drawn off an end carries on one track there; a branch (a turnout) is only off a
track that already carries on across that node.** Only a branch slides past a station's curve.

Nothing is stored for this. The node's saved track pairs already say which tracks carry on
(`Network::has_track_partner`), and `Network::bundle_pick` already says which tracks a new piece will join (free tracks
first). The fix reads those two at the one place that decides to slide; no new state, no repair.

Why it may be broken: T-6170 (41a006adc) added a `branch_end` arm in `wasm/draw.rs` for a plain two-port joint (`End::Node(j)`,
`n == 2`, no platform). After the first double (or single) off a quad's dead end inside a station's curve, the end is
such a joint. The arm tests `hit_on_edge` on the quad, whose free tracks are still pushed (t6115 step 2 keeps their
pushes), so it slides the second piece past the curve as a branch on the first piece, or refuses `BranchNoRoom`. On
8800 (0fd3d81e) that end fell to "unchanged" and `bundle_ends` joined the free tracks one to one. By reading only.

Only an edge-anchored station hits this arm (the piece ends just past its platform, at a plain node). A station node at
the dead end goes through the station arm (`from_node_station`), which slid a second piece on 8800 too: out of scope.

## Step 1: the test, on master first

New test in `sim/src/track/wasm/spread_tests.rs`, `t6183_fewer_tracks_carry_on_off_a_quad_end_past_a_station`:
- Fixture: as `t5880_branch_on_station_s_moves_past_it`'s `make_fixture`, with 4 tracks: a quad piece ending in a bare
  node `j` 80 m past an island station placed on the piece (`add_station_as` kind 3, `TEMPLATE_ISLAND`, 4 tracks), and
  an assert that the push at `j` is over 0.1 m (as that fixture asserts), so `j` is inside the curve.
- Case A, two doubles: a double from `j` straight on aimed at slots 0-1 (`set_route_join`, as t6115 does), then a
  second double from `j` aimed at slots 2-3. Shows: both laid with no issues; the second piece starts at `j`; each of its
  tracks has `track_partner` on quad slot 2 or 3; station spread reaches both new pieces; quad slots' pushes kept.
- Case B, four singles: from `j`, one at a time with `set_route_pick` on slot 0, 1, 2, 3, each to its own point 600 m on.
  Shows: each laid with no issues, starts at `j`, and its track's `track_partner` is the picked quad slot.
- Case C (the `End::Edge` arm): case A's second double started on the quad 3 m before `j` (inside `SPLIT_ROOM`, so
  `split_room` makes it `j`), shows the same as case A.

Run: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6183`. The builder records which cases pass on
master. **All pass: no code change; keep the test, do the wording, done.** Any fails: step 2.

## Step 2 (only if step 1 fails): slide only off a track that carries on

- `wasm/draw.rs` new `joins_only_loose_tracks(net, j, toward, pick, tracks) -> bool`: the tracks `bundle_pick` would
  join at `j` (heading from `j` to `toward`, aim from `pick_aim_at_node` when `pick` names the piece across, lean 0,
  no outer parting) all have no `has_track_partner` across `j`. Same chooser `end_pick` gives `bundle_ends`; for a
  single with a pick it lands on the picked track, as `single_track_pick` does; ties (lean) only order free windows.
- `branch_end`, `End::Node(j)` two-port arm: when `joins_only_loose_tracks` holds, return the end unchanged (one call
  before the hit search). Case C failing alone: the `End::Edge` arm makes the same call when `split_room` would turn
  the end into a plain two-port joint, else stays as is.
- A pick on a carried track (t6115 step 4) still slides. `t5880_branch_on_station_s_moves_past_it` (branch off a
  double through its joint) still slides: both its tracks carry on there.
- t6150 declares `draw.rs#branch_end` for its doc comment only. Putting the check in a helper keeps the overlap to one
  call line in the body; the doc comment gets one clause ("a piece joining only loose tracks at a plain joint carries
  on") that the later of the two rebases settles.

## Step 3: her wording (both paths)

- `app/src/i18n/messages/en.json` `issues.stationCurve`: "Track can't split where a station is curving tracks apart."
  -> "Track can't branch where a station is curving tracks apart." (her 12-11 yes, ask a-57). No other locale has the key.
- `app/src/i18n/context.json` `issues.stationCurve`: says what is refused: a track joined to two of a station's curving
  tracks (a turnout inside the curve); drop "taking fewer tracks off it" and the island dead-end example.
- Comments: `sim/src/track/net.rs` `Issue::StationCurve` doc and `world/ops.rs` `SpreadPlan.refused` doc: "a turnout
  ... on its curve", no "narrowing". `docs/track-and-service.md` (the `StationCurve` paragraph) quotes the string: update the quote.
- en.json, other player strings with split/narrow for a track count: none live. `issues.splitPoint`, `issues.splitRamp`
  mean cutting a piece at a point (kept). `updates.v041Change3`, `v040Change7`, `v040Change13`, `v040Change42` say
  "splits" for a double becoming singles, but are released changelog text: left as published.

## Readers, from a search

| Thing | Readers | Owner |
|---|---|---|
| `branch_end` | `wasm/route.rs:699`, `:701` (preview ends), `:1129`, `:1137` (`route_op_as`) | `wasm/draw.rs` |
| `has_track_partner` | `net/spread.rs:878`; tests `conns_tests.rs:1155`, `:1180` | `net/conns.rs` |
| `bundle_pick` | `wasm/draw.rs:781` (`end_pick`) | `net/conns.rs` |
| `issues.stationCurve` | `app/src/game/issues.ts:42`; `app/src/i18n/context.json:1224`; `docs/track-and-service.md:673` | `en.json:1226` |

## Deletes

- context.json's "taking fewer tracks off it" and "extending fewer tracks off an island station's dead end".
- "or narrowing" in `net.rs` and `world/ops.rs` doc comments.

## What the player will see

A quad ending just past a station can be carried on as two doubles or four singles, one piece at a time, each laid
where clicked and joined to the free tracks, as on 8800. A track clicked on a carried-on track still branches just past
the station's curve. The refusal for a turnout inside a station's curve says "branch" instead of "split".

## Edit time, derived state

Edit time: one `bundle_pick` and up to `tracks` `has_track_partner` reads at one node, per route end at a plain joint
inside a curve. No world scan, no cache skipped, no whole-save work. Derived state: none.

## Production files

- `sim/src/track/wasm/draw.rs#branch_end#joins_only_loose_tracks` (step 2 only)
- `sim/src/track/wasm/spread_tests.rs#t6183_fewer_tracks_carry_on_off_a_quad_end_past_a_station`
- `sim/src/track/net.rs#Issue` (doc comment)
- `sim/src/track/world/ops.rs#SpreadPlan` (doc comment)
- `app/src/i18n/messages/en.json`, `app/src/i18n/context.json`
- `docs/track-and-service.md` (the `StationCurve` paragraph); `docs/track-rules.md` R66 Check column adds the new test

## Done

`agent_cargo.py test t6183` first on master (record results); after any change `agent_cargo.py test` (changed
modules) plus `agent_cargo.py test t6115` and `test t5880`; `npm run check --prefix trainworld/app`;
`node trainworld/checks/gates.mjs --change fix`. Budget row: Rust tests only; no game run, no benchmarks. Changelog:
none on the pass path (no player change); on the fix path one `--fix` item noting it fixes unreleased T-6170.

## Estimate and builder

Gemini Neon (track work). Pass path about 30-40 min (test plus wording); fix path about 60-75 min. Similar: T-6146
builder 27 min plus 6 min, T-5880 builder 68 min.

VERDICT: simplest
