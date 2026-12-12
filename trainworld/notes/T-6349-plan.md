# T-6349 plan: Construct builds a platform's track whole

Written 12-12 against master 184c533a7. Paths are under `trainworld/sim/src/track/` unless they start otherwise. Read only;
nothing was run. No save is coming (her 12-12: "figure it out from the code"), so the cause below is from the code.

## Neon's check (notes/T-6349-check.md), finding by finding
1. **Joints of more than 2 ports:** taken. `continues_across` lets a platform run across a flying junction, or one whose
   moves don't cross its tracks (stations.rs:1617). The closure now looks at every piece meeting the inside piece's
   end nodes, not only plain joints.
2. **A platform anchored on the outside piece:** taken. For each anchor found, the closure adds all of its platform's
   pieces: its anchor piece plus every hop of its walk, not only the hops.
3. **The 1 m clearance:** taken. `platforms_on` is asked with a 1 m margin, the `platform_clear` the walk uses
   (stations.rs:1018).
4. **Seed only pieces not wholly built:** taken. A built piece can't share a platform with a blueprint one, since the
   walk stops there.
5. **Construct all and disabled pieces (quote vs charge):** taken, then settled by her 12-12 in two steps: "we should
   just have the platform turned disabled as well", then "literally just disable the platform if we construct all, or
   when we disable the track just disable the platform too". So it is stored: the disabled flag, nothing derived.
   - **Disable** in the blueprint panel, on track, also disables every station whose platform sits on that track,
     and the rest of the track under those platforms. **Enable** on track does the same back, so an Enable is never
     undone by the next Construct all.
   - **Construct all** first disables, in the same edit, any station whose platform sits on disabled track (a station
     placed later across a disabled piece, or an older save), with the rest of the track under it, then builds.
   - Why the rest of the track goes with the station: a disabled station is still checked (`check_station` has no
     built or disabled filter, stations.rs:1033; validate.rs:291), so building enabled track against disabled blueprint
     track under its platform would stop the walk with `Built` and refuse Construct all again.
   - The Construct all quote reads the stored flags (`Network::blueprint_cost_items` skips disabled pieces and stations),
     so it matches the charge with no change. The one exception is the leftover case just above, and only until that
     first Construct all (limits).
6. **Single-piece Construct button shows one piece's price:** left as is and named under limits. That price is already
   only the piece's own (it leaves out the junctions it completes, which `construct_cost` adds), and the message after
   the click gives the real charge. A true quote needs a new wasm query and app plumbing; follow-up only if she wants it.
7. **Readers:** lanes_tests.rs:1037 (`construct_cost`, test only) added.

## Cause, from the code
- The refusal is `Issue::PlatformRoom { meets: Meets::Built }` from `room_issue` (net/stations.rs:1281), named by the
  platform walk (`platform_walk_side` :1253), which stops at a plain joint where `continues_across` finds the next
  piece (:1601) or a track on it (:1611) in a different building state. R41 allows a platform across a joint only
  "built or planned alike".
- Construct line takes `line_parts` (wasm/links.rs:238): the line's path pieces, back-only pieces, its crossovers and its
  stops. A path entry is a whole piece, so a piece the end stop stands in is built whole. But where the end stop's
  platform runs across a joint onto the next piece past the line's end (track drawn on past Av E, or a point added under
  the platform; both kept by T-5773), that piece is not on the path. Construct builds one side of the joint only, the
  walk now stops there with `Built`, and the edit is refused. Every time: nothing the player does to Line 1 alone changes it.
- The bill: `construct_cost` (wasm.rs:674) trials that same edit and gives 0 when it is refused, so `line_build_cost`
  (links.rs:231) shows trains only.
- **The cash refusal changed nothing.** `apply_priced` (world/history.rs:63) checks issues before money (`commit_priced`
  fails first), and a money refusal takes the edit back with `restore`, the same unchecked inverse undo uses. So the
  refused-for-money Construct passed the issue check: it was a different set from Line 1 as it is now. Two sequences fit
  the code: (a) she tried Construct all or a longer Line 1, was short of cash, and then cut Line 1 back to Av E (Edit
  stops), leaving the track past Av E off the line, which is the light blue past Av E in the screenshot; or (b) she then
  tried Line 1 alone, which was never constructible. Both reach the same state; the save would only say which.
- One loose end: `let _ = self.restore(inv)` ignores a failed restore. That would leave a Construct applied and unpaid
  (things built for free), not this symptom. The test below asserts a cash refusal leaves the save bytes unchanged.

## The same gap elsewhere
Every Construct builds its ops in `construct_ops_with_plan` (links.rs:279), so one fix covers them:
- **Blueprint panel, one piece** (app/src/ui/Blueprint.tsx:222, `construct` with one edge): constructing one piece of a
  blueprint platform that spans a joint is refused the same way.
- **Construct all** (links.rs:271): only where one piece under a platform is disabled and the other is not. Her call:
  that platform's station and track are disabled (stored), by Disable and, for leftovers, by Construct all itself.
- **Station panel Construct** (app/src/ui/inspector/StationInspector.tsx:277): builds the station only, no track: not hit.
- **Move groups** (`move_plan_construct_ops`, wasm/move_plan.rs:313) build their own set: not changed here (gap).

## Simplest model and invariant
- **Invariant: Construct never leaves a platform on built and blueprint track at once. Constructing any piece a platform
  runs on constructs every piece that platform runs on.** This is R41 kept by Construct, not a new state.
- Nothing is stored: the set Construct builds is grown from the platform walk, which already owns "which pieces a
  platform stands on" (T-5722). No second copy.
- Simpler options ruled out:
  - Relax R41 (let a platform run across a built/blueprint joint): changes a rule she reasons about, and the station
    spread (R16) shifts track on both sides, which built track can't do. Her call, and bigger.
  - Seed from the line's stops only: misses the blueprint panel's one-piece Construct.
  - Cut the far piece at the platform's end and build only that part: more code (the `windows` cut machinery), and
    Construct already builds whole pieces (a terminus mid-piece builds the track past it today). Possible later refinement.

## Changes
- **`platform_closure(seed) -> (pieces, anchors)`**, one function for all three uses below. Its three callers are all
  in wasm/links.rs, so a private `TrackApi` fn there is enough; if the t6349 worker already put it on `Network` in
  net/stations.rs, leave it there. Worklist seeded with the pieces of `seed` not wholly built (`!built` or any planned
  track). A piece is looked at only where one of its end nodes meets a live piece outside the set that is not wholly
  built (any number of ports). For such a piece, every anchor from `platforms_on(piece, 1.0)` joins `anchors` and adds
  all its platform's pieces: its anchor piece (`anchor_of`) and every hop piece of its `platform_walk`. Each piece added
  that is not wholly built goes on the worklist.
- **wasm/links.rs `construct_ops_with_plan`**: unless it is Construct all (`all_active_plan`), take the edge set
  through `platform_closure` before the move-plan roots and the edge ops read it (the `edges.contains` test at the
  T-4085 line must see the grown set). Construct all's set already holds every enabled blueprint piece; it never adds
  disabled ones.
- **wasm/links.rs `set_blueprint_off`** (the blueprint panel's Disable and Enable): the picked edges go through
  `platform_closure`; every blueprint piece and blueprint station it returns gets the same `off` value as the pick, in
  the same one undoable edit. Stations picked on their own are unchanged (a station alone disabled leaves its track as
  it was, which never trips the walk).
- **wasm/links.rs `construct_all_ops`**: `platform_closure` seeded with the disabled blueprint pieces (`edge_off`);
  an `Op::Edge` / `Op::Station` setting `off` for each enabled blueprint piece and station it returns goes first in the
  batch, and those pieces and stations leave the edge and station lists. With nothing disabled, or every platform
  already whole (the Disable rule above), it adds nothing and walks nothing.
- `Network::blueprint_edges`, `blueprint_stations` (compile.rs) and `Network::blueprint_cost_items` (net/costs.rs)
  unchanged: they read the stored flag.
- `construct_line`, `line_parts`, `construct_cost` unchanged: the line quote and the panel's "crossovers only" read
  (`line_plan_info`, wasm/lines.rs:834) go through `construct_ops`, so they price the grown set.
- **wasm/tests/blueprint_tests.rs**: one test, `t6349_construct_line_builds_the_track_under_its_end_platform` (below).
- **docs/track-rules.md**, Stations and platforms: a new row after R42, next free number at landing (R77 unless t6332 or
  t6342 took it, both have the file dirty), in her wording: "When you construct track that a platform sits on, the game
  also constructs the rest of the track under that platform, up to the next joint." Code `platform_closure`,
  `wasm/links.rs` `construct_ops_with_plan`; check the new test. Then a second new row, plain words (draft for her):
  "Disabling track also disables any station whose platform sits on it, and the rest of the track under that platform;
  enabling it does the same back. Construct all disables such a station first." Code `wasm/links.rs`
  `set_blueprint_off`, `construct_all_ops`; check the new test's last steps. R41, R42 and R56 need no rewording (R56
  already says platforms must be built for a line to run).

## What this changes in the t6349 worker's run
- Its main part stands: `platform_closure` and `construct_ops_with_plan` growing the set, the first rule row, and the
  test's line, single-piece and cash cases.
- `held_off` (from the plan's previous revision) and any edits to compile.rs `blueprint_edges`/`blueprint_stations` or net/costs.rs `blueprint_cost_items`
  are dropped (back to master) if it made them.
- New: `platform_closure` also returns the anchors it found; `set_blueprint_off` and `construct_all_ops` call it; the
  second rule row; the test's last steps below.

## Deletes
None.

## Readers, from a search
- `construct_ops` (one owner, `construct_ops_with_plan`): wasm.rs:675 `construct_cost`; links.rs:185
  `construct_with_buses`; lines.rs:846 `line_plan_info`; ferry.rs:86 (ports only, no edges: no change); joins_tests.rs:148.
  lanes_tests.rs:1037 also calls `construct_cost` (test only).
- `construct_all_ops`: links.rs:415 `construct_all`; money.rs:557 `blueprint_cost_items` (the Construct all quote; its
  rows come from `Network::blueprint_cost_items`, net/costs.rs:10, which skips disabled pieces and stations).
- The disabled flag (one owner: `EdgeData.off` / `StationData.off`, written only by `set_blueprint_off` and now
  `construct_all_ops`): read by `blueprint_edges`/`blueprint_stations` (compile.rs:278/:284), `blueprint_cost_items`
  (costs.rs:21, :51, :56, :63), `off_edges`/`off_stations` (links.rs:404/:408, for clockGround.ts:489 and
  stateRowsParts.ts:364/:438, what the map draws as disabled and the Disabled count).
- `set_blueprint_off` (links.rs:422): clockEdits.ts:318 (`blueprintOff`); blueprint_tests.rs:136-179 (its test: the
  pieces there carry no platform across a joint, so it should pass unchanged; if not, stop and ask).
- App callers: clockEdits.ts:308 (`construct`: Blueprint.tsx:222, StationInspector.tsx:277), :310 (`constructAll`),
  :320 (`constructLine`: LineInspector.tsx:616, BusInspector.tsx:389/:430); clockQueries.ts:84 (`lineCost`).
- Platform walk (read only, one owner net/stations.rs): `platforms_on` :1414, `platform_walk` :1312, `continues_across` :1577.

## Test and fixture
- Scene `straight(2, 3000, [(300, "W 2nd St"), (2000, "Av E")])` (docs/test-scenes.md; blueprint, as ttcm's: two
  stops, 120 m platforms, track on past the end stop). Cut a joint under Av E's platform with the player's `add_point`
  at x 2030 (inside its 60 m half; T-5773 keeps a joinable joint there, as lanes_tests.rs:1463 does). Line 1: W 2nd St,
  Av E. No real save has this shape; this is the screenshot's.
- On master it must refuse: `construct_line` gives 1 with `PlatformRoom:Built` in `issue_kinds`, and `line_build_cost`
  equals `line_train_cost` (trains only). If that doesn't reproduce in 2 runs, stop and report the shape needed.
- After the fix: `line_build_cost` is above the trains; with cash below it, `construct_line` is refused `Money:` and
  `save()` bytes are equal before and after; with cash enough, it succeeds, the piece past the joint is built, the
  charge equals the quote, and the line runs.
- A second, short case for finding 2, on a fresh copy: construct the piece past the joint alone (`construct` with that
  one edge, as the blueprint panel does). It succeeds, and Av E's own piece is built too: seen from that piece, the
  anchor stands on the outside piece. Finding 1 (a junction under a platform) gets no case of its own: no scene has
  one, and it uses the same loop over the pieces meeting a node.
- Last steps, for the second row:
  - On a fresh copy, disable the piece past the joint (`set_blueprint_off`). `off_stations` is now Av E and
    `off_edges` holds both pieces under its platform. Enable that piece again: both pieces and Av E are enabled. Undo
    the Enable.
  - Then the Construct all quote (`blueprint_cost_items`) totals the same as the charge, and `construct_all` succeeds:
    W 2nd St and its track are built; Av E and the two pieces under it stay disabled blueprint.
  - The leftover case, by the player's path: on a fresh copy, disable the piece past the joint before Av E is placed,
    then place Av E across the joint. `construct_all` succeeds and leaves Av E and both pieces disabled (`off_stations`
    is Av E). On master both cases are refused with `PlatformRoom:Built`.
- Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (not `--full`: no route or capacity moves),
  `node trainworld/checks/gates.mjs --change fix`. No WASM build, no game run, no benchmarks.

## What the player will see
Line 1's Construct works. Its price now includes the blueprint track under Av E's platform past the joint, and that
piece is built whole, up to its next joint, as Construct already does for a piece a line ends partway along. Constructing
one blueprint piece from the blueprint panel also builds the rest of the track under a platform on it; its button still
shows the one piece's price, and the message after the click gives the full charge. Disabling track in the
blueprint panel also disables any station whose platform sits on it, with the rest of the track under that platform,
drawn disabled on the map and counted with the disabled pieces; Enable brings them back together. Construct all is no
longer refused where a platform sits partly on disabled track: it disables that station and the rest of its track
first, then builds the rest. No new text. Changelog: one `--fix` item in the track
area ("Construct on a line whose end platform runs onto track past the line no longer refuses"), `--note "fixes unreleased
T-5722 (beta only; the Built stop came in 02bb4e936, its message in T-6067)"` so the batch pass can hide it.

## Edit time and derived state
- Edit time ok. Walks only for pieces not wholly built at the edge of the Construct set (a line: its two ends and
  branch points), each one bounded `platforms_on` search. Disable and Enable walk only beside the picked pieces.
  Construct all adds one pass over the pieces for the disabled ones (as `blueprint_edges` already makes) and walks
  only beside disabled pieces; none when nothing is disabled. The quote adds nothing. No cache skipped.
- Derived state: none. The disabled flag is stored, as now; Disable and Construct all keep a platform's pieces and
  station in one state.

## Production files
- `trainworld/sim/src/track/wasm/links.rs#platform_closure#construct_ops_with_plan#set_blueprint_off#construct_all_ops`
  (or `trainworld/sim/src/track/net/stations.rs#platform_closure` if the worker already put it there)
- `trainworld/sim/src/track/wasm/tests/blueprint_tests.rs#t6349_construct_line_builds_the_track_under_its_end_platform`
- `trainworld/docs/track-rules.md`
- Overlap: tw/t5900 changes net/stations.rs (only if the closure lives there: merge risk small); t6332 and t6342 have
  track-rules.md dirty (row numbers only).

## Estimate and builder
About 80 min in all, Neon (track work) or Astra; about 90 lines. For the t6349 worker already running, the Disable and
Construct all part adds about 25 min. Similar: T-6276's fix (+91/-58, one sim rule and a test).

VERDICT: simplest
edit time ok (edge-of-set pieces only; Disable walks beside the pick; Construct all walks only beside disabled pieces)
derived state: none (the disabled flag is stored; Disable and Construct all keep a platform's pieces and station in one state)
visible: Line 1 constructs; the bill includes the whole blueprint piece past the platform's joint; disabling track under a platform disables its station and the rest of its track; Construct all disables such a platform first instead of refusing
limits: Construct builds whole pieces, so a long piece past the platform is built whole (the cut-at-platform refinement is later, if she wants it); move-group Construct not covered; the blueprint panel's one-piece button shows that piece's price only; for a leftover mixed platform (placed later or an older save) the Construct all quote includes its enabled track until that Construct all disables it
gaps: a refused trial still quotes trains only (`construct_cost` gives 0), for any other refusal reason; follow-up only if judged worth it
