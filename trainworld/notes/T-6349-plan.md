# T-6349 plan: Construct builds a platform's track whole

Written 12-12 against master 184c533a7. Paths are under `trainworld/sim/src/track/` unless they start otherwise. Read only;
nothing was run. No save is coming (her 12-12: "figure it out from the code"), so the cause below is from the code.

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
- **Construct all** (links.rs:271): only where one piece under a platform is switched off and the other is not.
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
  - Seed from the line's stops only: misses the blueprint panel's one-piece Construct and Construct all with a piece off.
  - Cut the far piece at the platform's end and build only that part: more code (the `windows` cut machinery), and
    Construct already builds whole pieces (a terminus mid-piece builds the track past it today). Possible later refinement.

## Changes
- **wasm/links.rs**
  - New private `TrackApi::platform_closure(edges) -> Vec<u32>` beside `construct_ops_with_plan`. Worklist from `edges`:
    at each plain joint (2 ports) between a piece in the set and a live piece outside it that is not wholly built
    (`!built` or any planned track), if a platform runs across that joint (an anchor from `platforms_on` of the inside
    piece whose `platform_walk` hops onto the outside piece), add the outside piece and keep going from it. Only those
    frontier joints are looked at, so Construct all with nothing off does no walks.
  - `construct_ops_with_plan`: take the edge set through `platform_closure` before the move-plan roots and the edge ops
    read it (the `edges.contains` test at the T-4085 line must see the grown set).
  - `construct_line`, `line_parts`, `construct_cost` unchanged: the line quote and the panel's "crossovers only" read
    (`line_plan_info`, wasm/lines.rs:834) go through `construct_ops`, so they price the grown set.
- **wasm/tests/blueprint_tests.rs**: one test, `t6349_construct_line_builds_the_track_under_its_end_platform` (below).
- **docs/track-rules.md**, Stations and platforms: a new row after R42, next free number at landing (R77 unless t6332 or
  t6342 took it, both have the file dirty): "Constructing any piece a platform runs on constructs every piece it runs
  on." Code `wasm/links.rs` `construct_ops_with_plan`, `platform_closure`; check the new test. R41, R42 and R56 need
  no rewording (R56 already says platforms must be built for a line to run).

## Deletes
None.

## Readers, from a search
- `construct_ops` (one owner, `construct_ops_with_plan`): wasm.rs:675 `construct_cost`; links.rs:185
  `construct_with_buses`; lines.rs:846 `line_plan_info`; ferry.rs:86 (ports only, no edges: no change); joins_tests.rs:148.
- `construct_all_ops`: links.rs:415 `construct_all`; money.rs:557 `blueprint_cost_items` (the Construct all quote).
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
- Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (not `--full`: no route or capacity moves),
  `node trainworld/checks/gates.mjs --change fix`. No WASM build, no game run, no benchmarks.

## What the player will see
Line 1's Construct works. Its price now includes the blueprint track under Av E's platform past the joint, and that
piece is built whole, up to its next joint, as Construct already does for a piece a line ends partway along. Constructing
one blueprint piece from the blueprint panel also builds the rest of a platform standing on it, and Construct all builds
a switched-off piece if a platform on it runs onto one that is on. No new text. Changelog: one `--fix` item in the track
area ("Construct on a line whose end platform runs onto track past the line no longer refuses"), `--note "fixes unreleased
T-5722 (beta only; the Built stop came in 02bb4e936, its message in T-6067)"` so the batch pass can hide it.

## Edit time and derived state
- Edit time ok. Walks only at frontier joints of the Construct set (a line: its two ends and branch points; Construct
  all: only beside switched-off pieces), each one bounded `platforms_on` search. No whole-world scan, no cache skipped.
  The line panel's quote runs it once per line read, as now.
- Derived state: none.

## Production files
- `trainworld/sim/src/track/wasm/links.rs#construct_ops_with_plan#platform_closure`
- `trainworld/sim/src/track/wasm/tests/blueprint_tests.rs#t6349_construct_line_builds_the_track_under_its_end_platform`
- `trainworld/docs/track-rules.md`
- Overlap: tw/t5900 changes net/stations.rs (read only here); t6332 and t6342 have track-rules.md dirty (row number only).

## Estimate and builder
About 60 min, Neon (track work) or Astra; about 60 lines. Similar: T-6276's fix (+91/-58, one sim rule and a test).

VERDICT: simplest
edit time ok (frontier joints only)
derived state: none
visible: Line 1 constructs; the bill includes the whole blueprint piece past the platform's joint
limits: Construct builds whole pieces, so a long piece past the platform is built whole (the cut-at-platform refinement is later, if she wants it); move-group Construct not covered
gaps: a refused trial still quotes trains only (`construct_cost` gives 0), for any other refusal reason; follow-up only if judged worth it
