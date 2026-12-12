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
5. **Construct all and switched-off pieces (quote vs charge):** taken by changing Construct all instead. Construct all
   skips the closure. Every blueprint piece that is switched on is already in its set, so the closure could only add
   switched-off pieces, against the player's own switch (her precedence rule: player act first). A platform half
   switched off is refused on Construct all with the Built message, as on master today, and its quote is unchanged. That
   needs an exception row (draft below, wording for her).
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
- **Construct all** (links.rs:271): only where one piece under a platform is switched off and the other is not. Kept
  as a refusal on purpose (Neon finding 5): Construct all never builds switched-off track.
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
- **wasm/links.rs**
  - New private `TrackApi::platform_closure(edges) -> Vec<u32>` beside `construct_ops_with_plan`. Worklist seeded with
    the pieces of `edges` not wholly built (`!built` or any planned track). A piece is looked at only where one of its
    end nodes meets a live piece outside the set that is not wholly built (any number of ports). For such a piece, every
    anchor from `platforms_on(piece, 1.0)` adds all its platform's pieces: its anchor piece (`anchor_of`) and every hop
    piece of its `platform_walk`. Each piece added that is not wholly built goes on the worklist.
  - `construct_ops_with_plan`: unless it is Construct all (`all_active_plan`), take the edge set through
    `platform_closure` before the move-plan roots and the edge ops read it (the `edges.contains` test at the T-4085
    line must see the grown set). Construct all passes its set as it is (Neon finding 5).
  - `construct_line`, `line_parts`, `construct_cost` unchanged: the line quote and the panel's "crossovers only" read
    (`line_plan_info`, wasm/lines.rs:834) go through `construct_ops`, so they price the grown set.
- **wasm/tests/blueprint_tests.rs**: one test, `t6349_construct_line_builds_the_track_under_its_end_platform` (below).
- **docs/track-rules.md**, Stations and platforms: a new row after R42, next free number at landing (R77 unless t6332 or
  t6342 took it, both have the file dirty), in her wording (with her): "When you construct track that a platform sits
  on, the game also constructs the rest of the track under that platform, up to the next joint." Code `wasm/links.rs`
  `construct_ops_with_plan`, `platform_closure`; check the new test. Then an exception row to it, next free E number,
  draft wording for her: "Construct all leaves switched-off track out, and is refused where a platform sits on both
  switched-off track and track it would construct." Code `wasm/links.rs` `construct_ops_with_plan` (`all_active_plan`);
  check the new test's last step. R41, R42 and R56 need no rewording (R56 already says platforms must be built for a line to run).

## Deletes
None.

## Readers, from a search
- `construct_ops` (one owner, `construct_ops_with_plan`): wasm.rs:675 `construct_cost`; links.rs:185
  `construct_with_buses`; lines.rs:846 `line_plan_info`; ferry.rs:86 (ports only, no edges: no change); joins_tests.rs:148.
  lanes_tests.rs:1037 also calls `construct_cost` (test only).
- `construct_all_ops`: links.rs:415 `construct_all`; money.rs:557 `blueprint_cost_items` (the Construct all quote; its
  piece rows come from `Network::blueprint_cost_items`, net/costs.rs:10, which skips switched-off pieces, so Construct
  all must not add them).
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
- Last step, for the exception: on a fresh copy, switch the piece past the joint off (`set_blueprint_off`), then
  `construct_all` is refused with `PlatformRoom:Built` and builds nothing.
- Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (not `--full`: no route or capacity moves),
  `node trainworld/checks/gates.mjs --change fix`. No WASM build, no game run, no benchmarks.

## What the player will see
Line 1's Construct works. Its price now includes the blueprint track under Av E's platform past the joint, and that
piece is built whole, up to its next joint, as Construct already does for a piece a line ends partway along. Constructing
one blueprint piece from the blueprint panel also builds the rest of the track under a platform on it; its button still
shows the one piece's price, and the message after the click gives the full charge. Construct all is unchanged: it
never builds switched-off track, and a platform half switched off is still refused there. No new text. Changelog: one `--fix` item in the track
area ("Construct on a line whose end platform runs onto track past the line no longer refuses"), `--note "fixes unreleased
T-5722 (beta only; the Built stop came in 02bb4e936, its message in T-6067)"` so the batch pass can hide it.

## Edit time and derived state
- Edit time ok. Walks only for pieces not wholly built at the edge of the Construct set (a line: its two ends and
  branch points), each one bounded `platforms_on` search; Construct all and its quote run none. No whole-world scan, no cache skipped.
  The line panel's quote runs it once per line read, as now.
- Derived state: none.

## Production files
- `trainworld/sim/src/track/wasm/links.rs#construct_ops_with_plan#platform_closure`
- `trainworld/sim/src/track/wasm/tests/blueprint_tests.rs#t6349_construct_line_builds_the_track_under_its_end_platform`
- `trainworld/docs/track-rules.md`
- Overlap: tw/t5900 changes net/stations.rs (read only here); t6332 and t6342 have track-rules.md dirty (row number only).

## Estimate and builder
About 70 min, Neon (track work) or Astra; about 70 lines. Similar: T-6276's fix (+91/-58, one sim rule and a test).

VERDICT: simplest
edit time ok (edge-of-set pieces only; none for Construct all)
derived state: none
visible: Line 1 constructs; the bill includes the whole blueprint piece past the platform's joint
limits: Construct builds whole pieces, so a long piece past the platform is built whole (the cut-at-platform refinement is later, if she wants it); move-group Construct not covered; Construct all still refuses a half switched-off platform (exception row); the blueprint panel's one-piece button shows that piece's price only
gaps: a refused trial still quotes trains only (`construct_cost` gives 0), for any other refusal reason; follow-up only if judged worth it
