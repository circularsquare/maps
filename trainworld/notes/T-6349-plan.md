Plan 2, 12-12: one switch per platform (her call, DECISIONS Stations)

# T-6349 plan 2: one on/off switch per platform, built on tree t6349

Her words: "lets just have them all 3 be bundled and turn them on. and off at once." Disable or Enable on a station, or
on any piece under its platform, switches the station and every piece under that platform together. This replaces the
one-way rule plan 1 recorded here (enabling a piece enabled only it). Still hers: Construct all builds the rest and
leaves a switched-off platform (station and track) out; nothing refuses where switching the platform off answers it.
Orchestrator call: an explicit Construct of a line, station or piece builds what it names whole, switched off or not
(player act first, as explicit Construct already treats switched-off track). Review: artifacts/trainworld/claude-reviews/t6349.md.
Paths under `trainworld/sim/src/track/` unless they start otherwise. Line numbers are master's (a35b56082).

## Cause (unchanged from plan 1)
Construct line builds the path's pieces; where the end stop's platform runs across a joint onto a piece past the line,
that piece stays blueprint, R41's walk stops at the built/blueprint joint and the edit is refused `PlatformRoom:Built`;
`construct_cost` trials it, so the line quote shows trains only. The cash refusal changed nothing (issues are checked first).

## Model and invariant
- **Invariant: a platform is never half built. Its station and the blueprint pieces under it (a platform group) are
  built together and switched together.** R41 stays strict everywhere ("built or planned alike").
- A platform group: stops, every other stop of their stations, and the blueprint pieces their platforms stand on (home
  piece and walk hops), closed transitively (a piece under two platforms joins both groups). Built stops are walked
  through but never switched: a built station can stand on blueprint pieces (station-panel Construct builds the
  station alone), and those pieces must still switch together (check 2, fix 1).
- Kept by three things, each one function:
  - **Explicit Construct** grows its pieces through `platform_closure` (R78, plan 1), switched-off pieces included.
  - **Disable and Enable** write the switch on the whole group (`platform_group`).
  - **Construct all** leaves out every group with any switched-off member, and switches that group's enabled members
    off in the same edit (`held_off`). Its quote prices the network with those switches applied (a trial), so
    every price that reads a switch, the station spread included, matches the charge with no second reader.
- Why Construct all still needs `held_off` when Disable and Enable write whole groups: a group can still end up mixed
  through a lengthened platform (`lengthen_op`), a stop joined to a station, track drawn or joined under a platform,
  or an older save (master's Disable never spread). Copying the switch at each of those writers is the trap the
  review found twice (findings 3 and 5). One read at Construct all makes every mix harmless: no refusal, no half build.
  It is worked out from the stored flags, nothing kept in sync.
- Why not read "off if any member is off" everywhere: the map's per-row flags (`kept.rs` `node_flags`, edge flags) diff
  row by row, and a derived switch would change rows the edit never touched. Stored flags stay the map's truth.
- Ruled out: relaxing R41 for switched-off stations (the t6349 tree): it needed `across_built`, `placed_platforms` and
  the re-enabled-half loop, and still left findings 2 to 4.

## The tree: what stays, what goes
- **Stays**: `platform_closure`, `platform_pieces`, `platform_reaches_joint` (net/stations.rs); the edge set in
  `construct_ops_with_plan` grown through `platform_closure` when not Construct all; `set_blueprint_off` working on a
  computed set; the `anchor_plan` switch copy (changed, below); the test's line, cash and one-piece parts; row R78; the
  `t6349-1` changelog item.
- **Changes**: `platform_closure` loses `include_off` (membership ignores the switch). `disable_set` becomes
  `platform_group(pieces, stops)`, seeded by stops too, one worklist until nothing new: pieces to the stops on them
  (`platforms_on` on boundary pieces, `stops_cut_on` and `homed_ends` on every piece), stops to their station's other
  stops (`station_of`, `station_nodes`), stops to their pieces (`platform_pieces`). The tree's version adds sibling
  stops but not their pieces. Built stops are walked through (their `platform_pieces` join), only their switch is
  left alone; pieces keep the tree's "not wholly built" filter. `anchor_plan`: a new station takes the switch of the track under its platform (as now);
  a stop joined to an existing station takes that station's switch (finding 5).
- **Goes** (review's list and what came with it): see Deletes.

## Changes
- **net/stations.rs `platform_closure`, `platform_group`, `held_off`**. `held_off() -> (pieces, stops)`: the
  `platform_group` of every switched-off blueprint piece and stop, keeping only the members still switched on. Empty,
  no walks, when nothing is switched off.
- **wasm/links.rs `set_blueprint_off`**: Disable and Enable alike take `platform_group(picked pieces, picked stops)` and
  write `off` on every blueprint member (built ones untouched, as now). One undoable edit.
- **wasm/links.rs `construct_ops_with_plan`**: drop the `station_off` filter on stops (finding 1: explicit Construct
  builds switched-off stations, ferry ports and bus stops, as master did) and the re-enabled-half loop. Explicit
  Construct grows `edges` through `platform_closure` whatever their switch. (A built station's switch is already
  cleared where it is stored, stations.rs:949 `off: d.off && !d.built`: nothing to add.)
- **wasm/links.rs `held_off_ops`** (new, beside `set_blueprint_off`): an `Op::Edge`/`Op::Station` switching off each
  member of `held_off()`; empty when it is.
- **wasm/links.rs `construct_all_ops`**: leaves `held_off()` members out of `blueprint_edges()`/`blueprint_stations()`
  and puts `held_off_ops()` first in the batch, only when the batch builds something else: switches alone give no ops,
  so a blueprint that is only a mixed platform is still refused `NothingToConstruct` (check 2, minor). compile.rs is
  unchanged.
- **wasm/money.rs `blueprint_cost_items`** (the Construct all quote): when `held_off_ops()` is not empty, its rows are
  `Network::blueprint_cost_items` read inside `w.trial_with` of those ops (world/history.rs:338), on the network
  Construct all will see; else as now. This covers the station spread, whose prices read the raw switches
  (spread.rs:1691, :1745, through costs.rs:65), which a held set threaded into costs.rs would miss (check 2, fix 2).
  net/costs.rs is unchanged; `blueprint_piece_costs` (the panel's per-piece rows) keeps reading stored flags.
- **wasm/stations.rs `anchor_plan`**: the copy as above.
- **docs/track-rules.md** (Stations and platforms; numbers are the next free at landing): keep R78. Rewrite R79:
  "A station and the blueprint track under its platform share one on/off switch: Disable or Enable on any of them
  switches them all. A new station over switched-off track starts switched off; a platform added to a station takes
  that station's switch." Code `wasm/links.rs` `set_blueprint_off`, `net/stations.rs` `platform_group`,
  `wasm/stations.rs` `anchor_plan`. New row: "Construct all leaves out a platform with any part switched off and
  switches the rest of it off. Construct on a line, station or piece builds what it names, switched off or not." Code
  `wasm/links.rs` `construct_all_ops`, `held_off_ops`, `construct_ops_with_plan`, `net/stations.rs` `held_off`,
  `wasm/money.rs` `blueprint_cost_items`. Both check the new test. R41, R42
  unchanged (strict again).
- **docs/track-and-service.md**, "Disabled blueprint (T-333)" paragraph: add that a station and the track under its
  platform switch together, and Construct all leaves out a platform with any part off.

## Each review finding
1. Explicit Construct skipped switched-off stations but built their track: the `station_off` filter goes; Construct
   line, station panel, ferry redraw and bus lines build what they name, as master did. Test: Construct Line 1 with
   Av E's platform switched off builds Av E and both pieces, and the line runs.
2. A half-built platform reachable through station-panel Construct: Construct all now builds a platform group whole or
   not at all, and explicit Construct grows through the closure, so no platform is ever half built and the strict walk
   has nothing to refuse. Test: Construct all with Av E off leaves Av E's own piece unbuilt; then Enable Av E and
   Construct station succeeds.
3. Enabled station over switched-off track via lengthen or old saves: such a group is mixed; Construct all leaves it
   out whole and switches it off (`held_off`), and Construct line builds it whole by design. Test: the late-placement mix.
4. R41 relaxed for every blueprint station: `across_built` and `placed_platforms` go; R41 is master's again, guarded by
   its existing tests.
5. A joined stop starting switched off alone: it takes its station's switch.

## Deletes
- net/stations.rs: `walk_from` and its `across_built` flag through `platform_walk_side`, `anchor_continues_across`,
  `continues_across` (all their call sites back to master's); the `placed_platforms` push in the station write; the
  `station_off(other.node)` skip in `check_anchor`'s overlap loop; `platform_index`'s `placed` argument and its skip of
  switched-off stations; `platform_closure`'s `include_off`.
- net.rs `Touch.placed_platforms`; net/derive.rs (its two mentions); world/reroute.rs `check` (back to `validate`) and
  `merge_derived`'s entry.
- net/validate.rs `validate_edit` and `check_node_with`'s `placed` argument and switched-off filter.
- wasm/links.rs: the `station_off` retain and the re-enabled-half loop in `construct_ops_with_plan`; the Enable-only
  branch in `set_blueprint_off`.

## Readers, from a search (master)
- Switch flags, stored, one owner each (`EdgeData.off`, `StationData.off`; written by `set_blueprint_off`, `anchor_plan`,
  now `construct_all_ops` through `held_off_ops`): compile.rs:279, :285 (Construct all's set); costs.rs:21, :51, :56,
  :63, :81, :94, :103 and spread.rs:1691, :1745 through costs.rs:65 (quote, read on the trialled network), :143, :158, :168, :177, :184 (panel rows, stored); links.rs:406, :410 (`off_edges`/`off_stations`:
  clockGround.ts:489, trackSnap.ts:107); kept.rs:354, :366 (map rows); store.rs:228, :233 (busway); paths.rs:660 (cut
  keeps it); edit.rs:270 (`edge_off` masked by built), :293; stations.rs:949 (station `off` masked by built);
  encode.rs:1360, :1442.
- `set_blueprint_off`: clockEdits.ts:318 (from blueprintPick.ts:599 `switchPicked`, :611 `enableAll`,
  blueprintStretches.ts:237); edit_fuzz.rs:353; tests joins_tests.rs:144, move_plan_tests.rs:412, spread_tests.rs:2482,
  :2493, :2512, :2806, :2811, blueprint_tests.rs:151-157, :206. App previews: pieceAhead.ts:102 and clockWordPieces.ts:69
  draw only the picked pieces at once; the rest of the group shows up with the network.
- `construct_ops`: wasm.rs:677 `construct_cost`; links.rs:185; lines.rs:847 `line_plan_info`; ferry.rs:86; joins_tests.rs:148.
- `construct_all_ops`: links.rs:415 `construct_all`; money.rs:557 (quote trial). `trial_with`: world/history.rs:338.
- Platform walk (read only): `platforms_on` stations.rs:1414, `homed_ends` :446, `station_of` :77, `station_nodes` :81.

## Test and fixture
`wasm/tests/blueprint_tests.rs#t6349_construct_line_builds_the_track_under_its_end_platform`, rewritten from the
tree's. Scene `straight(2, 3000, [(300, "W 2nd St"), (2000, "Av E")])` with `add_point` at 1100 and 2030 (a joint
under Av E's platform), Line 1 over both stops; `late` places Av E after switching off the piece past 2030.
- Keep: line quote above trains, `Money:` refusal leaves `save()` bytes equal, Construct line builds the piece past the
  joint, charge equals quote, line runs; Construct of the piece past the joint alone builds Av E's own piece too.
- Switching: Disable the piece past the joint: `off_edges` both pieces, `off_stations` Av E. Enable Av E's own piece:
  both lists empty. Undo: back to both off. Enable Av E: both empty. Undo.
- Construct all with the group off: quote total equals charge; W 2nd St and its track built; Av E and both pieces
  unbuilt and still off. Then Enable Av E and `construct(&[], &[Av E])` succeeds (finding 2). Fresh copy: Construct
  Line 1 with the group off builds Av E and both pieces, `off_stations` empty, line runs (finding 1).
- Mix (`late`): Av E starts off, its own piece on, the piece past off. Quote equals charge; `construct_all` succeeds
  with Av E and both pieces unbuilt; after it `off_edges` is both pieces (settled). On master this is refused `PlatformRoom:Built`.
- Built station on blueprint track (check 2, fix 1): fresh copy, `construct(&[], &[Av E])` builds Av E alone. Disable
  the piece past the joint: `off_edges` is both pieces. `construct_all` succeeds and leaves both pieces unbuilt.
- Mixed platform only (check 2, minor): fresh `late` copy; `construct` W 2nd St and the piece west of 1100 explicitly
  (not Construct all, which would settle the mix). `construct_all` is then refused `NothingToConstruct`, and the quote
  is empty.
- Expected change, not a failure: blueprint_tests.rs `blueprint_switched_off_is_skipped_saved_and_undone` switches end
  station `n0` off (:157); its home piece `edges[0]` now switches with it, so the loaded copy's `off_edges` (:164) is
  every edge. Change that one expectation; the undo (:167) puts `edges[0]` back, so :176 stands.
- Existing tests that switch a station alone now switch its track too (spread_tests.rs:2482, :2512, :2806;
  move_plan_tests.rs:412; joins_tests.rs:144). If one fails, stop and ask with what it expected and got.
- Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`, `node trainworld/checks/gates.mjs --change fix`.
  No WASM build, no game run, no benchmarks.

## What the player will see
Line 1's Construct works, its price including the track under Av E's platform past the joint. Disable or Enable on a
station, or on any blueprint piece under its platform, now switches the station and all the track under that platform
together; the extra pieces show up switched a moment after the click. A station placed on switched-off track starts
switched off. Construct all builds everything switched on and leaves a switched-off platform out whole; a platform
left partly switched off (by lengthening it onto switched-off track, adding a platform to a station, or an older save)
is left out too and switched off, instead of refusing Construct all. Construct on a line, station or piece builds it
even when switched off. No new text. Changelog: keep `t6349-1`; add one `track` item "Disable and Enable switch a
station and the blueprint track under its platform together", `--note "supersedes the unreleased one-way rule of T-6349's first build"`.

## Edit time and derived state
- Edit time ok. Disable/Enable walk beside the picked pieces and stops only. Explicit Construct walks only at the edge
  of its set. `held_off` runs on Construct all and on each Construct all quote; it walks only beside switched-off
  members (boundary pieces of the switched-off set), none when nothing is off. Only when a platform is mixed, the quote
  adds one trial of the switch ops (a few ops, no whole-save work). No cache skipped.
- Derived state: `held_off`, from the stored switches on each read, one function behind `held_off_ops` for its two
  readers (`construct_all_ops`, money.rs `blueprint_cost_items`); nothing kept in sync.

## Production files
- `trainworld/sim/src/track/net/stations.rs#platform_closure#platform_group#held_off#walk_from#platform_walk_from#platform_walk_side#anchor_continues_across#continues_across#platform_index#check_anchor#platform_walk#platforms_on#set_station`
- `trainworld/sim/src/track/net/validate.rs#validate#validate_edit#check_node_with`
- `trainworld/sim/src/track/net.rs#Touch`
- `trainworld/sim/src/track/net/derive.rs#is_empty#take_touch`
- `trainworld/sim/src/track/world/reroute.rs#check#merge_derived`
- `trainworld/sim/src/track/wasm/links.rs#construct_ops_with_plan#construct_all_ops#set_blueprint_off#held_off_ops`
- `trainworld/sim/src/track/wasm/money.rs#blueprint_cost_items`
- `trainworld/sim/src/track/wasm/stations.rs#anchor_plan`
- `trainworld/sim/src/track/wasm/tests/blueprint_tests.rs#t6349_construct_line_builds_the_track_under_its_end_platform#blueprint_switched_off_is_skipped_saved_and_undone`
- `trainworld/docs/track-rules.md`, `trainworld/docs/track-and-service.md`, `trainworld/changelog/next.json`
- Most of net/stations.rs, validate.rs, net.rs, derive.rs and reroute.rs is a revert to master; `git diff master` on
  those files after the edit should show only the three new functions and `platform_pieces`/`platform_reaches_joint`.

## Estimate and builder
About 75 min, Neon (track work) or Astra, on tree t6349: reverts 15, `platform_group`/`held_off`, `held_off_ops` and
its two readers 30, test rewrite 25, docs 5. The tree's first build took 18 min (Astra); T-6276 (+91/-58, a sim rule and a test) is similar.

VERDICT: simplest
limits: the panel's per-piece rows and the map show a mixed platform's stored switches until Construct all or a click
settles it; the instant preview of a switch draws only the picked pieces; Construct builds whole pieces (cut at the
platform's end is a later refinement); move-group Construct not covered; the blueprint panel's one-piece Construct
button (Blueprint.tsx:220-230) shows that piece's own price while Construct charges for the rest of the track under
its platform too (the message after the click gives the charge; a true quote is a follow-up only if she wants it).
