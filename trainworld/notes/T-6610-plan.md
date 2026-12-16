# T-6610 plan: adding or removing a track at a station moves only that track

**Call made mid-build, 12-16 05:11 (orchestrator, to t6610):** Design round 2 is done: rebase your tree onto master (node trainworld/checks/agent-tree.mjs rebase t6610 from the maps root), then build trainworld/notes/T-6610-plan.md as revised (commit 0e71c5247): a new track's push is solved once, when the edit adds it, as if the platforms were already where Construct puts them; Construct adds no keys and moves nothing. Your existing code mostly stays; the plan says which three parts change. Fold in the plan check's two gaps (trainworld/notes/T-6610-check.md item 5): run the blueprint-add lookup before apply_spread_updates' early return (or add plan.added to that guard), and derive platform_cover's keys from relaid when present, so a platform over a joint is covered as Construct will cover it. Any I3 in t6610_construct_keeps_the_built_single is a stop: report it. Then run the full Rust suite and held saves. A failing test: fix your own code and keep going; stop and ask only before changing a test's expected result beyond what the plan lists, loosening or skipping a check, or changing a rule.

**Call made mid-build, 12-16 05:42 (orchestrator, to t6610):** Neon code review findings: trainworld/notes/T-6610-review.md on master (VERDICT FIX): gate added and relaid in apply_spread_updates on !laid.contains(&sn), so a follow relay can't suppress an explicit laid platform edit on the same station. Check the finding against the code first; fix it if real (with a test only if a cheap one shows it), then run the full Rust suite and held saves and report. A failing test: fix your own code and keep going; stop and ask only before changing a test's expected result, loosening or skipping a check, or changing a rule.

Revised 12-16 (design round 2) on master 5e156dc5b after the t6610 build stopped on this plan's own stop rule
(diagnosis: tree t6610 notes/T-6610-diagnosis.md). Paths under `trainworld/sim/src/track/` unless they start with
`trainworld/`. Found by T-6519. Nothing was run. **One landing, Astra, resumed in tree t6610, about 35 more min.** No
field of Network, Tracks/TrackRec, LineSvc or Cycle; no save level. Rules enforced: R3, R8, R90; precedence 2 over 4.

## What happens on master
t4941 step 3 (blueprint island): cut to one track, the station keeps its platforms on k0, which keeps its +6 m push.
Add a track: `apply_raw` (`pushes_for_tracks`) copies k0's +6 onto the new track k1, laid 4 m beside k0;
`anchor_follow_ops` relays one platform onto k1 ("doubled"); `apply_spread_updates` whole-solves the station and the
centre split moves k0 from +6 to +3.
Beside a **built** single, k1 is added in the blueprint and `anchor_followed` counts only usable tracks, so the relay
waits for Construct. Round 1 solved k1 at Construct: k0 stayed, but the drawn blueprint k1 moved 6 m (+6 copied to 0),
and I3 rightly counts that as a placed rail moving. The blueprint also showed and priced k1 where it would not be built.

## Model and invariant
**Invariant: every track's push is written once, by the edit that adds it, and a relay the game makes never rewrites
it. The added track's push is solved in that edit with the station's platforms where they will stand once it is built
(now, or at Construct), set from its nearest kept track: that track's push plus the room the solve puts between them.**
- Two kinds of followed station in an add: a real relay (k1 usable now; today's `followed_stations`) and a held relay
  (k1 in the blueprint: the platforms `anchor_follow_ops` would lay with `planned` = true). Both are solved the same
  way; a held relay reads the relaid platforms from an override and changes no platform.
- At Construct nothing is added (`added` is new keys only), so the real relay pins every lane to its store; since k1's
  push was solved against those same platforms, nothing moves and nothing is written. Quote equals charge.
- Kept lanes are pinned to their stored push (0 where none). No "old solve" term: a held relay's `before` platforms
  differ from the solve's, so `stored + (new - old)` would move k0 again.
- Removal unchanged: pure losses are skipped (`only_lost_gone_tracks`); a cut to a passing place adds no track, so its
  kept track keeps its push. Whole solve only with nothing kept: no kept lane in the group, a stored push on a dead
  piece, or a `deficit` the pinned lanes break.
**Why nothing simpler works.** Letting Construct move the blueprint track (round 1) breaks I3 and shows the player a
blueprint that is not what gets built. Relaying the platform onto the blueprint track at add time leaves a built
station's trains without that platform until Construct. Folding the strip into `pushes_for_tracks`' copy would
re-predict the relay (which platform lands where) in a second place. Overriding the one station's platforms in the
solve that exists reuses `anchor_followed`, the function Construct itself uses.
**Track rules: rows added 0, wording changed 0, removed 0; 85 before and after.** R3 and R90 already say it; R90's
code cell gains `net/spread/lanes.rs` `spread_delta`, its test cell the new test.

## Changes (status of tree t6610's code in brackets)
1. **world/ops.rs `plan_spread_edits`** [keep, change]: `SpreadPlan::added` from the op walk, **new keys only**: drop
   the planned-to-built clause.
2. **world/ops.rs `apply_spread_updates`** [keep, extend]: real followed stations as in the tree. New: when
   `plan.added` is not empty, call `self.anchor_follow_ops(der, true)` once and take its Station ops for nodes not in
   `followed_stations` whose platforms sit on a piece in `added`: these are held relays. Solve each like a followed
   station, with `relaid` = (node, its PlatformsAt), not strict. The tree's `spread_before` for `before` stays (only its
   pushes are read).
3. **net/spread.rs** [keep, extend]: `SpreadAsk` keeps `added`; new field `relaid: Option<(u32, &PlatformsAt)>`, None
   by default. `station_plats_with` takes an optional override: for that node it reads platforms from the given
   PlatformsAt instead of `node_platforms`. `compute_station_spread` passes `ask.relaid`; the two other callers
   (`planned_spread_with`, the widen path) and `station_plats` pass None.
4. **net/spread/lanes.rs `spread_delta`** [keep, simplify]: with `added` Some, a kept lane's origin is its stored push
   (drop the `old` solve in that mode); an added lane is origin of its nearest kept lane plus its shift minus that
   lane's. Guards as in the tree.
5. **Docs** [keep, reword]: track-and-service.md sentence becomes "Such a relay keeps the push of every track the
   station already had; a track the edit adds is set beside its kept neighbour with the room its platforms will need,
   in the blueprint too (R3)." track-rules.md R90 cells as in the tree.
6. **invariants_tests.rs `moves_placed_rails`** removed, t4941 change [both keep].

## Readers (search of master 5e156dc5b)
```
followed_stations   world/reroute.rs:142 (owner) 145 160; world/ops.rs:176 203
anchor_follow_ops   world/reroute.rs:263 (owner) 141; world/history.rs:507; new: world/ops.rs apply_spread_updates
anchor_followed     net/stations.rs:504 (owner) 307 478; reroute.rs:281 288 (unchanged)
SpreadPlan.added    world/ops.rs plan_spread_edits (owner, sole writer), apply_spread_updates (sole reader)
plan_spread_edits   world/ops.rs:922 (owner); world/reroute.rs:58; world/history.rs:481; ops.rs:1074 (test)
apply_spread_updates world/ops.rs:173 (owner); world/reroute.rs:160; world/history.rs:483 499 (followed = [])
SpreadAsk literals  net/spread.rs:737 750 756 789 1148 1668; world/ops.rs:260 274 (all ..Default in the tree)
station_plats_with  net/spread.rs:897 (owner) 741 894 1817
compute_station_spread net/spread.rs:753 (owner) 739 750 1668; world/ops.rs:260 275
spread_delta        net/spread/lanes.rs:80 (owner); net/spread.rs:1046 (None) 1159
pushes_for_tracks   net/beside.rs:11 (owner); world/ops.rs:472; addtrack.rs:413 (unchanged: the copy is overwritten
                    in the same edit wherever a relay, real or held, follows)
lay_old_loops       loops.rs:520 531 538 563 (adds loop tracks through apply_rerouted: real and held relays apply)
```
Owners after: each track's push, its station's store, written by the edit that adds the track or edits that station.

## Deletes
- The plain whole solve for followed stations; round 1's planned-to-built `added` clause; the `old` term in followed
  mode; `moves_placed_rails` and its t4941 wrapper. About 15 lines out, 60 in.

## What the player will see
Adding a track at a single-track station whose platforms then go onto both tracks (an island cut to one track and given
its second back, or a passing place made double): the track that was there stays put, and the new track bends out at
the platform to make room. Added in the blueprint beside a built station, the new track is drawn and priced where it
will be built, and Construct moves nothing. Changelog (track, fix): "Adding a track at a station no longer moves the
track that was there". No new or changed text.

## Not asked for
Nothing in the build. One question: the doubled island ends lopsided (old track bent 6 m out, new one straight). Fine,
or would she want a way to re-centre a station on purpose someday?

## Edit time and derived state
`added`: O(tracks) per Edge op in the existing walk. The held-relay lookup runs only when the edit adds tracks, one
`anchor_follow_ops` pass over the edit's own pieces; each followed station costs one solve, as today's whole solve.
No whole-world scan in a loop, no cache skipped, no whole-save work per edit or preview. **Derived state: none new.**
`added` and the override live for one edit.

## Tests (wasm/spread_tests.rs; fixture t4941 step 3; `snapshot_rails`, `assert_rails_kept`, `paid`, `track_off_at`)
- **t4941** as in the tree: wrapper gone, rails kept around the cut and the add, planned expectation (k0 +6, no push
  on k1, 10 m at the platform middle). Unchanged by this round.
- **`t6610_construct_keeps_the_built_single`** (tree's test, new expectations): after the blueprint Add a track, k0's
  push is +6, k1 has none and the gap is 10 m at the platform middle already; `paid`: quote equals charge; every rail,
  k1 included, kept to 1 mm across Construct, with no I3.
- **Kept as written:** t4941's other steps, t6554, t6578, edit_table_tests.
- **Stop rules:** any other expectation change; any I3 in either test; held-saves route changes. Report test,
  expected, got.

## Done commands
```
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t4941_add_and_remove_track_preserve_island_faces_and_spread t6610_construct_keeps_the_built_single
venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
node trainworld/checks/held-saves.mjs
node trainworld/checks/gates.mjs --change fix
```
Budget: "Trip figures, sim", no `--full`. held-saves because `lay_old_loops` adds loop tracks (blueprint ones at unbuilt
stations) through these relays; expected no change, old loops' platforms face out.

## Production files
```
trainworld/sim/src/track/world/ops.rs#apply_spread_updates#SpreadPlan#plan_spread_edits
trainworld/sim/src/track/net/spread.rs#SpreadAsk#spread_groups#planned_spread_with#station_plats#station_plats_with#compute_station_spread#station_track_shift
trainworld/sim/src/track/net/spread/lanes.rs#spread_delta
trainworld/sim/src/track/invariants_tests.rs#moves_placed_rails
trainworld/sim/src/track/wasm/spread_tests.rs#t4941_add_and_remove_track_preserve_island_faces_and_spread#t6610_construct_keeps_the_built_single
```
Docs: trainworld/docs/track-rules.md (R90 cells), trainworld/docs/track-and-service.md (anchors paragraph).
**Overlap:** none by file with T-6667, T-6614, T-6603; t6564 edits ops.rs `apply_raw` only. T-6617 changes
`lay_old_loops`, which goes through these relays: land them apart so each held-saves run judges one change.

## a-2026-12-15-22 (the diagonal widen)
About T-6611's end ramps, landed; this plan touches no end or ramp code. Close it unless T-6611's report confirmed it.

## Goals, estimate
T1: true for adding and removing a track at a station after this. Round 1 built in the tree; this round adds the
override, the held-relay lookup and the test's new expectations: about +30/-10. Nearest: T-6611 54 min, T-6580 31 min.
**About 35 worker min** resuming t6610 (override 10, held relays 10, test 5, runs and held saves 10). Builder: Astra.

VERDICT: simplest
