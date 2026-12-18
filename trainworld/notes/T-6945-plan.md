# T-6945 plan: drawing track across a platform is refused (PR 57 fix 3, Vulpes1agopus co-author)

**Call made mid-build, 12-18 09:38 (orchestrator, to t6945):** Review findings: artifacts/trainworld/claude-reviews/t6945.md (FIX - 2 findings, plus minor finding 3). Fix all three. 1: emit a separate issue from the track-side loop and map it to issues.trackPlatformBlock; keep PlatformCrossing and its original text for the station side (no station branch in describeIssue); add the new issue to same_issue (reroute.rs), recheck_issues (history.rs), copy.rs and rebuild.rs. 2: drop the tram variant; the string is 'A platform blocks this track.' alone, her sentence. 3: one small helper for the node-station platform span shared with check_station. Then run your full tests (agent_cargo.py test --full) and report. General rule: fix your own code and carry on; ask before you change a test's expected result, loosen or skip a check, or change a rule.

**Call made mid-build, 12-18 09:52 (orchestrator, to t6945):** Heads-up from the orchestrator: T-6905 is landing now and also changes sim/src/track/wasm/beside_tests.rs (t6904_beside_past_a_branch_keeps_the_start_side). Leave that test as master has it unless your fix needs it; if it does, say so in your report. I will rebase your tree onto master after T-6905 lands, before your landing.

**Call made mid-build, 12-18 10:13 (orchestrator, to t6945):** T-6905 and T-6955 have landed. 1) Rebase your tree: node trainworld/checks/agent-tree.mjs rebase t6945. beside_tests.rs t6904_beside_past_a_branch_keeps_the_start_side will conflict with T-6905: keep master's version of that test plus your setup move (Arc to x=700) only if it is still needed after the rebase; resolve, then node trainworld/checks/agent-tree.mjs continue t6945. 2) docs/track-rules.md is free now: name your two tests in the Check column of the row they check. If R10 is at its 5-test cap, put them on the row whose rule they test most directly, or replace R10's weakest test name with the stronger one; say which in your report. Do not change any rule's wording. 3) Add your changelog item: area track, --fix, plain words, --note 'PR 57 fix 3, co-author Vulpes1agopus' (tools/changelog.py add). Then run agent_cargo.py test --full and gates.mjs --change fix, and report with Fate: done.

## What the player will see
Drawing, moving or reshaping track so it crosses an existing platform on the same level is refused while the ghost is
still shown, with the station tool's existing reason "Another track crosses here on the same level. Move the platform or
put one of the tracks on another level." (tram wording for tram track). Crossing past the platform's end, or a full level
above or below, works as before. A crossing an older save already has under a platform stays, and edits near it go
through. Nothing else changes. Goal T4's "it intersects with a platform" refusal becomes true (T4's "refused only in these cases" stays held by
T-6492 and T-6497); no goal gets less true.

## Model (one rule, both directions)
Invariant: **no edit makes a new flat crossing within 1 m of a platform's cover.** Today one predicate (crossing
chainage in a cover span, ±1 m) refuses it from the station side only: `check_anchor` runs for stations the edit
touches, so a crossing track that isn't joined to the station never re-checks it. The fix runs that same predicate from
the track side, inside the crossing loop `validate` already has: for each flat crossing with exactly one edited side,
look up platform covers on the other (unedited) side at the crossing's chainage and push the same
`Issue::PlatformCrossing { node }`. Both sides edited means the platform's own piece is in scope, so `check_anchor`
already covers it. The ±1 m test moves into one small helper both callers use (one owner for the tolerance).
Nothing simpler: re-checking whole stations on the crossed piece (adding it to `scope`) would also flag their *old*
crossings, and the rollback re-check could not forgive those (the crossing is gone before the edit), so old saves would
block nearby drawing. Node stations still exist (a station placed on a joint stays on its node, wasm/stations.rs
`anchor_clear_of` path; `anchor_of` is None for any node with ports, so the platform index never lists them): for the
unedited side `other` at chainage `s`, also test each end node of `other` that has `platform_len > 0` and 1-2 ports,
span `0..platform_reach` from end a or `len - platform_reach..len` from end b, with the same ±1 m helper
`check_station` uses.

## Where it runs, edit time, old crossings
Only in `Network::validate` (edit check, trials, hover previews), never on load. Extra cost: the crossed unedited pieces
go into the existing `anchors_near` + `platform_index` lookup (bounded, `NEAR_REACH_M` 400 m), then one hash lookup per
crossing. Only that lookup's input grows: `scope_set` (which picks the stations `check_node_with` re-checks whole) stays
built from `scope` alone, so stations on crossed pieces are never fully re-checked and their old crossings never flagged. No new
world scan; it reuses `validate`'s existing `self.crossings` pass (already a full crossing-list scan per edit: noted, not
changed). Derived state: none. Old crossings: only crossings on edited edges are looked at, and the existing rollback
re-check in `apply_checked_core` (`recheck_issues` for sketches) forgives a `PlatformCrossing` the scope had before.
Known edge: a station that already has an old crossing in scope also forgives a new one on it (same node); acceptable.

## Track rules (docs/track-rules.md), rows added 0, removed 0
Enforces GOALS Track 4. Changes R10 (it now covers station placement across a crossing too, which no row stated):
- old: "Two tracks whose drawn rails cross on one level where their pieces cross with no branch between them make a flat crossing, which trains run straight over."
- new: "Tracks whose drawn rails cross on one level, with no branch between their pieces, make a flat crossing trains run straight over, never put under a platform."
R10's Code gains `net/validate.rs` `validate`, `net/stations.rs` `check_anchor`; Check gains the two tests below. R42 unchanged.

## Production files
- sim/src/track/net/validate.rs#validate
- sim/src/track/net/stations.rs#check_anchor#check_station#PlatformIndex (helper for the ±1 m span test; `on_piece` read from validate)
- sim/src/track/wasm/spread_tests.rs#t6945_track_across_a_platform_is_refused#t6945_an_old_crossing_under_a_platform_blocks_nothing
- trainworld/docs/track-rules.md (R10), trainworld/docs/track-and-service.md (the flat-crossing paragraph: one sentence, refused within 1 m of a platform whichever is laid second; an older save's stays)
- trainworld/app/src/i18n/context.json (`issues.platformCrossing` translator note: "Refusal of placing a platform" -> "Refusal of placing a platform, or of drawing track across one")

## Readers (one owner: `Network::validate` for the check, `check_anchor` for the station side)
- validate callers: world/reroute.rs:375 `check` (owner), bench.rs:248, bin/realsave.rs:586 (all edges: both sides edited, new loop skips), tests passing all live edges and unaffected: params.rs:921, bridge_tests.rs:54, rebuild_tests.rs:176 and 492, station_sweep_tests.rs:17, water_gap_tests.rs:35
- `Issue::PlatformCrossing`: net.rs:939; stations.rs:1126, 1189, 1220; wasm/stations.rs:625, 918; wasm/copy.rs:91; wasm/rebuild.rs:955; world/history.rs:423; app/src/game/issues.ts:46; app/src/map/toolParts.ts:53 (station tool only); app/src/map/stationSnap.ts:145-163 (station tool only)
- `PlatformIndex::on_piece`: stations.rs:1194 (check_anchor); new reader validate. `anchors_near` in validate: validate.rs:163
- Near-copy left alone: wasm/stations.rs:620-625 (station-with-track tool refuses any flat crossing on its new piece; wider reach, its own rule in track-and-service.md)

## Deletes
- The inline ±1 m span comparisons in `check_anchor` (and `check_station`'s), replaced by the shared helper.

Player text: `issues.platformCrossing` reused as is (all languages); no new string. Changelog: one item, track, `--fix`, note "PR 57 fix 3".

## Tests and done command
Fixture: spread_tests.rs `route`, `place`, and t6206's crossing-single closure (lift it to a module fn).
1. `t6945_track_across_a_platform_is_refused`: double, station at x 2000; a single crossing at 2000 is refused with
   `PlatformCrossing`; the same single at 2300 (past the cover) is accepted; a station on a joint (scenes.rs
   `node_station`) crossed within its platform reach is refused the same way.
2. `t6945_an_old_crossing_under_a_platform_blocks_nothing`: crossing laid under the platform by a raw op in
   `a.unchecked` (an old save's shape, as spread_tests `check` does); then a second single crossing the same piece at
   3000 and a track drawn off the old crossing single's end are both accepted.
Existing t6206 case 3 (station across a crossing) stays green. Run first on master: test 1 fails there.
Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` and `node trainworld/checks/gates.mjs --change fix`
(both allowed for Claude and Gemini workers). Budget row: app logic in Rust; no benchmarks, no game checks.

## Estimate
About 40 minutes, one landing, Astra (as filed) or Neon. Commit carries a Co-authored-by line for Vulpes1agopus.

## Not asked for
- Would she like old saves' crossings under platforms listed somewhere (a load alert naming the stations), so players can fix them? Not built.

## Plan check, answered
1. VERDICT: simplest (same predicate and issue, run from the track side in the loop validate already has).
2. edit time ok (bounded anchors_near on crossed pieces only; no new world scan).
3. derived state: none.
4. visible: as asked.
5. limits: ok (adds a refusal; removes none).
6. gaps: none after the check's fixes (node stations, scope_set, readers); goal T4 still untrue: its "refused only in these cases" held by T-6492 and T-6497.

VERDICT: simplest
