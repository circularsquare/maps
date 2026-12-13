# T-6424 plan: one rule for passing tracks, by track count

**Call before launch (orchestrator 13, 12-13, the plan check's two gaps, notes/T-6424-check.md):** (1) `station_passing_state` returns 0 for a one-track station (`station_data(n)` none or `one != 0`), so a one-track station on a 2-track piece fed by 1 track stays ineligible rather than showing "on" (upgradeRules.ts reads `passingState > 0` before `oneTrack`). (2) In `fed_by`, a plain joint is a node with exactly two ports on opposite sides (`p.n == 2 && p.side[0] != p.side[1]`, as `side_meet` reads it), so a same-side V-node is never walked through as a straight joint.

Read-only plan, written 12-13 against master 7e3aeaa91 (T-6418 landed as 962cbf651). Nothing was run. Paths are under
`trainworld/sim/src/track/` unless they start with `docs/` or `wiki/`. Her 12-13 (DECISIONS, Stations): "a station has
passing tracks when it has more platform tracks than the line feeding it, at any size ... a single-track line into a
2-platform end station is not offered it."

## Why dropping the exception alone is not enough
The obvious 10-line change (always use `passing_pair_track` in `station_passing_state`, guard on `ps > 0` alone) fixes
only the reviewer's shape: a 2-track end station whose two tracks were both set two-way. A double's tracks default to
one each way (`compile.rs` `default_way`), and `passing_pair_track` needs two tracks of the **same** way. So the
plain shape in her decision, a default double end station fed by a single track, would still read "none" and still
be offered passing tracks (2 tracks become 4). The same holds for a default 2-track station on a single-track line.
Her rule counts tracks, not ways, so the code should too.

## Simplest model and invariant
- **Invariant (I-6424):** a station has passing tracks when, on every side of it where track carries on, it is fed by
  fewer tracks than its own piece has, and track carries on on at least one side. Add passing tracks is offered only
  where this is false (state 0).
- **Fed by:** from each far end of the station's piece (both ends for an anchor; the far end of each of the two
  pieces for a joint station), carry through plain joints onto a piece with the same laid track count, at most
  `PASS_REACH` pieces (so a platform run across a joint, T-5410, and a passing window cut across one, still count as
  one stretch). At the first node that is not such a joint, the feed is the sum of laid tracks on the node's other
  pieces; no other piece means the track ends on that side. Still equal after `PASS_REACH` pieces means fed by as
  many tracks as its own.
- **States, one rule twice:** 2 when it holds counting only constructed tracks and every station piece is built; 1
  when it holds counting blueprint tracks too; else 0. Laid means `passing_track_laid` as now.
  - This makes T-4796's `has_planned_pass` special case unneeded: a click happens only at state 0 (own count <= feed),
    and the cut leaves the old count beyond, so with built tracks only the station still has its old count (not more
    than the feed: 0), and with the planned pair it has 2 more (1), until Construct (2).
- **Nothing stored.** The tracks stay the record (T-3972). A flag would need repair on every edit, undo and old save.
- **Overtakes untouched.** `passes_beside` / `passes_beside_track` keep their walk (capacity, `outer_plat_ops`).
- **Crossovers:** a crossover piece at the station's throat counts as feeding track, so a double end station with a
  scissors behind it is fed by 3 and is still offered passing tracks. (The pair walk read a scissors as a merge.)

## Changes
- **compile.rs**
  - `station_passing_state`: keep the station and piece lookup at its top; replace `pair`, `has` and `has_planned_pass`
    with the I-6424 test, called once without and once with blueprint tracks. Doc comment states I-6424 and her rule.
  - New private helper beside it, `fed_by(e, end, include_planned)`: the feed on one side as above, `None` where the
    track ends. Plain joint here: the node has exactly one other piece, its laid count equals the station piece's.
  - `side_meet` goes back to answering "do the two tracks join", a bool; `passes_beside_track` reads it.
- **passing.rs** `passing_windows`: the guard refuses when `ps > 0`, with no track count. Rewrite the guard's comment
  (:37-40) to drop "a 2-track A A piece still takes a third track"; it still does when it isn't already fed by fewer.
- **wasm/tests/reach_tests.rs**: replace `t6418_two_way_double_at_a_single_track_terminus_still_offers_passing_tracks`
  with `t6424_a_single_track_into_a_double_end_station_has_passing_tracks`, same scene, run twice: default ways and
  both tracks two-way. Each must show `station_passing_state` 2, `passing_cost` NaN, `add_passing_tracks` refused, and
  `node_tracks` still 2. Write it first and run `agent_cargo.py test t6424`: on master the default-ways run must fail at
  the state assert (0). If it passes on master, stop and report.
- **docs/track-rules.md** R82: "A station has passing tracks when it is fed by fewer tracks than it has on every side
  where track carries on; Add passing tracks is offered only where it isn't." Code `compile.rs`
  `station_passing_state`, `fed_by`; check `t6418_end_station_passing_tracks_count_once`, the new test.
- **wiki/station-upgrades.md** "Passing tracks": after "Works at any station on two or more ... tracks", add "A station
  with more tracks than the line feeding it already has them, so a double station on a single-track line isn't
  offered them." (wiki text is not reviewed; keep her voice.)

## Readers, from a search
- `station_passing_state` (owner compile.rs:956; meaning changes as I-6424, values still 0/1/2):
  - sim: passing.rs:41-42 (guard); wasm/links.rs:219-220 (Construct runs `outer_plat_ops` at state 1: a no-op where
    `passes_beside_track` finds no track, per the T-6418 review); wasm/upgrades.rs:142-143 (API).
  - app: workers/clockQueries.ts:33, :38; game/upgradeRules.ts:14, :123 (state > 0 shows "on"). No app edit.
  - tests: overtake/tests.rs:263-276, :448-454, :575-588, :621-628; wasm/addtrack_tests.rs:726;
    wasm/spread_tests.rs:2583-2584; wasm/tests/reach_tests.rs:32, :46-55; wasm/trackflip_tests.rs:444 (offered).
- `has_extra_tracks` (owner compile.rs:949): compile.rs:973, passing.rs:42. Both go.
- `passing_pair_track` (owner compile.rs:905): compile.rs:973 only. Goes.
- `SideMeet` / `side_meet` (owner compile.rs:28, :929): compile.rs:900-901, :906-913. Back to a bool.
- `passes_beside_track` (unchanged): compile.rs:892; passing.rs:337. `passes_beside`: overtake.rs, capacity.rs.

## Deletes
- `has_extra_tracks`, `passing_pair_track`, the `has_planned_pass` block in `station_passing_state`, and the
  `SideMeet` enum (its Ends answer was read only by `passing_pair_track`).
- The T-6418 mid-build 2-track threshold (it lived in `station_passing_state`'s `pair` choice).

## What the player will see
A station shows passing tracks as on, and isn't offered them, whenever it has more tracks than the line feeding it:
a double end station on a single-track line, a double station on a single-track line, a quad fed by doubles (as
now). A station with as many tracks as the line around it (a double on a double, a quad on a quad, or one whose
throat has crossovers) is still offered them, and adding them works as before. Some stations in old saves that were
offered passing tracks now show them as on; no track changes. Overtaking and line capacity don't change. No new
player text.

## Edit time and derived state
- Edit time ok: per station, a few node lookups along at most `PASS_REACH` pieces per side, cheaper than today's
  pair walk; no new scans, no cache skipped, no whole-save work.
- Derived state: none.

## Existing tests to watch
Expected to pass unchanged (read, not run): `t4765_an_aa_anchor_takes_passing_tracks` (fed by 3 at X and 2 at M),
`t4796_four_track_aabb_joint_station_becomes_six_tracks` (both far ends dead before: 0), the overtake test at
:575 (crossovers at the throats: fed by 5), `t6418_end_station_passing_tracks_count_once` (both ends dead before).
**Stop rule:** if any existing test's state or offer assert fails, stop at the first one and report the test and the
station's shape (it is then her rule's call); don't change its expectation.

## Production files
- trainworld/sim/src/track/compile.rs#station_passing_state#fed_by#side_meet#passes_beside_track#has_extra_tracks#passing_pair_track#SideMeet
- trainworld/sim/src/track/passing.rs#passing_windows
- trainworld/sim/src/track/wasm/tests/reach_tests.rs#t6418_two_way_double_at_a_single_track_terminus_still_offers_passing_tracks#t6424_a_single_track_into_a_double_end_station_has_passing_tracks
- trainworld/docs/track-rules.md
- trainworld/wiki/station-upgrades.md
- Read only: wasm/links.rs, app/src/game/upgradeRules.ts.

## Done command, fixture, budget, builder
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (overtake tests unchanged: capacity untouched);
  `node trainworld/checks/gates.mjs --change fix`.
- Fixture: `terminus_track(3000.0)` plus the single feeder, as the replaced T-6418 test builds it (reach_tests.rs).
- Budget row "Trip figures, sim" without `--full` (routes and capacity don't move); no figure diff. No game run.
- Changelog: one raw item, area stations, `--fix`, `--note "follows unreleased T-6418"`: a station with more tracks
  than the line feeding it shows passing tracks as on and isn't offered them.
- Overlap: T-6416 touches compile.rs (other functions); check at launch.
- Builder: Gemini Neon. Estimate **35-45 min**, above the task's 30: about +40/-60 lines and one test. T-6418 took 72
  min launch to landing (+65/-33) including a review and a mid-build change.

VERDICT: simplest
edit time ok
derived state: none
visible: double stations on single-track lines, end or through, show passing tracks as on and aren't offered them
gaps: a station whose piece has more tracks than platforms is counted by its tracks, not its platforms (rare; the
button always lays a platform on each new track)
