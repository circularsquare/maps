# T-6647 plan: lengthening onto track drawn off the curve is built

**Call made mid-build, 12-16 18:53 (orchestrator, to t6647):** Orchestrator: Neon's review is VERDICT ok (artifacts/trainworld/review/T-6647-code-review.md); its two risks are known limits I file as a follow-up, not for you to fix here. Now run t5230, the module tests, the edit-table tests and agent_cargo.py test --full, then the source gates, and report. A failing test: CLAUDE.md 'A failing test'. A rebase conflict: agent-tree.mjs continue t6647, never git add.

**Call made mid-build, 12-16 19:04 (orchestrator, to t6647):** Orchestrator, after Neon's diagnosis (r-f1f735b1): t5230's 280 m case is review limit 2 (a continuation with a permanent TrackRec off from an asymmetric spread) and belongs to T-6762, not this landing. Restore t5230 step 7 to master's 220 m lengthen exactly as master has it (master's expected results, nothing loosened); keep lengthen_onto_connector on t6647. Then agent_cargo.py test --full, the edit-table tests, the source gates, and report.

Read-only plan, 12-16, on master 157650394 (T-6727 082dbfb4c and T-6728 a616b40b5 in; T-6625 in tree t6625, not
landed). Paths under `trainworld/sim/src/track/` unless they start with `trainworld/`. Nothing here was run.
**One landing, Astra, about 75 min, after T-6625 lands.**

## What master does now (read from code)
- The refusal the task names is gone: T-6727 deleted `Meets::Shift`, and t5230's last step now expects the 220 m
  lengthen built. But that platform (290 +- 110) ends at 400 m, exactly at the joint, so no platform lies on the
  connector and the test proves nothing about the case.
- A longer lengthen (280 m: 150-430) runs 30 m onto the connector. The lanes (`lanes_around_in`, `lane_corridor`)
  cover it, but `way_out` still refuses the step onto it (`holds_own_shift`: the connector's own end ramp holds the
  spread), so the connector gets **no push** under the platform. Its spacing there is its own ramp, which narrows
  from the first metre, so `strips_clear` should refuse with NoRoomToSpread. If the step were simply allowed, the
  connector would carry its ramp plus the push: twice the spread at the joint, and `stale_ends` would then ease
  either end at random (both pieces changed push; `end_eases`' room order ties at 0 on both sides).

## Simplest model and invariant
**Invariant: at every joint a station's platform covers, the rails meet station-free (`holds_own_shift` is false
there), so the station's push alone gives its platform its spacing.** Beyond the platform T-6576's stop keeps it
(the walk stops, the push holds to the joint). Under the platform the walk can't stop, so:
1. `way_out` takes a step across a joint the platform span itself crosses (`over` > 0), whatever the records hold;
   `holds_own_shift` stops only the curve beyond the platform. The push then covers the connector as it does track
   laid before the station.
2. Right after the spread batch, for each edited station, each joint its platform walk crosses where
   `holds_own_shift` holds, the outward end (the one the walk enters, farther from the station) is eased in the drawn
   frame. Both sides now carry the same push there, so the drawn frame gives the station-free meet: the connector's
   end ramp loses exactly the copy of the push it held. The pair then meets, so `stale_ends` never sees it.
After this the network is the same as if the connector had been laid before the station (test 5 checks it).

**Why nothing simpler.** Allowing the step alone double-pushes and leaves the eased end to chance. Easing before the
solve needs the station-free frame, which T-6625 deletes (`EndFrame::Laid`); doing it after, in the drawn frame,
uses only what stays. A rule in `stale_ends` (ease the end holding a ramp) fails for a straight-on double that holds
the shift in its own offset (t6414). Storing who owns a ramp is a new save field for what the walk direction gives.

**Track rules (goal T8): rows added 0, removed 0.** This is the only sane reading of R42 (not in its refusal list),
R89 (no spacing change beside a platform: the connector's ramp under the platform breaks it) and R59 (the station's
edit eases only the continuing track's end). Changed columns only, wording unchanged:
- R59 code column: adds `net/spread/way.rs` `way_out`, `covered_shift_ends`.
- R89 check column: adds `wasm/offset_tests.rs` `t6647_lengthening_onto_track_drawn_off_the_curve`.

## Changes
0. **First run, before any edit (about 10 min):** write test 2 below and run it alone on master. Expected: fails
   (NoRoomToSpread, or a spacing or meet assert). Report which. **Stop rule:** if it passes on master, stop: T-6647
   closes with the strengthened t5230 and test 2 as its proof, no production change.
1. **net/spread/way.rs `way_out`:** the step filter at the inline `track_step` takes the step when the leg started
   past this piece's end (`over` > 0, worked out before the step as today); otherwise unchanged. The branch loop and
   `walk_legs` are unchanged (a platform can't cross a junction, R42).
2. **net/spread/way.rs, new `Network::covered_shift_ends(n) -> LaidEnds`** beside `holds_own_shift`: from
   `anchor_of(n)`, `anchor_keys`, `platform_walk_from(e, mid, keys, half platform)`; for each hop, for each key
   pair across the hop's joint where `holds_own_shift(near end, entered end)`, push `(hop.piece << 1 | hop.end, key)`
   into `tracks`. A node station (no anchor) gives none.
3. **world/ops.rs `apply_spread_updates`:** after `apply_batch(self, spread_ops)` and only when `spread_issues` is
   empty: the union of `covered_shift_ends` over `laid` (the edited stations), `end_ops` on it, applied and merged into
   `inv`, `t`, `der` the way the `stale_ends` block does. Read `holds_own_shift` before the spread batch (records the
   batch doesn't change, so either works; before is clearer).
4. **docs/track-rules.md:** R59 and R89 columns as above.

## Readers, from a search of master 157650394
```
way_out          net/spread/way.rs:355 (owner) 284 (pushed_pieces, test)  net/spread/parting.rs:96 (spread_walk)
                 net/spread.rs:838 1270 (start inside the piece: over 0, unchanged) 1286 1297 (from span: affected)
holds_own_shift  net/spread/way.rs:338 (owner) 175 (walk_legs) 372 387 (way_out)  net/spread.rs:1611 (room_out)
apply_spread_updates  world/ops.rs:189 (owner)  world/history.rs:483 499  world/reroute.rs:160
end_ops          world/reroute.rs:405 (owner) 119  world/history.rs:468  world/ops.rs:376  wasm/mend.rs:253
stale_ends       ends.rs:125 (owner)  world/ops.rs:375      meeting_pairs  ends.rs:116 (owner)  ops.rs:324 1115
platform_walk_from  net/stations.rs:1251 (owner) 59 1173 1322 1340 1378 1456 1478 1503  wasm/stations.rs:890 998
                 1430 1493  wasm/draw.rs:1199  wasm/polylines.rs:557 741  (read only)
```
Owners after: a track's shift, its `TrackRec` offset and `TrackEase` list; a push, `Station::spread`; which end eases
at a covered joint, `covered_shift_ends` (walk direction). Nothing moves owner.

## Deletes
- Nothing in production. t5230's comment "The longer platform reaches the connector's own shift." goes (its step now
  reaches onto the connector and says so).

## What the player will see
Lengthening a station's platform onto track you drew off its curve is built: the platform runs onto that track, the
tracks keep the station's spacing along the whole platform, and the curve back to the track's own spacing starts past
the new platform end. Before, it was refused for room to spread (step 0 confirms the message). The same holds for a
station placed or edited so its platform covers such a joint. Changelog (track, fix): "Lengthening a station onto
track drawn off its curve is no longer refused". No new or changed text.

## Not asked for
Nothing. (Placing a station across such a joint is the same fault, fixed by the same step.)

## Edit time and derived state
Per edited station: one platform walk per side over half its length (the walk placement already runs), two
`track_laid_at` reads per track per joint crossed, `end_ops` on the eased ends only. No whole-world scan in a loop,
no cache skipped, no whole-save work per edit or preview. Derived state: none; the eased end is read from stored
records and the walk at the act.

## Production files
```
trainworld/sim/src/track/net/spread/way.rs#way_out#covered_shift_ends
trainworld/sim/src/track/world/ops.rs#apply_spread_updates
trainworld/docs/track-rules.md
```
Tests (not declared at launch):
```
trainworld/sim/src/track/wasm/offset_tests.rs#t5230_spread_quad_extend_and_outer_delete_preserve_positions#t6647_lengthening_onto_track_drawn_off_the_curve
```

## Tests
Fixture: t5230 step 7 (`api()`, `add_route`, `add_station_as`, `node_near`, `snapshot_rails`, `assert_rails_kept`,
`compute_station_spread_full`), all in or used by wasm/offset_tests.rs.
1. **t5230 step 7, strengthened** (the goal's test): lengthen to 280 (platform 30 m onto the connector). Built; the
   checks of test 2 below, items a-e.
2. **New `t6647_lengthening_onto_track_drawn_off_the_curve`:** for side and island, on 2 and 4 tracks: a piece 0-400,
   station at 290, 200 m; a free extension drawn from the station end node to (1000, 0) (drawn after the station,
   so it holds its own ramp); snapshot; lengthen to 280. Must show:
   a. the edit is built (returns 0);
   b. every track's drawn rails meet at the joint within 1 mm;
   c. station-free rails meet at the joint (`track_laid_at` both sides within 1 mm);
   d. along the whole platform, every 5 m on both pieces, each track's drawn offset equals its offset at the
      platform middle within 1 mm (no narrowing, no double push);
   e. the stored pushes equal `compute_station_spread_full` within 1 mm in `d` and windows (as if laid before);
   f. `undo` puts every rail back within 1 mm of the snapshot; redo, then lengthen back to 200: built, b holds.
- **Stop rule:** any other test whose expected result changes (for example a t5880 or t6414 step that expects no push
  on an extension after a lengthen onto it), or `edit_table_tests` failures above master's in the same run: stop and
  report the test, expected, got. A refusal from `spread_clear` in a row of test 2 is the known risk below: report.

## Done commands
```
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6647 t5230
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test edit_table_tests
node trainworld/checks/gates.mjs --change fix
```
Budget: "Trip figures, sim"; no figure diff in the tree, no benchmarks, no game run (no app change).

## Order, overlap, estimate
- **After T-6625** (tree t6625): it changes `apply_spread_updates`' `end_ops` call and `end_ops`' signature (the frame
  argument goes); the new call here must be written against that. No other shared function (T-6625's parting.rs and
  ends.rs edits are not touched here). T-6726 (joins left apart) also reads `end_eases`' dropped ramps: if a row's
  ease doesn't `fit`, b fails; that is T-6726's fault, report it.
- About 75 worker min: step 0 10, way_out and the helper 15, ops wiring 10, tests 20, full suite and edit table 20.
  Nearest: T-6578 54 worker min, T-6728 37, T-6580 31 (Astra, agent-tokens.jsonl); T-6576 118 launch to land.
- **Least sure of:** during the solve the connector still holds its old ramp, so `spread_clear` and `strips_clear`
  read it as pushed twice near the joint. Wider only, so strips pass, but a parallel track within about one push of
  the connector's outer track could be refused falsely. No test shape has one; if a row meets it, report.

VERDICT: simplest
