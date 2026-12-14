# T-6441 plan: removing selected track removes the stations on it

**Orchestrator call 12-14 (from the Opus Code written review, finding 5):** a removal that drops only some platforms of a built station also counts as removing something built, so the existing remove question ("Nothing is refunded") asks first (pick_partial_stations, anyBuilt). Same rule as removing any built piece; no new wording.

**Her 12-13 answers (build to these):** a selected busway's bus rapid transit stops go with it too ("busway with bus
stops: yeah they can go too"). No red outline of stations a Remove would take, and no "loses 2 platforms" wording
("we already highlight the track ... no need to say when a station loses only some platforms"). Builds on T-6440
(lands after it): fix the four gaps in notes/T-6441-check.md.

Written 12-13 against master 768f90983 by planner6441 (read only; nothing run). Paths are under `trainworld/sim/src/track/`
unless they start with `app/`. One landing, about 60 min, Astra. Rules: track-rules.md precedence 1 (a removal is a player
act), R35 (removing a station always succeeds; its lines lose the stop); her principle (DECISIONS Track 12-13).

## Simplest model and invariant
- **Invariant (I-pick):** removing a selection removes every platform standing on track the selection removes, and a
  station left with no platform goes with it, in the same edit, by the station removal the planner already does
  (`plan_removal`'s `stations`, the path Remove station takes: `remove_station` is `delete_pieces(&[], &[node])`). Track the
  selection does not cover is never touched, so a part picked up to a station, and the delete tool, keep the station.
- **Nothing is stored or repaired.** Platforms are stored once, on track (`PlatformAt::On { piece, key, .. }`). Today the
  planner treats every station not named in `stations` as staying and keeps platform + 4 m for it. The selection simply
  names the stations and platforms its own track carries, worked out from the targets by one function, `taken_by`.
- **"Any", not "all":** a platform goes when the selection removes any of the track under it. A pick that ends inside a
  platform (a box, or a bundle pick that breaks at a station's middle, T-6440) visibly covers that station; "all" would
  leave it, the complaint again. A part pick and the delete tool stop at platform + 4 m, so they touch no platform
  track and nothing changes for them. Platform track outside the selection stays as plain track, as Remove station
  leaves it.
- **Settled questions:**
  - *2 of a 4-track station's tracks picked:* the platforms on those 2 tracks go with their track; the station stays
    with its other platforms; it goes when none is left. This is what the delete tool already does at a station (T-5430
    `through_station`), and her "delete the stations and the track under them".
  - *Lines at a removed station:* the planner's own station path (links.rs:1215-1238): each line loses the stop and is
    routed through the rest, else shows not running. A line on a dropped platform moves to another one or reroutes,
    as at the delete tool's station today. Nothing new.
  - *Price, refund, undo:* one `Op::Batch`, one undo step, free; nothing refunded for constructed, as now.
- **Why nothing simpler works:** (a) the app listing stations from its world view copies platform reach across joints
  and per-track keys, which Rust owns; (b) taking stations by default changes the delete tool (a dead-end node station,
  the `at` station's last platform); (c) a whole station on any touch takes platforms on tracks she did not select.

## Changes
- **wasm/links.rs**
  - `taken_by(targets) -> Taken { gone: Vec<u32>, drops: Vec<Op> }`, the one owner of the rule. For each target: anchor
    platforms from `platforms_on(e, 0)` (its keys on `e`, index-aligned with `own`); platform `own[i]` is taken when
    `keys[i]`'s slot is in `t.slots` and `requested_intervals` overlaps its stretch on `e` (mid +- half, clamped). Node
    stations at a target's end nodes: per slot `node_station_has_slot`, stretch `node_station_span`; a legacy axis
    station (platform `at()` None) goes whole on any overlap. Skip stations with `berth` or `road`. All of a station's
    platforms taken: `gone`; some: one `Op::Station` without them (`drops`).
  - `without_platforms(old, gone)`: the `Op::Station` that drops platforms, `one: 0`, moved out of `through_station`
    (oneway.rs:223) so both build it one way.
  - `apply_removal(pre, targets, stations)`: `delete_parts`' two passes (plain false, then true when station joins fail)
    with `pre` sketched around each `plan_removal` and run first in the batch, as `track_plan` does. Sets `removal_done`.
  - `delete_parts` and `delete_station_track` call `apply_removal` (no pre / `through_station`'s pre, no stations).
  - New wasm: `delete_pick(edges, slots, parts, stations)` (slots empty: `whole_remove_targets`, else
    `track_remove_targets`; then `taken_by`; `apply_removal(drops, targets, stations + gone)`);
    `pick_removal_report(edges, slots, parts, stations)` (`removal_rows` over `stations + gone`, running `delete_pick`,
    output as `removal_report`); `pick_stations(edges, slots, parts)` (`gone`; empty when the targets are refused).
- **wasm/oneway.rs:** `through_station` uses `without_platforms`; `delete_station_track` uses `apply_removal`.
- **app/src/workers/protocolEdits.ts:** `take?: true` on `removePieces`, `deleteTracks` and the `removal` query; query
  `pickStations { edges, slots?, parts? }`.
- **clockEdits.ts** `applyInner`: `take` sends either op to `delete_pick`. **clockQueries.ts:** `removal` with `take`
  calls `pick_removal_report`; `pickStations` calls `pick_stations`.
- **app/src/game/blueprintPick.ts:** `removePicked` passes take. `removePieces` with take asks `pickStations` first and
  adds them to `stations`, so the question, notice, `leaveAtConfirm` and the page's instant hide (pieceAhead.ts:127)
  all have them. `removeTracks` with take counts them in `what` (`blueprintPick.stationsPicked`, as `removePieces` does).
  Both pass take to `lineEffects` and the op. Delete-tool calls (toolDelete.ts:535, :538) pass nothing: unchanged.
- **app/src/game/remove.ts** `lineEffects`: an optional `take` sent on the query.
- **app/src/main.ts** Delete key: a selected track always goes by `removePicked`, as the bar's Remove does.
- **Docs:** track-rules.md a new R row beside R35 (I-pick, code `taken_by`, the tests below); track-and-service.md
  :798-803 the rule; ui-building.md :1121-1124 (Remove takes the stations on the track) and :1213.

## Readers, from a search (owner in bold)
- **Station removal: `plan_removal` `stations`** (links.rs:922, :1215-1252): `delete_parts` :592, `removal_spans` :106,
  `track_plan` oneway.rs:172/:175, `remove_station` wasm/stations.rs:1912-1917, `removal_rows` links.rs:654 (bus/ferry
  lines take `stations` too, so `pick_removal_report` passes `stations + gone`).
- **Platform drop `Op::Station`: `without_platforms`**: `through_station` oneway.rs:184-224 (built at :223); `taken_by`.
- **`removal_done`** (wasm.rs:74-76, :399; dry save/restore edits.rs:1222, :1230; getter money.rs:510): set at links.rs:586/:599
  and oneway.rs:130/:135, both into `apply_removal`; read by app/src/workers/clockWordPieces.ts:73.
- **The selection's removal: `removePicked`** (blueprintPick.ts:672-678): bar Blueprint.tsx:335, Select tool key
  blueprintBox.ts:718, main.ts:923 and :934; main.ts:926-928 sends one picked piece to `removeThing` today (goes).
- **`removePieces`** blueprintPick.ts:683-710 / **`removeTracks`** :715-768: callers blueprintPick.ts:676-677, toolDelete.ts:535, :538.
- **Op `removePieces`**: clockEdits.ts:233-234, pieceAhead.ts:124-127, clockWordPieces.ts:20/:73 (`hideStations: op.stations`),
  protocolEdits.ts:125, clockWordPieces.test.ts:131-168. **`deleteTracks`**: clockEdits.ts:259-260, clockWordPieces.ts:20, protocolEdits.ts:144.
- **Query `removal`**: clockQueries.ts:70-73, protocolEdits.ts:625; `lineEffects` remove.ts:135, called remove.ts:227,
  blueprintPick.ts:708, :766. Rust `removal_report` callers (unchanged): runs_tests.rs:216-222, crossover_tests.rs:2122,
  t5466_tests.rs:60-61, impact_tests.rs:532, :676.

## Deletes
- main.ts:926-928's track half (one selected piece to `removeThing`); the station half stays.
- `delete_parts`' own pass loop and `delete_station_track`'s run, folded into `apply_removal`.
- The inline `Op::Station` in `through_station`, now `without_platforms`.
- ui-building.md :1213 "(one piece goes as before)".

## What the player will see
1. She double-clicks a stretch of track (or clicks, Shift+clicks or drags a box). It highlights as now.
2. She clicks Remove on the selection bar, or presses Delete.
3. If any of it is constructed, a line is affected or it is big, the existing question comes up, now counting the
   stations too: "Remove 3.1 km of built track and 2 built stations? Nothing is refunded.", with a row per line, e.g.
   "Line 3 will lose its stop at Elm St." Blueprint that no line uses goes at once, as now.
4. The track and every station standing on it disappear. The track under those stations goes where it was selected;
   platform track reaching past the selection stays as plain track.
5. Lines that stopped there lose the stop and run through the rest, or show as not running, as when a station is
   removed on its own.
6. With 2 of a 4-track station's tracks selected, those 2 tracks and their platforms go; the station stays on the
   other 2, and lines that stopped on the removed platforms move to another one or reroute.
7. One Ctrl+Z brings it all back. The notice says "Removed 1.2 km of track and 2 stations."
8. A single click on a piece with a station picks only the stretch between stations; removing it stops short of the
   station, which stays. Delete now does what Remove does here (before, Delete took the whole piece and left platform
   stubs).
9. The delete tool is unchanged: it still stops at a station's platform.

## Not asked for (out of the build until she says yes)
1. A selected busway keeps its bus rapid transit stops when removed. Take those too?
2. Idea: while track is selected, outline in red the stations a Remove would take.
3. Idea: when a station only loses some platforms (2 of 4 tracks), the question could say "Central loses 2 platforms".

## Edit time
- `taken_by` is per picked piece (`platforms_on`: a nearby-anchor lookup, one walk per off-piece anchor; two end nodes).
  No whole-world scan, no cache skipped. `pickStations` runs no trial; `pick_removal_report` is one dry run, as today.
- Already there, not added: `whole_remove_targets` and `plan_removal` call `anchors_by_record` per piece, a scan of
  every platform in the save (net/stations.rs:603-618) inside the loop over picked pieces; a look if a long pick is slow.

## Derived state
None. `taken_by` reads stored platforms each call; the page's `pickStations` answer is only a guess for the question and
the instant hide, the edit works it out again with the same function.

## Production files
- trainworld/sim/src/track/wasm/links.rs#delete_parts#apply_removal#taken_by#without_platforms#delete_pick#pick_removal_report#pick_stations
- trainworld/sim/src/track/wasm/oneway.rs#delete_station_track#through_station
- trainworld/sim/src/track/wasm/pick_removal_tests.rs#* (new) and trainworld/sim/src/track/wasm/tests.rs (its `mod` line)
- trainworld/app/src/workers/protocolEdits.ts#EditOp#ToClock
- trainworld/app/src/workers/clockEdits.ts#applyInner
- trainworld/app/src/workers/clockQueries.ts#removal#pickStations
- trainworld/app/src/game/blueprintPick.ts#removePicked#removePieces#removeTracks
- trainworld/app/src/game/remove.ts#lineEffects
- trainworld/app/src/main.ts (no function name: the anonymous window keydown listener from :830, its Delete branch :917-936)
- trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md, trainworld/docs/ui-building.md

## Done command, tests, fixtures
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`: the existing removal tests passing unchanged is the
  stop rule for the `apply_removal` fold (a changed result there: stop and report). Then `agent_cargo.py wasm`, `npm run
  check --prefix trainworld/app`, one `node trainworld/checks/play.mjs` run (double-click a run through a station,
  Remove: the station is gone), `node trainworld/checks/gates.mjs --change fix`.
- New tests in wasm/pick_removal_tests.rs, from the scene library (docs/test-scenes.md):
  - `double_line()`: `delete_pick` on the run's pieces removes Mid with no platform stub left; line L loses Mid; one
    undo restores `save()` bytes. In the same run, `delete_parts` on the same pieces still keeps Mid (master's behaviour).
  - `double_line()`, part 0 of `main` (up to Mid): `delete_pick` keeps Mid, as `delete_parts` does.
  - `four_track()`: `delete_pick` of slots 0 and 1 of `main` removes B's island on tracks 1-2, keeps the one on 3-4,
    B stays; Local and Express still run.
  - `node_station()`: `delete_pick` of `xm` and `my` whole removes Mid.
  - `pick_removal_report` on the `double_line` pick names L losing Mid; `pick_stations` returns `[mid]`.
- Budget: App logic plus Rust tests, no `--full` (no route or capacity rule moves); no NYC figure diff.

## Player text
No new strings. Reused: `blueprintPick.stationsPicked` and `blueprintPick.trackOf` joined in the removal question
(`remove.question`) and notice (`remove.done`), now also for stations the selection takes; `remove.lineEffect` rows.
Changelog (one item): "Removing selected track also removes the stations on it and the track under them."

## Estimate and overlap
About 250 lines (Rust 120, tests 100, app 40): **50-70 min**, Astra (codex_agent.py). Similar: T-6315 (+303/-76, one Astra
run of 22 min after an Opus plan), T-5816 (+108/-28). T-6440 is independent: with "any", a pick ending mid-station takes it.

VERDICT: simplest
