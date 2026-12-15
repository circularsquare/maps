# T-6611 plan: a crossover stays single when its host goes single and back

**Settled 12-15 (orchestrator 11):** the named test's expectation changes as planned (its crossovers stay 1 track with
records byte-identical; everything else still goes to 2): the spec already says a rebuild leaves crossovers single. A
crossover in the picked track is kept single and the rest is still rebuilt, never the whole rebuild refused (GOALS
Track 4). The new string "A crossover stays single track." goes to her text review at landing.

Read-only plan, 12-15, on master 20d71f182; rewritten after Neon's check (notes/T-6611-check.md, item 5), which found
the first version misdiagnosed the fixture. Paths under `trainworld/sim/src/track/` unless they start with
`trainworld/`. Found by T-6519 (notes/T-6519.md). Nothing was run. **One landing, Astra, about 45 min. Local**: no
field of Network, Tracks/TrackRec, LineSvc or Cycle; no save level; no shared test helper. Rules enforced: R3, R4,
and track-and-service.md "Single track as double" ("a crossover ... stay single and are refused").

## What the marked test really shows
`high_speed_and_tram_track_go_single_and_back` (wasm/double_tests.rs) runs `rebuild_pieces` on every live piece
(`live(&a)`): first to 1 track, then back to 2. The line between the two stations has turnback crossovers. A
crossover is a 1-track piece whose ends are both `Join::Link`, drawn as one smooth S between the host's two tracks
(`crossover_single_data`: +2 m to -2 m over its length). The 58.13 m ramp T-6519 found is that S, and its "linked
ends [None, None]" is the host having gone single. Going to 1 track leaves the crossover alone (it already has 1).
Going back to 2 widens it like any single: `wider_ok` and `unfit` in rebuild.rs have no crossover check, and
`net.crossover(e)` (`host_run`) no longer sees it as one, since its host had 1 track when the plan was made. It
becomes a double piece lying on top of its host's stretch, and `Op::lay` re-eases its kept track's first end: that is
the 3.7 m. The spec already says crossovers stay single in a rebuild; the code never checked.
The first version's side rule (`widen_side`) never fires here: nothing is 2+ tracks when the widen is planned. No
other case was found that needs it: `t6551_panel_track_count_changes` already runs 2 -> 1 -> 2 beside a double with
the rail check on and passes. It is dropped, and its question for Anita with it.

## Model and invariant
**A crossover's track count is never changed by a rebuild: it is a crossover by its own shape (a single with both
ends `Link`, running beside a piece between the same two nodes), whatever count its host has right now.** A widen
or narrow that picks it leaves it as it is, refused with its reason (the whole pick) or skipped and counted in
`last_skipped` (a mixed pick), as the spec says. When its host goes back to double, it is a crossover again, untouched.
**Why nothing simpler works.** `is_crossover_single` reads the host's count, so it forgets a crossover the moment its
host goes single. Storing a crossover flag would be a save field for what the piece's own joins and its neighbour
already say. `orphan_host` already reads that shape for a host that lost a linked piece; it only demands 2+ tracks.

## Changes
1. **compile.rs**: `orphan_host`'s body becomes `Network::beside_host(e, min_tracks)` (same checks, the host's track
   count at least `min_tracks`); `orphan_host(e)` is `beside_host(e, 2)`, so its three readers are unchanged. New
   `Network::crossover_shape(e)`: `is_crossover_single(e) || beside_host(e, 1).is_some()`.
2. **wasm/rebuild.rs `unfit`**: a piece with `crossover_shape` whose count the plan would change is unfit,
   `Issue::AddTrack { why: "Crossover" }`. Level and type changes keep today's handling (not this task).
3. **app/src/game/issues.ts** `"AddTrack:Crossover"`, and the string in `app/src/i18n/messages/en.json` and
   `context.json` (other languages follow the translation pass as for any new string).
4. **Docs.** track-and-service.md "Single track as double": "a crossover" in the refused list gains "(also one whose
   host was made single)". The stale `single_refusal` comment ("a crossover at either end" refuses going single,
   which no code does) loses that clause. track-rules.md: no row changes.

## Readers (search of master 20d71f182)
```
orphan_host          compile.rs:789 (owner) 868 (linked_onto fallback)  wasm/crossovers.rs:1450  wasm/turns.rs:700
is_crossover_single  compile.rs:816 (owner); 20 readers (capacity, cycle, spread, turns, lines, ...), unchanged
unfit                wasm/rebuild.rs:434 (owner) 1128 (plan_edges' cand filter)
wider_ok             wasm/rebuild.rs:410 (owner) 440 776 928 942   (unchanged)
AddTrack why strings app/src/game/issues.ts:76-80 (Tight, NoFit, OneWay, Planned)
```
Owner after: whether a piece is a crossover for a rebuild, `crossover_shape` (its joins and its neighbour).

## Deletes
- The `single_refusal` comment clause above. About 5 lines out, 30 in.

## What the player will see
Making a stretch with crossovers single and then double again leaves each crossover a single crossover. Before, the
crossovers turned into double track lying on top of the line and one end moved about 4 m. Picking only a crossover
and asking for double track is refused with a reason. Changelog (track, fix): "Making track double again no longer
turns its crossovers into double track".
New string for review: `AddTrack:Crossover` -> "A crossover stays single track."

## Not asked for
- Idea: going single leaves each crossover as a short single beside the line with one end loose (its other track is
  gone), until the line is made double again. Refusing to make track with a crossover single, or deleting its
  crossovers with it, would be tidier; worth a task only if she has met it.

## Edit time and derived state
`beside_host` reads the ports at the piece's two end nodes, once per picked single in `unfit`. No whole-world scan,
no cache skipped, no whole-save work per edit or preview. Derived state: none.

## Tests (wasm/double_tests.rs; fixture: `run_stations`; crossover finder: `is_crossover_single`, tests/util.rs:92)
- **high_speed_and_tram_track_go_single_and_back**: the `moves_placed_rails("T-6611", ..)` wrapper goes. **Planned
  expectation change** (orchestrator's OK at launch): the crossovers, taken with `is_crossover_single` before the
  first rebuild, stay 1 track and their stored records equal byte for byte; every other piece goes to 2 as now. The
  widen call still returns 0 (partly done; `last_skipped` counts the crossovers).
- **New**: a crossover alone picked for 2 tracks, its host double: refused, `AddTrack:Crossover`, nothing changed.
- **Kept as written**: the other double_tests, `t6551_panel_track_count_changes`, the crossover and turn tests.
- **Least sure of**: that the crossover's ends are still `Link` after its host went single, and that its host coming
  back double meets its ends where they were drawn (E16 draws a linked end on the track it joins). If any rail check
  still fires on the crossover after the fix, stop and report the piece, end and distance: that would be the host
  coming back on the other side, a separate task.
- **Stop rule**: any other expectation change, or edit table failures above master's in the same run: stop and report
  the test, expected, got.

## Done commands
```
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test edit_table_tests
npm run check --prefix trainworld/app
node trainworld/checks/gates.mjs --change fix
```
Budget: "App logic" row: typecheck for the string; no game run needed beyond the Rust tests, no benchmarks.

## Production files
```
trainworld/sim/src/track/compile.rs#orphan_host#beside_host#crossover_shape
trainworld/sim/src/track/wasm/rebuild.rs#unfit#single_refusal
trainworld/sim/src/track/wasm/double_tests.rs#high_speed_and_tram_track_go_single_and_back#t6611_a_crossover_alone_stays_single
trainworld/app/src/game/issues.ts
trainworld/app/src/i18n/messages/en.json
trainworld/app/src/i18n/context.json
trainworld/docs/track-and-service.md
```

## Goals, order, estimate
- T1: true for rebuilding track with crossovers on it.
- Not the same cause as T-6610 (that one is a station's spread). No {after:}: touches no spread code and not
  `drawn_added_track`, so it can run alongside T-6578, T-6580 and T-6610.
- About 45 worker min (`beside_host` and `unfit` 10, string and typecheck 10, tests 10, runs 15). Builder: Astra.

VERDICT: simplest
