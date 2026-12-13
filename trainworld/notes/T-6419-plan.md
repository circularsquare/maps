# T-6419 plan: 0.4 saves keep one-way stops one way

Written 12-13 against master 445f8ff38, read only (no cargo, no game run). Paths are under `trainworld/sim/src/track/`
unless they start otherwise. The save reads are my own scripts in the planner's scratchpad (`t6419/*.py`).

## What the held Melbourne save can and can't show

- noyaxae's save (`artifacts/trainworld/feedback/discord/bug-reports/1581374730730999848-1-...-day-336.save`) is a
  **beta save**: header level 90, TWT7 body level 15, LRS1 runs, no LOS1, no LLT1. It is the 0.4 game *after* the
  published beta (96ab62b68) converted and re-saved it (T-6337 found the same). A master load of it runs no conversion
  (`migrate_runs` only takes lines with no LRS1; `merge_old_stations` only levels <= 47), so it can't show any
  conversion fault on master. Per line what it does show: notes/noyaxae-melbourne-2026-12-12.md.
- What survived conversion there: 203 one-way singles (131 a to b, 72 b to a), 11 pinned two-way, 667 unset. The
  stations on one-way track (Flagstaff, Melbourne Central x3, Parliament, Southern Cross, Flinders Street, the
  Degraves / Bourke St Footbridge / William St / Little Bourke / Elizabeth St subway stations, Gowrie, Richmond x2,
  Arthur St, Seaholme, Altona, Westona) are still one way: every run that stops there arrives the track's way.
- No stop in it carries a one-way mark (0 of about 440 run stops have `RunStop::one`), and none of its 9 lines is a
  loop, so it can't show the lead either way.
- None of the five 0.4 saves we hold has a single one-way stop mark (LOS1): Korea day-1737, Asahikawa day-324 and
  day-212, world sandbox day-73 (and Sao Paulo day-925 is a beta save). Korea has 159 one-platform stations, all on
  single track, 140 of them on one-way singles, which convert as one-way track.

## Cause (from code)

A 0.4 player makes a station one way in three ways. Two convert intact; the third is dropped on loops:

1. **One-way track** (single's way bits 11-12): `save/decode.rs` `read_old_body` keeps it as `TrackRec::way`;
   `legacy.rs` `station_merge_within` joins two pieces only when their ways match (`join_across`, `Unmerged::Unlike`);
   no load step clears a single's way (every write of a track's way searched). R17 then keeps its platforms one way.
2. **Platform on one track** (`StationData::one`): one-way only on double track in 0.4 too (v0.4.7.4 `one_side`
   needs 2+ tracks); `merge_ops` lays it with `anchor_laid_on(.., sd.one, ..)` on that track. On a two-way single it
   served both ways in 0.4 as now (v0.4.7.4 `leg_heading` reads track ways only), so nothing changes there.
3. **A one-way stop the player set** (LOS1, shift-click): `save/migrate_runs.rs` `derive_legacy_runs` filters the
   marks through `perdir.rs` `legs`, which returns all false when `stops[0] == stops[n-1]`. **Every mark on a loop
   line is dropped**, so on a ring run both ways each marked stop is served on both laps. This matches weik ("the loop
   here is supposed to be one-way stations but it opens as two-way", fixed by removing and re-adding the stops).
   Not confirmed on a save: we hold none with a mark (above).

`runs.rs` `ones_from_old_pins` also returns early on a closed run, but it runs only for LRS1 saves below
`ONES_LEVEL` (81), i.e. 0.5 development saves, never a 0.4 save. Out of scope.

## Simplest model and invariant

- **Invariant: a one-way stop mark read from a 0.4 save becomes `RunStop::one` in the run it serves, unless the stop is
  the line's first or last.** Stored once: `RunStop::one` is already the one owner of "the player set this stop one
  way" (R49); the mark only has to reach it.
- The model is the filter's own rule with the loop exception taken out: today, on an open line, `legs` keeps a mark
  when its stop is interior and `one_stop_side` accepts it. The new filter is exactly that, for every line.
  On a ring the first and last stop are the closing station, where the laps start, so it is treated as R49's end.
- Nothing simpler: the marks are already decoded into `load_table`, and `derive_run_exact_stops` already leaves a
  marked stop out of the lap that arrives on its other side (its `one_stop_side(rules.ones, s)` check); `match_kept`
  ignores marks where `legs` is false, so the loop laps still match. `legs` itself stays as it is: its other callers
  (`match_run` and the cycle code) judge live laps, and changing it would move every ring's matching.

## Changes

- `save/migrate_runs.rs` `derive_legacy_runs`: replace the `legs` filter with "the mark's stop sits at an index other
  than the first or last, and `one_stop_side(&saved.ones, st)` is some". The `pin == Pin::Auto` block after it then
  sets `one` on the run that kept the stop, as it already does on open lines. Its doc line drops "or a loop stop".
- `runs_tests.rs`: new test `t6419_old_one_way_mark_on_a_ring_keeps_it_in_one_lap` (below).
- `docs/track-rules.md` R49: add the test to its tests column (the code column already names `derive_legacy_runs`).
- No change to `legs`, `match_run`, `autofill_in`, decode or encode.

## Deletes

```
save/migrate_runs.rs  derive_legacy_runs: the `self.legs(stops, &saved.ones)` call and the zip filter over it
save/migrate_runs.rs  doc comment words "or a loop stop" (R49 drops marks on ends only)
```

## Readers, from a search (`grep -rn` on master, test files left out)

| Thing | Owner | Readers / writers |
|---|---|---|
| `Network::legs` (unchanged) | perdir.rs:252 | perdir.rs:272 `match_run`, perdir.rs:414, :478, :603, runs.rs:513, save/migrate_runs.rs:94 (the one call that goes) |
| `SavedStops::ones` (old marks, `load_table`) | net.rs:534; emptied by `migrate_runs` | written save/decode.rs:478 (LOS1); written back save/encode.rs:477 (an old save not yet loaded); remapped world/remap.rs:461; read save/migrate_runs.rs:94-117 |
| `RunStop::one` | `line_runs` (R49) | set save/migrate_runs.rs:108, runs.rs:806, :816, wasm/lines.rs:390, :403, :457, wasm/platforms.rs:1018, :1074; cleared runs.rs:452, wasm/platforms.rs:1129, wasm/standin.rs:69, wasm/stopchip.rs:72; read runs.rs:495, :997, wasm/onetrack.rs:217, wasm/order_table.rs:472, :527-528, save/encode.rs:1225 |

## What the player will see

A 0.4 save whose ring line had stops set one way opens in 0.5 with those stops served in one direction only, as in
0.4, instead of on both laps. Removing and re-adding the stops is no longer needed. Saves without such marks open
exactly as today (none of the saves we hold has one).

## Edit time and derived state

- Load only, once per old save: per rail line, one pass over its marks against its stops (as `legs` was). No world
  scan, no cache skipped, nothing per edit or preview.
- Derived state: none. The mark lives in `load_table` until `migrate_runs` empties it, then only in `RunStop::one`.

## First step (about 10 minutes, shows the fault on master)

The held save can't show it (above), so the first step is the test, written before the fix and run on master:

- Fixture: `wasm/tests/scenes.rs` `double_ring()` (stations A-D, both platforms each), a ring line A, B, C, D, A set
  both ways, seeded as t6128's test seeds an old save: `saved_row`, a mark on B for the side lap 0 arrives by and one
  on C for the side lap 1 arrives by, `load_table.lines[l] = row`, clear `line_runs[l]` and `line_back[l]` (a 0.4
  save keeps no return), then `t.w.reload()` (which runs `migrate_runs`, the return fill and `autofill_in`, as a load).
- It must show: B only in lap 0 and C only in lap 1, each entry with `one` set; A and D in both laps;
  `runs_off_path` false. On master it fails: B and C in both laps, `one` false.
- Risk the test also covers: with no stored return, lap 1 is filled after the mark filter. If C (the lap-1 side) then
  lands in lap 1 without `one`, the place to fix is the same `pin == Pin::Auto` block (mark the stop in whichever run
  holds it once the return exists). If that needs more than moving the block after the return is derived, stop and
  report rather than add a branch.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6419`

If it unexpectedly passes on master, stop and report (CLAUDE.md "A test you wrote fails unexpectedly"): the cause is
then not this filter, and weik's 0.4 save is needed before any fix.

## Done command, tests, budget

- `agent_cargo.py test t6419`, then `agent_cargo.py test runs_tests`, `agent_cargo.py test mend_tests`, then the
  default suite `agent_cargo.py test`. Stop rule: t6128's end test and every existing `runs_tests` / `save::tests`
  test stay green; any change in them is a stop and report.
- Budget row: trip figures, sim. No figure diff: no save we hold has a mark, so their loads are byte for byte as on
  master (worth one line in the report, not a run).
- `node trainworld/checks/gates.mjs --change fix`. No changelog item unless the orchestrator wants one (a fixed bug a
  player met: "0.4 saves keep stops set one way on ring lines", area track, `--fix`).

## Production files

- `trainworld/sim/src/track/save/migrate_runs.rs#derive_legacy_runs`
- `trainworld/sim/src/track/runs_tests.rs#t6419_old_one_way_mark_on_a_ring_keeps_it_in_one_lap`
- `trainworld/docs/track-rules.md` (R49 row)

## Estimate and builder

About 30-40 minutes of one worker, from T-6128 (end marks in the same function: 14 lines added, 4 removed) and
T-6392 (the same migration, 41/13 lines, about 18 minutes of Astra), plus the default suite. Builder: Gemini Neon
(track work). One landing.

## Open, for the orchestrator

- weik's 0.4 save (before conversion; the 0.4 game never modifies it) would confirm the loop has one-way stop marks.
  If it shows one-way stations of kind 1 or 2 instead, this plan doesn't cover them: re-plan from that save.

VERDICT: simplest
