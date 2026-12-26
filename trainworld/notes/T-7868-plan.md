# T-7868: deleting one track of a double keeps the other track joined

Written 2026-12-25 by the track lead. Two landings, Claude Sonnet, budget row "Trip figures, sim". Landing 1 (the fix) can start: plan check PASS WITH FIXES 12-25 (`notes/T-7868-check.md`), all in below. Landing 2 (saves already cut) waits for a count, still running. Found while looking at a player's Lisbon save (`artifacts/trainworld/scratch/orchestrator/reports-2026-12-25/1585855694140219402-trainsworld-lisbon-day-1482.save`).

## What a player sees

They delete one track along a stretch of double in one go. The track that is left looks whole, but trains can't pass from one piece to the next. Lines break or go far around: in that save 11 joints between Apulia and Amorim are cut, and line 82's trains go 161 km where 10 would do. That they were cut this way is likely, not proven.

## Replayed on master (`artifacts/trainworld/scratch/reports-1225/del2.mjs`, results `del2.txt`)

Six runs of built double, 13 to 24 pieces each. Deleting one side of a whole run at once cuts 11 to 23 joints on a run; the other side 0 to 5. Piece by piece: 0. `delete_pick` and `delete_station_track` give the same. So does the new minus button (`remove_outer_track`, T-7387): one side 11 to 23 cut, the other 0 to 5 (`scratch/loopstop/del3.mjs`, `del3.txt`). Live (0.5.1.1, d85d89fc7) has the same lines of code; read, not run.

## Cause

`way_conns` (`sim/src/track/wasm/oneway.rs`, from line 288) checks after an edit that each joint's tracks still run the same way, and moves a join that doesn't fit to a track that does. For a neighbor changed in the same edit it reads the ways and records as they will be (`pe_tracks`, from `ops`), but looks them up with `x.slot`, the track's place before the edit. With track 0 gone, the kept track has moved from place 1 to place 0. Its old place finds nothing, so it counts as not fitting, and the join moves to an end of the track being deleted.

## Landing 1: the change

In `way_conns`, one lookup from an end to its track after the edit, by the track's stored `key`: take it from `net.edge_recs[pe]` at the end's old place (`x.slot`), then find that key in `pe_tracks`. None means the track is gone, and a gone track never fits and is never a partner. It replaces all three uses of the old place: `ways.get(x.slot)` in `fits`, `recs.get(m.slot)`, and the partner's `x.slot == ps`. No second pass that repairs joins afterwards.

Not by end id (`x.at.id`): at a planned junction that id is the junction's own, not the track's, and the lookup would find nothing.

It only shows where the kept track runs one way, as each track of a usual double does: `way_conns` looks at nothing else. The check found no other delete code that uses an old place against new tracks.

### Tests

- Extend `t6551_delete_tracks_keeps_straight_joins` (`conns_tests.rs`, already on R13) to a run of three pieces, each side, in one delete: every joint still joined, and a line over it runs the same way as before. It fails on master. In the same test, `remove_outer_track` on both sides.
- `del2.mjs` and `del3.mjs`, copied to your scratch folder with `lib.mjs` pointed at your tree's WASM (it names master's): 0 cut everywhere.
- In the game, one run: a built double over several pieces, one track deleted along the stretch with the Delete tool in One track mode, then the same with the minus button in the track panel. A line over the kept track still runs, by the same way. Undo gives the double back.

Track rule: R13 ("joins are stored at laying and survive track additions and deletions"). No new wording. No strings. Changelog: one item, "Deleting one track along a stretch of double track no longer leaves the other track cut".

## Landing 2: saves already cut

Being counted and tried out (read-only helper, 12-25); this section is finished from its report. Known so far:

- Its place is beside `pair_met_ends()` in `wasm/saves.rs`, behind a new save level (the Lisbon save is newer than `MET_PAIRS_LEVEL`).
- Only where exactly two single tracks meet in line within 1 m, both ends joined to nothing, neither marked `Join::Loose`, with matching `join_group` (R109).
- Lines that run keep the way they have, as everywhere (R33); line 82 takes its short way when it is next edited. Lines the cut left broken are routed by the load's own mend.
