# T-7868: deleting one track of a double keeps the other track joined

Written 2026-12-25 by the track lead. One landing, Claude Sonnet, budget row "Trip figures, sim". Found while looking at a player's Lisbon save (`artifacts/trainworld/scratch/orchestrator/reports-2026-12-25/1585855694140219402-trainsworld-lisbon-day-1482.save`).

## What a player sees

They delete one track along a stretch of double in one go. The track that is left looks whole, but trains can't pass from one piece to the next. Lines break or go far around: in that save 11 joints between Apulia and Amorim are cut, and line 82's trains go 161 km where 10 would do. That they were cut this way is likely, not proven.

## Replayed on master (`artifacts/trainworld/scratch/reports-1225/del2.mjs`, results `del2.txt`)

Six runs of built double, 13 to 24 pieces each. Deleting one side of a whole run at once cuts 11 to 23 joints on a run; the other side 0 to 5. Piece by piece: 0. `delete_pick` and `delete_station_track` give the same.

## Cause

`way_conns` (`sim/src/track/wasm/oneway.rs`, from line 288) checks after an edit that each joint's tracks still run the same way, and moves a join that doesn't fit to a track that does. For a neighbor changed in the same edit it reads the ways and records as they will be (`pe_tracks`, from `ops`), but looks them up with `x.slot`, the track's place before the edit. With track 0 gone, the kept track has moved from place 1 to place 0. Its old place finds nothing, so it counts as not fitting, and the join moves to an end of the track being deleted.

## The change

In `way_conns`, one lookup from an end to its track after the edit: the record in `pe_tracks` whose `end[w]` is the end's id (`x.at.id`), as the function already reads for the edited piece itself. None means the track is gone, and a gone track never fits and is never a partner. It replaces all three uses of the old place: `ways.get(x.slot)` in `fits`, `recs.get(m.slot)`, and the partner's `x.slot == ps`. No second pass that repairs joins afterwards.

It only shows where the kept track runs one way, as each track of a usual double does: `way_conns` looks at nothing else.

T-7387's minus button (next update) deletes through the same code: test it too.

## Saves that already have the cuts

`meet_pairs` (`net/conns.rs`) joins ends that meet on load but skips single track. First count on the held saves, this one included: nodes where exactly two single tracks meet end to end within 1 m, in line, both ends joined to nothing. If only this save has them, or every one is of this kind, join them once on load beside the other conversions (goal Saves 1: old saves keep their lines running). If some look meant, stop and report them.

## Tests

- Extend the test that deletes one track of a double (T-5006 or T-4797's) to a run of three pieces, both sides, in one delete: every joint is still joined and a line over it runs the same way as before. It fails on master.
- The same with the minus button's call.
- `del2.mjs` against the tree's WASM (copy it to your scratch folder): 0 cut everywhere.
- The Lisbon save loads with line 82 on its direct way, if the repair goes in.

Track rule: R13 ("joins are stored at laying and survive track additions and deletions"). No new wording. No strings. Changelog: one item.
