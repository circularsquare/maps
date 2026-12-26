# T-7868: deleting one track of a double keeps the other track joined

Written 2026-12-25 by the track lead. Two landings, Claude Sonnet, budget row "Trip figures, sim". Landing 1 (the fix) can start: plan check PASS WITH FIXES 12-25 (`notes/T-7868-check.md`), all in below. Landing 2 (saves already cut) is written below from the count of 12-25; check PASS WITH FIXES (`notes/T-7868-check2.md`), all in below; it goes into 0.5.2 as soon as landing 1 is on master (orchestrator, 12-25). Found while looking at a player's Lisbon save (`artifacts/trainworld/scratch/orchestrator/reports-2026-12-25/1585855694140219402-trainsworld-lisbon-day-1482.save`).

## What a player sees

They delete one track along a stretch of double in one go. The track that is left looks whole, but trains can't pass from one piece to the next. Lines break or go far around: in that save 10 joints between Apulia and Amorim are cut, and line 82's trains go 161 km where 10 would do. That they were cut this way is likely, not proven.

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

After landing 1, or the next delete cuts them again. Same budget row. Scripts and outputs of the count: `artifacts/trainworld/scratch/cutjoints/`.

**How common.** Of the 119 held saves only the player's Lisbon save has such joints, 10. That says little: the fault came in on 12-01 (703efb9c8) and only 10 of the saves are at level 90 or newer. Live has it until 0.5.2, so more will come. A player can mend a stretch by adding a track along all of it and taking the same track off again (replayed, 10 of 10 on Lisbon); nobody would guess that.

**The change.** One step on load beside `pair_met_ends()` (`wasm/saves.rs`, about 358), for saves older than a new save level. It joins two track ends when all of this holds:

- the node has exactly two pieces, on opposite sides of it, one track each, and no platform;
- both ends are joined to nothing, and neither is marked `Join::Loose`;
- the rails meet in line within `LEAD_M` (0.5 m, the tolerance the code already uses; Lisbon's gap is 0);
- `join_group` matches (R109);
- the tracks' directions already fit: both two-way, or both one-way the same way along. So no track changes direction on load and no red one-way mark appears. Two that don't fit stay as they are.

It is a pass of its own. Don't loosen the single-track test in `net/conns.rs` (about 620): that code also runs after every edit (`world/reroute.rs`, about 134) and pairs when only one end is free (about 637), which would add joins at 8 junctions in the Sao Paulo, Boston, New York and rateast saves.

**Lines.** Joining moves no line that runs (R33). Line 82 of the Lisbon save keeps its long way at load and takes the short one when it is next routed: in the replay, the edit that joined the stretch took it from 296 to 144 km.

A line the cut left broken needs a routing step of its own: at these save levels nothing on load routes a broken line (`mend_old_cycles` and `relay_detours` in `saves.rs` run only for older saves or lines already mended). So, right after the joins and before `rebuild_service()`, and only when at least one joint was joined: each rail line that fails `check_line` is routed on the track that is there (`CycleInput::on_track`, then `check_route_with`), as an edit does it. No crossover is laid here. A line that still finds no way stays as it was and says what is missing (T-7845). Lines that run aren't looked at.

**Tests.** Extend `t7209_her_legionowo_split_joins_on_load` (`mend_tests.rs`, it already tests the older joining step), no new test: a run of singles with its joins taken out, at the old level, loads joined; at the new level it is left alone; beside it, one end marked `Join::Loose`, two opposite one-way tracks, and a single against a double stay apart. A line the cut broke runs again after the load, and a running line on a long way over the same track keeps it. Then `cutjoints/count.mjs` and its `lib2.mjs`, copied to your scratch folder and pointed at the tree's WASM (they name master's), with a comparison of every line's way against master's: Lisbon 10 -> 0, and on the four saves above plus one typical save no join is added; on all of them no line that ran changes its way. The new save level (T-7847 landing 3 takes 116, so 117 or the next free one) also needs its file in `sim/save-levels/` and its assert in `save.rs`.

No rule row changes (R13). No strings. Changelog: one item, "Track cut by deleting the track beside it is joined again when a save is opened".
