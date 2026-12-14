# Edit speed, landing 1: track tables read by piece

One landing, Astra (sim and app), about 85 minutes. Waits on nothing. From master efadc6b04, read only. Design: notes/edit-independent-of-save-size-2026-12-14.md.
Sim paths are under `trainworld/sim/src/track/`, app paths under `trainworld/app/src/workers/`.

**The brief also had `lines_info` by id here. It is out, and goes to landing 6:** it takes under 0.1 ms on 221 lines (measured, below), and changing it means changing
how the rows find lines that came, went or stopped, for no gain by itself. So this stays one landing. The readers and traps for it are kept at the end for landing 6.

## What it removes
Every rows state and every map patch copies 8 whole tables out of the simulation and builds 8 maps over every piece. One read: NYC 8 ms, boblovespi 45, her Asia 71, her North
America 78 (8800's build in Node on a busy machine). An edit does it twice. `track_rows` is about 75% of it, `platform_continues` about 25%.

## Model and invariant
**The worker keeps each piece's track records, and the simulation says which pieces to read again. What a read by id gives equals what a whole read gives for that piece.**
- The simulation keeps one set of pieces whose track records may have changed. Two writers fill it: `derive_with`, the one place every edit, undo, trial and load goes
  through, and `set_bundle_of`, the one writer of bundles.
- The set may name too many pieces, never too few. The worker compares by id and passes on only those that differ.
- T-4299 already does this for the flag sets (`take_flag_changes`, `edge_flags_of`, `patchEdgeSets`). Same shape here.

**Why nothing simpler works.** Reading only the edited pieces misses neighbours (below). Adding neighbours to `touched_list` works for the rows but also makes every click's patch bigger,
since `peek_touched` uses that list. Comparing all pieces inside the simulation still costs the whole save.

## Changes, sim
1. **wasm/snapshot.rs, wasm/crossings.rs, wasm/across.rs**: each of the 8 reads gets an `_of(ids)` twin with the same row layout: `track_rows_of`, `loose_track_ends_of`, `own_way_pieces_of`,
   `set_way_tracks_of`, `platform_continues_of`, `planned_tracks_of`, `edge_bundles_of`, `spreads_of`. The per-piece body moves into one helper that both call, as `edge_info_into` does. Ids that are gone give no rows.
   - `track_rows_of` keeps the count in front and leaves out the single-lead links after the tracks. `trackSets` never reads those.
   - `spreads_of` goes through `spread_all().on(e)`, in the same order as the whole read.
2. **net.rs, net/store.rs**: `Network` gets the set, and an "everything" flag that is on for a new or loaded network. `set_bundle_of` adds its piece.
3. **net/derive.rs#derive_with** adds, at its end: `d.rails`; the pieces at the ends of `t.nodes` and `t.stations`; and both pieces of every crossing it removed or added. In trials too, so nothing depends on which
   path an edit took. A hover adds the same few pieces again and again, which a set takes for free.
4. **wasm/touched.rs**: `take_track_changes()`: the ids ascending, or `[u32::MAX]` for everything. It empties the set.

## Changes, app
5. **stateRowsParts.ts#trackSets** takes an optional list of ids: with it, the `_of` reads. One function body, so both ways build a record alike. The left-hand double rule
   (offsets dropped when a double is at its own 2 m) stays in it and works per piece.
6. **stateRowsParts.ts, new `patchTrackSets(kept, now, ids, moved)`**: for each id, compare its 8 entries, store or delete them, and put the id in `moved` when any differ. It uses the comparison `tracksMoved` has today.
7. **The `wide` answer** (a piece of 3 or more tracks, or a bundle with two slots): kept as counts beside the sets and changed in `patchTrackSets`, not worked out from every piece.
8. **stateRows.ts#begin** takes the ids where it takes the flag changes, and holds them until `edges` uses them (as `flagsOwed`), since a read can be dropped in between.
9. **stateRows.ts#edges**: a whole read when everything moved or nothing is kept; else the read by id into the kept sets. What follows `setMoved` stays.
10. **stateRows.ts#touchedRows**: `trackSets(a, edgeIds)`. It takes nothing and keeps nothing, so the next state still sees every change.
11. **clockPost.ts#checkRows** (`?patch=check` only): the kept sets against a whole read, an error naming the piece and which of the 8 differs.

## Traps
- **Neighbours whose record changes with no edit of their own.** End offsets and loose ends follow the piece across the joint. A push at a station reaches its followers. `d.rails` holds these.
- **`platform_continues` also depends on flat crossings** (`net/stations.rs#continues_across`) and on a station at the joint. Track drawn across a built piece changes that piece's answer, and the piece is in neither the edit nor `d.rails`. Hence the crossings and stations in step 3.
- **A bundle-only edit derives nothing.** `set_edge` returns early when only the bundle changed, so the piece is in no list today. Hence the second writer.
- **A second `StateRows` on the same model** (the check's whole read) must not empty the set for the first. See how the check deals with `take_flag_changes` and do the same.
- **Order of takes.** `take_touched` and `take_changed_lines` can derive or settle something. Take the track changes after them, as the flags are.
- **Gone pieces, and ids used again** within one undo: an id in the list with no rows is deleted from all 8 maps and from the `wide` counts.
- **A change of running side or period** makes everything move; check that those paths still end in a whole read.

## Readers, from a search
```
trackSets            stateRowsParts.ts:379 (owner) 454   stateRows.ts:63 141 174 454 768
tracksMoved          stateRowsParts.ts:458 (owner)       stateRows.ts:64 459
lastTracks           stateRows.ts:175 (owner) 459 460
wide                 stateRows.ts:99 458 (owner)         clockMain.ts:712   game/world.ts:31   clockClient.ts:993
edge_bundles         wasm/crossings.rs:701 (owner)       stateRowsParts.ts:380   bin/edit_fuzz.rs:483
track_rows           wasm/snapshot.rs:122 (owner)        stateRowsParts.ts:383   bin/edit_fuzz.rs:483   tests snapshot.rs:589 624
own_way_pieces       wasm/snapshot.rs:373 (owner)        stateRowsParts.ts:393   bin/edit_fuzz.rs:484
planned_tracks       wasm/snapshot.rs:422 (owner)        stateRowsParts.ts:396   bin/edit_fuzz.rs:483   tests addtrack_tests.rs:300 322
spreads              wasm/across.rs:517 (owner)          stateRowsParts.ts:408   tests platpic_tests.rs:282-428 spread_tests.rs:1421
loose_track_ends     wasm/snapshot.rs:142 (owner)        stateRowsParts.ts:415
set_way_tracks       wasm/snapshot.rs:385 (owner)        stateRowsParts.ts:423   tests bundle_ways_tests.rs:271
platform_continues   wasm/snapshot.rs:404 (owner)        stateRowsParts.ts:430   tests platform_tests.rs:385
Derived::rails       net.rs:1118, net/derive.rs:348 365 (owner)   world/history.rs:1307 1327   world/reroute.rs:701
set_bundle_of        net/store.rs:577 (owner)            net/edit.rs:206 278 301   legacy.rs:67   save/blocks/mid.rs:599
```

## Deletes
- `tracksMoved`, once `patchTrackSets` has its comparison.
- The scans behind `wide` in `edges`.
- The 8 whole reads stay: load, the check and edit_fuzz use them.

## What the player will see
Nothing different on the map or in panels. On a big save each edit's map patch and the panels' figures come sooner: about 80 ms each on her North America save.
Changelog: none for this landing alone; one item when landing 4 is in.

## Not asked for
Nothing.

## Edit time
Takes whole-save work out of every edit and adds none. `spread_all()` is still rebuilt from every station after an edit to a piece (near 0 ms today); landing 7 has it.

## Derived state
The kept sets (there today as `lastTracks`) and the set of pieces to read. In step because the derive and `set_bundle_of` are the only ways a track record changes; proved by the check below.

## Tests and done
- **Rust**, one test file for the set. After each edit, every piece whose whole rows differ from before is in the set, and the `_of` rows equal the whole rows for those pieces. Edits: a piece drawn on from a loose end; a piece
  drawn across a built one near its platform; track drawn beside a piece (bundle only); a station at a joint, and removed; a platform edit that pushes tracks; a neighbour deleted; undo of each; a hover between two of them. Scenes: `double_line` and
  `four_track` in wasm/tests/scenes.rs.
- **stateRowsParts.test.ts**: `patchTrackSets` gives what `trackSets` gives whole, after an add, a change, a removal and an id used again; `wide` goes on and off.
- **checks/incremental-state-rows.mjs** already reads one model by id and its twin whole after each random edit: pass on nyc and on asia. Add a self-test flag that holds the new list back; it must fail then.
- **Stop rule:** a difference in that check with the whole read right and the kept one wrong: name the record and the edit, and stop. Don't add a case to the list of pieces before saying why the derive missed it.
- **Commands:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`; `agent_cargo.py wasm`; `npm run check --prefix trainworld/app`; `node trainworld/checks/incremental-state-rows.mjs` (nyc, then `4 10 asia`);
  one game run with `?patch=check`: draw, place a station, delete, undo, no console error; `node trainworld/checks/gates.mjs --change refactor`.
- **Asked of the orchestrator:** one `edit_bench` run, track rows, on her North America save, tree and master back to back. Good when the patch and the rows are both faster than master in that run.

## Production files
```
trainworld/sim/src/track/wasm/snapshot.rs#track_rows#loose_track_ends#own_way_pieces#set_way_tracks#platform_continues#planned_tracks
trainworld/sim/src/track/wasm/crossings.rs#edge_bundles
trainworld/sim/src/track/wasm/across.rs#spreads
trainworld/sim/src/track/wasm/touched.rs#take_track_changes
trainworld/sim/src/track/net.rs#Network
trainworld/sim/src/track/net/store.rs#new#set_bundle_of
trainworld/sim/src/track/net/derive.rs#derive_with
trainworld/app/src/workers/stateRowsParts.ts#trackSets#tracksMoved#patchTrackSets
trainworld/app/src/workers/stateRows.ts#begin#edges#touchedRows
trainworld/app/src/workers/clockPost.ts#checkRows
trainworld/app/src/workers/stateRowsParts.test.ts#*
trainworld/checks/incremental-state-rows.mjs#*
trainworld/docs/code-tour.md
```
Overlap: T-6201 edits clockPost.ts, in other functions. T-6501 and T-6551 may touch net/derive.rs: `derive_with`'s change is one block at its end, so rebase on whichever lands first. Landing 2 edits snapshot.rs too, so not beside it.

## For landing 6: `lines_info` by id
- **Readers on the edit path:** stateRows.ts:323 (`begin`; used again at 386, 411, 894 and in `putBusTail` 978), clockPatchLines.ts:34 (`movedPaths`), clockMoney.ts:165 and 512 (`regionLines`, `settle`, by the live clock).
  Also clockWordLines.ts:21, clockEdits.ts:404 562 716, clockDemand.ts:510 816, clockFares.ts:71 91, clockPanic.ts:52, clockSaveOpen.ts:180, lineProfile.ts:158, slots.ts:562: one action each, they can stay.
- **Traps:**
  - `line_stamp` leaves out the colour, broken flag, cars, dwell, turn time and more. Put the whole `lines_info` row into the stamp, so nothing has to be listed.
  - `derive_with` sets `line_broken` for more lines than `lines_touched` notes: note a line where the flag flips.
  - The list also says which lines exist and in what order; gone lines move their old track's rows; a line that stops or starts counting marks all its track; the upkeep figures come for every line at once; bus stops follow the lines' order.

## Estimate
85 minutes. Closest: T-6460 landing 1 at 80 and T-4272 stage 2 at 92.

VERDICT: simplest
