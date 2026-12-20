# T-6492 plan: a platform follows each of its tracks on its own

Written 12-20 against master abb9373f1. Read only; nothing run. Paths under `trainworld/sim/src/track/` unless they start
with `app/`, `checks/` or `docs/`. Landing 2 of notes/T-6362-plan.md. Her 12-12: "have a station blueprint sit above any
pattern of track under it." Goals: T4 and T9 get truer; none less true. Does what she asked.

## Model and invariant
**Each platform track is followed across joints by its own one-to-one step (R1). Tracks that go on to different pieces
are each followed there; nothing compares where its neighbours went.**

- Today `continues_across` (net/stations.rs) walks all of a platform's tracks as one group and refuses with
  `Meets::Junction` when they step onto different pieces. That one comparison is the whole refusal.
- New: the walk splits the group by the piece each track steps onto and walks each part on. Where nothing parts there is
  one group, so every answer on today's track is unchanged.
- Each hop, cover and stop says which anchor tracks it carries (`own`, index-aligned with its `keys`), the pair
  `PlatformOn` already has (`key_on`). Index alignment by position ("keys[j] is anchor track j") is what breaks once a hop
  carries fewer tracks, so `own` replaces it everywhere.
- **Why nothing simpler:** walking each key alone loses the junction-move check, which needs all platform tracks on a
  piece as "mine". Keeping one group and loosening the comparison for some joints is a special case per shape.
- **Track rules:** 0 rows added, 0 removed. R1 ("Every track is its own unit") already lists `continues_across` and
  is the only sane reading; R42's "junction" means a track with a switch (`has_track_partner`, junction moves), unchanged.
  R42's test column gains the new test.

## Changes
1. **net/stations.rs**
   - `continues_across`: returns the groups (next piece, end, `own`, keys) instead of one; the `t != target` refusal goes;
     the family check runs per group. `platform_continues_across` (the page's) returns a new code for "parts here".
   - `platform_walk_side`: a work list of groups; the loop check (`seen`) is per branch, so two legs that rejoin are fine.
   - `PlatformHop`, `PlatformStop`, `PlatformCover` gain `own`; `PlatformSide.stop` becomes `stops` (one per branch
     stopped short). `PlatformSide::stop()` is the nearest stop. `PlatformSide::together(n)` gives today's walk: the hops
     carrying every track, ended at the first split by a `Meets::Junction` stop.
   - `key_on` moves from `PlatformOn` to one shared helper over (`own`, `keys`), used by covers and hops too.
   - `cover_from`, `platforms_on`, `platforms_in`: copy `own` from the hop instead of the anchor's keys.
   - `room_issue`, `loose_end_reached`, `walk_touches`, `anchors_covering_with`: read `stops` / `stop()`.
2. **net/spread.rs `station_plats_with`**: `c.keys.get(idx)` becomes `key_on` with the anchor key.
3. **net/spread/way.rs `covered_shift_ends`**: chains per anchor track (hops carrying it, in order), not per side.
4. **Anchor moves stay on one piece**, so they read `together` (same answers as today, the split still refuses a moved
   middle): wasm/stations.rs `end_slide`, `end_kept_op` (and its `carry_platforms` call); wasm/draw.rs `branch_end`'s
   `anchor_walk`.
5. **wasm/polylines.rs `platform_way_in`**: each track's outline follows that track's own hops and stop.
6. **wasm/stations.rs `reached_crossovers`**: reads `stops`.
7. **wasm/snapshot.rs `platform_continues_from`**: maps "parts here" to -4.
8. **app/src/map/stationSnap.ts `joinThrough`**: at -4 the page stops walking with no refusal (the worker's answer on the
   click decides). app/src/workers/protocolState.ts: the platNext comment names -4.
9. **Docs**: docs/track-and-service.md (station paragraph near "Its platform follows its tracks across joints"): "when
   each continues one-to-one in the same family, onto the same piece or not". docs/track-rules.md R42 test column.
   Changelog (track): "A station can sit where double track parts into two single tracks; each platform follows its own
   track." No in-game text added or changed.

## Readers, from a search (owner: net/stations.rs walk)
```
continues_across            net/stations.rs:1305 1635
platform_continues_across   wasm/snapshot.rs:755 -> app/src/workers/stateRowsParts.ts:435, app/src/map/stationSnap.ts:226,
                            app/src/workers/protocolState.ts:221, app/src/game/types.ts:161, checks/t671-station-snap-check.mjs:94-102
platform_walk_from          net/stations.rs:59 1207 1374 1412 1490 1512 1537  net/spread/way.rs:333  wasm/draw.rs:1375
                            wasm/polylines.rs:197 1286  wasm/stations.rs:880 972 1356 1409
platform_walk               addtrack.rs:381 526  net/stations.rs:1436 1459 1621
.stop (walk)                net/stations.rs:60 1329-1340 1462 1473  wasm/polylines.rs:1320 1349  wasm/stations.rs:974 978 1362 1411
hop.keys by position        net/stations.rs:1380 1395 1516 1542  wasm/polylines.rs:1321 1350  wasm/stations.rs:984 1366
cover.keys by position      net/spread.rs:881 889 893  (by value, unchanged: net/stations.rs:1229 1235 1415, net/xo_room.rs:63)
platform_cover (by piece, unchanged)  net/spread/upgrade.rs:113 136  net/spread.rs:879  net/store.rs:766  net/xo_room.rs:63 236
                            wasm/crossovers.rs:1329  wasm/kept.rs:666  wasm/links.rs:258  wasm/platpic.rs:353
anchor_stretch (by piece, unchanged)  addtrack.rs:340  loops.rs:204 242  passing.rs:57
key_on                      net/stations.rs:1762  net/spread.rs:1173 1570
```
`polylines.rs:197` walks one key, so it is unchanged. `addtrack.rs:388` and `:526-535` take spans per hop: duplicates on a
piece are harmless there.

## Deletes
- net/stations.rs `continues_across`: the `t != target` comparison and its `Meets::Junction`.
- `PlatformSide.stop` (replaced by `stops`); `PlatformOn::key_on` (moved to the shared helper).
- Every "keys[j] is anchor track j" lookup listed above.

## What the player will see
A station can be placed, or a platform lengthened, where double track parts into two singles or two singles meet into a
double; each platform runs on along its own track and is drawn following it. Drawing track that makes a double part under
an existing platform is no longer refused. A real junction (a switch), a track end, another station and tram meeting rail
are still refused. Near a parting, the hover ghost can't see stations past the split; a click there gets the full answer.

## Not asked for
- Dragging a station so its middle lies past where its tracks part stays refused (its middle must sit on one piece with
  all its tracks). Allow it later, as one stop per track? I'd leave it.

## Edit time
One more `continues_across` per branch where tracks part; no whole-world scan; `platform_index` keeps one walk per
anchor; caches untouched; no new per-edit or per-preview work.

## Derived state
None. Walks and covers are worked out on demand from the stored pieces, as today.

## Production files
- trainworld/sim/src/track/net/stations.rs#continues_across#platform_continues_across#platform_walk_side#platform_walk_from#room_issue#loose_end_reached#cover_from#platforms_on#platforms_in#walk_touches#anchors_covering_with#built_past#PlatformSide#PlatformHop#PlatformStop#PlatformCover#PlatformOn
- trainworld/sim/src/track/net/spread.rs#station_plats_with
- trainworld/sim/src/track/net/spread/way.rs#covered_shift_ends
- trainworld/sim/src/track/wasm/stations.rs#end_slide#end_kept_op#reached_crossovers
- trainworld/sim/src/track/wasm/draw.rs#branch_end
- trainworld/sim/src/track/wasm/polylines.rs#platform_way_in
- trainworld/sim/src/track/wasm/snapshot.rs#platform_continues_from
- trainworld/app/src/map/stationSnap.ts#joinThrough
- trainworld/app/src/workers/protocolState.ts (comment)
- Tests: trainworld/sim/src/track/wasm/tests/platform_tests.rs, trainworld/checks/t671-station-snap-check.mjs
- Docs: trainworld/docs/track-and-service.md, trainworld/docs/track-rules.md (R42 test column), trainworld/changelog/next.json

## Tests and done
- **Fixture:** `straight(2, ...)` style double from `add_route`, then `legs(a, west, east, x, 75.0, [0, 0])`
  (wasm/tests/scenes.rs) so the double parts into two singles 150 m apart and meets again, as
  `a_loop_with_a_way_back_of_its_own_runs_both_ways` builds it (wasm/loop_way_tests.rs).
- **New test** `t6492_platform_follows_each_track_where_tracks_part` (platform_tests.rs): a 200 m Side station 60 m
  short of the parting is accepted; its cover holds the double and both legs, each leg one key with the right `own`;
  same with Island (its spread laid, rails meeting within 1 mm at the joint); a station placed first, then the legs drawn,
  is accepted; a line both ways through it runs, standing on its platform tracks (R40); save and load give the same cover.
- **Unchanged expectations:** t6661's fan (a real switch), station_sweep case 3, edit_table's branch rows still refuse
  with Junction. Any existing test whose expected result changes: stop and ask.
- **Page:** one case in checks/t671-station-snap-check.mjs: a -4 end adds no refusal.
- **Done:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`; `node trainworld/checks/held-saves.mjs`
  (walk answers on held saves unchanged); `npm run check --prefix trainworld/app`; `node trainworld/checks/t671-station-snap-check.mjs`;
  `node trainworld/checks/gates.mjs --change feature`; after `agent_cargo.py wasm`, one game run on her Niigata day 5 save
  (artifacts/trainworld/scratch/t6416/fetched/trainsworld-niigata-day-5.save): lengthen the island station just west of
  node 400 over the split onto e327/e328, one screenshot. Budget row: "Trip figures, sim" plus the one game run.

## Estimate
Similar: T-6067 rewrote this walk and its readers (+311/-121) in 72 min; T-6362 landing 1 (+32/-147). This is about
+170/-80 over 9 files plus the test: code 45, test 25, page and check 5, gates, full suite and held saves 15: about 90 min.
If it runs long, stop after changes 1-7 with the `t != target` refusal still in (no behaviour change) and file the flip,
page code and test as the next landing. Builder: Astra (sim and app).

VERDICT: simplest
