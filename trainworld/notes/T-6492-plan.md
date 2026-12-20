# T-6492 plan: a platform follows each of its tracks on its own

**Call made mid-build, 12-20 05:55 (orchestrator, to t6492):** Review findings: C:/Users/anita/projects/maps/trainworld/notes/T-6492-review.md (Neon, FAIL). Mid-build call on its PLAN CHANGE, decided by the orchestrator: end_slide's away_stop reads the walk's real stops, not together(), so a slid middle that stays before the split is still accepted; together() stays for a middle that would cross the split (still refused). Also fix its other findings: add the planned tests missing from platform_tests.rs, and merge same-piece spans in platform_windows. Then finish the rest of your plan: the full Rust suite (agent_cargo.py test --full), agent_cargo.py wasm, held-saves.mjs, the station snap check, typecheck, the game run on her Niigata day 5 save (island station west of node 400) with one screenshot in artifacts/trainworld/scratch/t6492/, gates.mjs --change feature, and report. As always: ask before changing any test's expected result, loosening a check or changing a rule beyond this call.

**Call made mid-build, 12-20 05:56 (orchestrator, answering t6492's question 1):** Orchestrator: OK on all four. Use the union of spans on that edge for arrival_side and the crossover stub. Draw both legs after placing the station and lengthen over them (the player's order there). Test Joint at the far parting and StationJunction on the 3-port node. Shorten the same legs fixture for the short rejoin. Carry on. Question: "T-6492 review item 4 and fixtures. For unequal rejoined legs, should arrival_side and the crossover stub use the union of spans on that edge (my pick for these piece-wide readers), or leave the minor finding for later? A station placed first near a loose end slides clear of it, so I would draw both legs after placement and lengthen over them. For the node case I would test Joint at the far parting as Neon says, leaving StationJunction on the 3-port node itself. For short rejoins I would use the same legs fixture with reduced gap and length to fit under 400 m. OK?"

**Call made mid-build, 12-20 06:03 (orchestrator, answering t6492's question 2):** Orchestrator: yes. Change only your new test's expectation to 103 m, which matches the existing 3 m END_PAD rule that reach_tests already pins; no production change. Carry on. Question: "New regression t6492_slide_keeps_the_middle_before_the_parting accepts placement but gets 103 m, not the review example 101 m. END_PAD is 3 m in wasm/stations.rs and reach_tests.rs pins 103 m on 200 m platforms. May I change ONLY this new test expectation from 101 to 103 to match that existing rule? Recommend yes, no production rule change. Other five focused cases passed."

**Call made mid-build, 12-20 06:07 (orchestrator, answering t6492's question 3):** Orchestrator: yes, in your throwaway game only (never write her save): extend that loose end west with double track the player's way, then lengthen the station over the split and save one screenshot to artifacts/trainworld/scratch/t6492/. Then finish your checks and report. Question: "Niigata day 5 inspector lengthened node 401 from 200 to 240 m, then timed out at 260 m. Home e324 anchorM 128.695 m to west loose end 399, split 400 about 151 m east. 260 m already hits the unrelated loose end. May I extend that loose end west with double track in the throwaway game and then lengthen the original station over the split, saving one screenshot? I recommend this to isolate the requested split on her save. No production change."

**Call made mid-build, 12-20 06:10 (orchestrator, answering t6492's question 4):** Orchestrator: yes, replace it once, after the city data has loaded, keeping one file. Then report. Question: "Niigata check passed with 128.9 m west extension, island lengthened to 320 m over node 400. One screenshot saved but a loading city data overlay obscures the middle, leaving inspector and split end visible. OK to repeat only to replace that screenshot after load, keeping one file? I recommend replacing for clarity if the budget allows."

**Call made mid-build, 12-20 06:23 (orchestrator, to t6492):** Visual review failed on the screenshot only (artifacts/trainworld/review/t6492-visual.md): at that zoom the split can't be judged, and the lengthened part is still a blueprint. Retake on the same Niigata save: construct the blueprint so the 320 m station is built, give it a line that runs through it, then two screenshots zoomed in on node 400 where the tracks part (about z17 and z18), so each platform edge shows against its own track and the gap between the two platforms where they part. Save them as artifacts/trainworld/scratch/t6492/niigata-split-z17.png and -z18.png. Judge them yourself first (overlap, wedge or blob where the tracks part, platform off its track); if one shows a fault, say so and fix it only if it is in this change. No code changes otherwise; report as before.

Written 12-20 against master abb9373f1. Read only; nothing run. Paths under `trainworld/sim/src/track/` unless they start
with `app/`, `checks/` or `docs/`. Landing 2 of notes/T-6362-plan.md. Her 12-12: "have a station blueprint sit above any
pattern of track under it." Goals: T4 and T9 get truer; none less true. Does what she asked.
Revised 12-20 after the Neon check (notes/T-6492-check.md): all six fixes in its section 5 hold against the code and are
folded in below (check_node, built_past, station_stretch, platforms_on, room_issue, joinThrough). None rejected.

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
     stopped short). `PlatformSide::together(n)` gives today's walk: the hops carrying every track, ended at the first
     split by a `Meets::Junction` stop. Hops come in walk order per branch, so "hops carrying track k" is that track's chain;
     across branches there is no order, so no reader may `break` on `covered` or take "the last hop" outside `together`.
   - `key_on` moves from `PlatformOn` to one shared helper over (`own`, `keys`), used by covers and hops too.
   - `cover_from`, `platforms_in`: copy `own` from the hop instead of the anchor's keys.
   - `platforms_on`: also drops its `break` after the first hop on `e`, so two branches that rejoin onto `e` give an entry
     each (each with its own `keys`/`own`).
   - `room_issue`: per side, the stop short by most (its `at(stop).2`, the same measure it already uses between the two
     sides), not the nearest by `covered`: a station farther on one branch can be shorter than a track end on the other.
     Its re-walk of the free side takes that side's stops the same way. No `PlatformSide::stop()` helper.
   - `loose_end_reached`: the nearest `Meets::End` stop over every side's `stops` (as today across the two sides).
   - `walk_touches`, `anchors_covering_with`: any of `stops`.
   - `built_past`: looks at every hop on the side (`continue` past hops at or beyond `half`, no `break`) and returns the
     smallest `covered` of a hop with planned track.
   - `check_node` (a station at a node, no walk): its call to `continues_across` names the stop from the new return
     (`Err` as today, any `Ok` is `Meets::Joint`), and its hand-written `ports > 2 => Junction` branch goes, so a node
     station beside a parting is named by `continues_across` like an anchor's walk (still refused: a node station
     crosses no joint). A real switch or crossing at that node still answers Junction from `continues_across`.
2. **net/spread.rs `station_plats_with`**: `c.keys.get(idx)` becomes `key_on` with the anchor key.
3. **net/spread/way.rs `covered_shift_ends`**: chains per anchor track (hops carrying it, in order), not per side.
4. **Anchor moves stay on one piece**, so they read `together` (same answers as today, the split still refuses a moved
   middle): wasm/stations.rs `end_slide`, `end_kept_op` (and its `carry_platforms` call); wasm/draw.rs `branch_end`'s
   `anchor_walk`; addtrack.rs `station_segment` (its hops feed `station_stretch`, which takes `hops.next()` as one
   chain), so passing-track windows stop at a split as they do today.
5. **wasm/polylines.rs `platform_way_in`**: each track's outline follows that track's own hops and stop.
6. **wasm/stations.rs `reached_crossovers`**: reads `stops`.
7. **wasm/snapshot.rs `platform_continues_from`**: maps "parts here" to -4.
8. **app/src/map/stationSnap.ts `joinThrough`**: at -4 it returns `gap: Infinity`, so `layoutIssues`' `short > 0`
   tests (node and edge cases) add nothing; no empty issue string reaches the list (the worker's answer on the click
   decides). app/src/workers/protocolState.ts: the platNext comment names -4.
9. **Docs**: docs/track-and-service.md (station paragraph near "Its platform follows its tracks across joints"): "when
   each continues one-to-one in the same family, onto the same piece or not". docs/track-rules.md R42 test column.
   Changelog (track): "A station can sit where double track parts into two single tracks; each platform follows its own
   track." No in-game text added or changed.

## Readers, from a search (owner: net/stations.rs walk)
```
continues_across            net/stations.rs:1148 (check_node) 1305 1635
platform_continues_across   wasm/snapshot.rs:755 -> app/src/workers/stateRowsParts.ts:435, app/src/map/stationSnap.ts:226,
                            app/src/workers/protocolState.ts:221, app/src/game/types.ts:161, checks/t671-station-snap-check.mjs:94-102
platform_walk_from          net/stations.rs:59 1207 1374 1412 1490 1512 1537  net/spread/way.rs:333  wasm/draw.rs:1375
                            wasm/polylines.rs:197 1286  wasm/stations.rs:880 972 1356 1409
platform_walk               addtrack.rs:381 526  net/stations.rs:1436 1459 1621
.stop (walk)                net/stations.rs:60 1329-1340 1462 1473  wasm/polylines.rs:1320 1349  wasm/stations.rs:974 978 1362 1411
hop.keys by position        net/stations.rs:1395 1516 1542  wasm/polylines.rs:1321 1350  wasm/stations.rs:984 1366
hops as one chain           net/stations.rs:1375-1383 (built_past: break, first return)  :1513-1519 (platforms_on: break)
                            addtrack.rs:388 -> :439-440 (station_stretch: hops.next())  wasm/draw.rs:1375 (pop)
                            wasm/stations.rs:982 1358-1366  net/spread/way.rs:337
cover.keys by position      net/spread.rs:881 889 893  (by value, unchanged: net/stations.rs:1229 1235 1415, net/xo_room.rs:63)
platform_cover (by piece, unchanged)  net/spread/upgrade.rs:113 136  net/spread.rs:879  net/store.rs:766  net/xo_room.rs:63 236
                            wasm/crossovers.rs:1329  wasm/kept.rs:666  wasm/links.rs:258  wasm/platpic.rs:353
anchor_stretch (by piece, unchanged)  addtrack.rs:340  loops.rs:204 242  passing.rs:57
key_on                      net/stations.rs:1762  net/spread.rs:1173 1570
```
`polylines.rs:197` walks one key, so it is unchanged. `addtrack.rs:526-535` (`platform_windows`) takes a span per hop
into a list of windows: order and duplicates on a piece are harmless there. `addtrack.rs:388` is not (it reads `together`).

## Deletes
- net/stations.rs `continues_across`: the `t != target` comparison and its `Meets::Junction`.
- `PlatformSide.stop` (replaced by `stops`); `PlatformOn::key_on` (moved to the shared helper).
- net/stations.rs `check_node`: the `ports > 2 => Meets::Junction` branch (a second copy of `continues_across`'s answer).
- `built_past`'s and `platforms_on`'s `break`s.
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
- trainworld/sim/src/track/net/stations.rs#continues_across#platform_continues_across#platform_walk_side#platform_walk_from#room_issue#loose_end_reached#cover_from#platforms_on#platforms_in#walk_touches#anchors_covering_with#built_past#check_node#PlatformSide#PlatformHop#PlatformStop#PlatformCover#PlatformOn
- trainworld/sim/src/track/addtrack.rs#station_segment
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
  In the same scene: a station whose platform reaches past the split onto a leg that is still planned gives `built_past`
  the leg's `covered`; a second station on one leg near the rejoin (shorten the legs so its walk rejoins) lists both
  branches in `platforms_on` of the rejoined piece; Add passing tracks at the station near the split is answered as on
  master (its windows stop at the split).
- **Room naming:** on the split, one leg ending loose 30 m past the joint and the other leg reaching a station 80 m on
  (whose platform reach makes it the shorter side): the refusal names the station, `room_issue`'s shortfall rule.
- **Node station:** a station placed on the parting node itself is still refused, named `Joint` (not Junction); a node
  station beside a real switch still says Junction. If an existing test expected Junction at a parting node: stop and ask.
- **Unchanged expectations:** t6661's fan (a real switch), station_sweep case 3, edit_table's branch rows still refuse
  with Junction. Any existing test whose expected result changes: stop and ask.
- **Page:** two cases in checks/t671-station-snap-check.mjs: a -4 end adds no refusal and no empty string, for an edge
  spot and for a node.
- **Done:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`; `node trainworld/checks/held-saves.mjs`
  (walk answers on held saves unchanged); `npm run check --prefix trainworld/app`; `node trainworld/checks/t671-station-snap-check.mjs`;
  `node trainworld/checks/gates.mjs --change feature`; after `agent_cargo.py wasm`, one game run on her Niigata day 5 save
  (artifacts/trainworld/scratch/t6416/fetched/trainsworld-niigata-day-5.save): lengthen the island station just west of
  node 400 over the split onto e327/e328, one screenshot. Budget row: "Trip figures, sim" plus the one game run.

## Estimate
Similar: T-6067 rewrote this walk and its readers (+311/-121) in 72 min; T-6362 landing 1 (+32/-147). This is about
+185/-85 over 10 files plus the tests: code 50, tests 30, page and check 5, gates, full suite and held saves 15: about
95 min (the check's fixes add about 5 min of code and 5 of tests).
If it runs long, stop after changes 1-7 with the `t != target` refusal still in (no behaviour change) and file the flip,
page code and test as the next landing. Builder: Astra (sim and app).

VERDICT: simplest
