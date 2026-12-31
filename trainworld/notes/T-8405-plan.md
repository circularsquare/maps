**Call made mid-build, 12-30 23:26 (orchestrator, to t8405):** Find out why the tram stops running after its group is turned; that is the point of this change, so go on, it isn't a matter for review yet. Compare the line's service before and after turn_round in the test: its routed pieces and their ways, its two turns (crossovers and platforms at the ends, which side each is reached from), its waypoints' keys, and the lines' stored runs. The likely causes: the line's stored route still names the old way of each piece and isn't routed again after the turn; a crossover kept the hand it had, so the end turn no longer connects; or the test's own network has no crossover that works on the other side, which a real one gets from realsave's finishing step. Also check the order in realsave: the turn comes after merge_old_stations and before store_initial_joins and before crossovers and trains are fitted, and the test should follow that order. If the setup is wrong, mend it. If the code is wrong, fix it at the general place. No expected result changes. Then the filtered tests for t8405 and flips, and report Code written with what it was in two lines.

**Call made mid-build, 12-31 00:27 (orchestrator, to t8405):** Both reviews are in: Opus passes it, Neon has one finding (C:/Users/anita/projects/maps/artifacts/trainworld/review/t8405-T-8405-code-written-20261231002026897003-neon.md). No network reaches it today, but the mend is one line: turn_round leaves a piece of one track with way 0 as it is. Also: side() in realside.py refuses an unknown key in a left map, naming it, since a key like train would silently do nothing. Then you are cleared for the full Rust run (agent_cargo.py test --full, it waits for cores) and the pipeline tests; the held saves stay for the landing. Report done, with the city rebuilds left to me.

## Settled after the check (12-30 23:00, notes/T-8405-check.md, pass with fixes; this wins over the text below)
The buses part is on master. T-8473 landing 1 (ff69ed6dd) is too, and does part of this plan. **Left: trams and main trains, sim part and pipeline part, in one tree.**
- **Step 5 is done by T-8473 landing 1:** drop it, its four app files, the app budget row and the "Smaller version" note. This is a sim and pipeline change only.
- **Turned track keeps its side under Automatic** (`laid_side`), and so does everything drawn from it or added to it. The text that says "Back to automatic" gives the network's side is wrong now.
- **Step 1:** `turn_round` resolves `self.ways(right_hand)` first, because `mirror_ways` skips a way of 0.
- **Step 2:** `turn_pieces` changes a waypoint's key only where its piece was turned (`rekeyed_via` guarded), never on the rest of the network.
- **Order in realsave:** after `merge_old_stations`, before `store_initial_joins`.
- **Kinds are named as lines are stored:** `metro`, `commuter`, `tram`, never `train`.
- **Taiwan is in the rebuild list,** with the Taipei and Kaohsiung metros on the right (T-8473-plan-L4.md).
- **Tests:** no new `#[test]` in `flip_tests.rs`, a helper called from `t3297_flip_keeps_a_flyover_grade_separated`; the two in `real_finish.rs` cite "Design" in docs/world.md.
- **Docs:** only the sentence on real networks in world.md, and architecture.md.
- **Workers can't run realsave or `realauto.py build`:** the report says when the tree is ready and the orchestrator runs Rome, Lisbon and Brussels.

**Later in the same tree,** because other trees change them now: the helper in flip_tests.rs (t8490), realauto.py with its test, and docs/architecture.md (t8503). Write these last; what can't go in by then is named in the report.
# T-8405: metro, trams, main trains and buses each on their own side

**Anita's yes, 12-30:** "yes, though ideally we support buses too". Real networks only; a new game keeps one side for all (hers, 11-12).
Three parts that don't wait for each other: tracks in the sim (with the riders in the app), the pipeline after it, and **buses**, which can go first.

## Can the game hold two sides in one network?
**Yes, already, with no save change.** The network has one side (`Network::right_hand`), and each track of a double can store its own direction (`TrackRec::way`, 0 = the network's side). A player can already mirror a double in the track picture. Routing, platforms, crossovers and saves read the stored direction.
**The limit:** two doubles that meet join left to left and right to right (`net/conns.rs`, `pair_window`). If their sides differ, no train gets through. So track that trains run through from piece to piece must all have one side.
**A player who draws there later:** track drawn from a tram line's end or a branch copies its direction (R68). Added tracks follow the piece. Track on open ground gets the network's side, as today.

## The rule
All track joined together is one group, and a group has one side. Each line votes for its kind's side with its trains an hour, and the side with more trains wins; a tie keeps the network's side. With two kinds this is world data's rule, applied to the whole group instead of each piece. Per piece would cut lines where shared track ends.
The network's own side stays the metro's, as now. A kind the map gives no majority for (monorail, Buenos Aires trams) keeps it too.

## Sim part (Astra)
1. `sim/src/track/tracks.rs`: `Tracks::turn_round(right_hand)` stores the opposite direction on every track of a piece, then runs `repair`. `set` stays false, since no player chose it.
2. `sim/src/track/world/load.rs`: `TrackWorld::turn_pieces(pieces)`. Move the middle of `flip_right_hand` (clear the returns, reload, put each line on the track now running its way) into one function both use.
3. `sim/src/real_finish.rs`: `keep_sides(w, lines)` groups pieces that share a node, counts the votes and turns the groups that lose the network's side. It prints each turned group, and each line whose kind lost the vote.
4. `sim/src/bin/realsave.rs`: `--other-side tram,light_rail` names the kinds that run opposite to the network, matched to each line's stored `kind`. Call `keep_sides` after `merge_old_stations` and its reload, before `store_initial_joins`. Earlier, stations would not merge into their track (`Unmerged::Ways`); later, crossovers would be laid for the wrong side. Without the flag, saves are the same to the byte.
5. App: waiting riders are placed by the network's side (`platformCrowds.ts:176`, `stationLife.ts:132`), so at a turned station they would stand on the wrong platform. A player's mirrored double has this fault today. `network.ts` lists the stations on turned doubles from the pieces' stored directions, and both files read it through one helper.
6. Docs: `docs/world.md` "Running side", `docs/architecture.md` "Real networks".

## Pipeline part (world data, after T-8395)
It is about 10 lines, not one: `running_side` stops at the first kind with votes (the per-kind table in notes/T-8073.md came from a separate script), and `realauto.py` has 59 lines of room (1,941 of 2,000).
- Count every kind. `side()` also returns the kinds that differ, as line kinds (subway = metro, train = commuter), and `build_one` passes them as `--other-side`. The report keeps the votes per kind.
- A stated `left` in `realauto.json` still wins for every kind. Madrid and Taiwan have one, so they change only if it is removed, once their metro measures right without it.
- Rebuild Rome, Lisbon, Stockholm, Brussels, Rio and Busan. Compare running lines with the last build **before** shipping, because the build drops a line that stops running and carries on.

## Buses part (app, a small landing of its own)
**What the side does for a bus today.** Read through the code: a bus route follows the roads and already takes one-way streets only the way they run. Buses, their route and their stops are drawn on the middle of it, both ways. Travel times, stops, U-turns at the ends, busway lanes and capacity never read the side, and one-way loop arrows sit on the middle too. The side shows only in a **stop's dot**: which half is filled at a one-way stop, on the map, in the stop tool and in the line's stops list, and in that list which half stands for which direction.
So the sim needs nothing. Drawing buses on their half of the road would be a new feature for every game, not part of this.

**Where it matters:** the seven networks that keep left in countries where roads keep right (from the notes and settings): Cairo, Taiwan, Madrid, Rome, Lisbon, Stockholm, Buenos Aires. No shipped network has it the other way round.

**The rule:** in a game started from a real network, buses keep to the country's road side; everywhere else to the game's side.

**Stored once, as "buses run opposite to the trains"** (`busesOpposite` in the save's header, true or false), not worked out each time and not as a side of its own. Why: it travels with every copy and shared save, a network rebuilt or renamed later can't change a game already begun, and a switch of side in Settings needs no code, while a stored `busRightHand` would have to be turned along by hand.
1. `game/runningSide.ts`: the one list splits into its two halves that are there as comments, plus Indonesia, whose roads keep left and railways right. `countryRightHand` answers as today; new `roadRightHand(country)`.
2. `workers/clockSaveOpen.ts` `openSave`: a save without the field that began as a real network (`lineage.real`) gets it there, once: true where `roadRightHand` of the network's start country differs from `right_hand()`. A new game from a real network and a game begun before this update go through the same lines. A game whose player already switched the side comes out right too, since today's side is compared. A save with no `lineage.real` (older ones, or a network's file opened by hand) has no field and keeps the game's side.
3. The field goes in `SaveHeader`, `HEADER_FIELDS` (`workers/saveFile.ts`) and `FIELDS` (`game/sharedSave.ts`), which the typecheck asks for. As with every new header field, a game version from before it says such a save is from a newer version.
4. `workers/clockMain.ts` sends `busRightHand` beside `rightHand`: `right_hand()`, turned over where the field is true. `game/world.ts` gets the signal.
5. Readers of the buses' side: `map/busLayer.ts` (1144), `map/busStops.ts` (285) and the bus stops lists in `BusInspector.tsx` (550, 553, 578; the last is the split dot of an ordinary stop). `halfFill` in `map/halfDot.ts` and `runSide`, `oneWaySide` and `SplitStopDot` in `stopOnly.tsx` take the side as an argument, so no caller can forget which one it means. These pass the game's side: the ferry ports in `BusInspector.tsx` (207), `LineInspector.tsx`, `RelatedStops.tsx` (rail lines only), `map/stopMarkers.ts` (961). `halfFillVector` is the ferry tool's alone and stays.

Riders at BRT stations need nothing: no platform strips are drawn there (`map/networkStations.ts` 549), and the faces skip buses.

**Tests:** a new `game/runningSide.test.ts`, naming "Design" in `docs/world.md`: `roadRightHand` is true for EG, TW, ES, IT, PT, SE and AR, false for GB, JP, HK and ID; `countryRightHand` answers as before for every country in the list and Indonesia.
**Budget row:** UI: typecheck and one screenshot, a one-way bus loop drawn the player's way in a sandbox from Rome, its stops filled on the right; then the side switched, and they are filled on the left. If that doesn't work in 2 runs, stop and report what is missing. About 30 minutes of work.
**Docs:** `docs/world.md` "Running side", `docs/ui-map.md` 550 ("the half on the right of the way the buses go").
**String, for review** (in the seven networks buses go the other way than it says): `sideSwitch.ask` begins "Switch trains, trams and buses to the left?" / "... to the right?" -> "Switch the side trains, trams and buses run on?" The rest of it stays.
**Changelog draft (area other):** "In Rome, Madrid, Lisbon, Stockholm, Cairo, Buenos Aires and Taiwan, one way bus stops are filled on the side buses drive on there".

## What a player sees
- Rome, Lisbon and Stockholm trams run on the right; Brussels, Rio and Busan main trains on the left. Games already started keep their track.
- Settings still shows one side, the metro's. Switching it turns everything round, so the kinds stay opposite.
- In the seven networks above, one-way bus stops have the half filled that buses really pass.
- "Back to automatic" on a turned track gives it the network's side, and lines there move or break as with any direction change.

## What can go wrong
- **Kinds share track:** the smaller kind keeps the group's side, and the build names its lines. No line is cut at a change of side, because there is none inside a group.
- **Kinds only cross or stand side by side:** they share no node, so each keeps its side. A linked station can hold both.
- **A line loses its way:** not expected, as a group is laid like a whole network of that side. If one does, the city is not shipped and its old save stays. No automatic fallback.
- **A player joins two groups of different sides:** no train passes. They must turn one group round first.
- **Few votes:** Busan's trains rest on one line, so look at it on the map.

## Tests
- New, `real_finish.rs`: `t8405_each_group_keeps_its_kinds_side` (metro and tram apart: opposite sides, both run, both turn back at their ends); `t8405_shared_track_takes_the_side_with_more_trains` (a tie keeps the network's side).
- Added to `t3297_flip_keeps_a_flyover_grade_separated` in `wasm/flip_tests.rs`: turned track survives a reload and a switch of side, and a double drawn from its end copies its side. Not a new test: `checks/gates.mjs` refuses a track test no rule row names, and R68's row is full. The two in `real_finish.rs` name "Design" in `docs/world.md`.
- New, `test_realauto_places.py`: `test_each_kind_has_its_own_side`, and a stated `left` gives no differing kinds.
- Unchanged: `t3297_flip_keeps_a_flyover_grade_separated`, `t6108_wide_track_keeps_its_way_after_edits`, `t6188_t6189_branch_joins_picked_pair_and_copies_its_ways`.

## Budget row: Trip figures, sim
`agent_cargo.py test --full`. For step 5, the App logic row: typecheck and one game run on a rebuilt Rome, showing a tram and its waiting riders. If it doesn't work in 2 runs, stop and report what is missing.

## Is it worth it?
Yes, at P3: the game already stores all of this, so the sim part is small. Smaller version: leave out step 5, and riders at turned stations wait on the wrong platform. I'd keep it.
Anita said yes on 12-30, so nothing here waits for her.

## World data's additions, 12-30 (they win over "Pipeline part")

1. A kind counts as different only with at least two votes and two thirds of them on its side; below that it keeps the network's. Busan's trains rest on one line, so they get their side by a stated entry.
2. `left` in `realauto.json` takes the kinds too, for example `{"metro": true, "train": false}`; a plain true or false stays the word for every kind.
3. Measured: Rome, Lisbon, Stockholm (trams), Brussels, Rio (main trains). Madrid is not. The 20 new cities ship without waiting for this and get their sides at a later rebuild.

## Production files
- trainworld/sim/src/track/tracks.rs
- trainworld/sim/src/track/world/load.rs
- trainworld/sim/src/real_finish.rs
- trainworld/sim/src/bin/realsave.rs
- trainworld/pipeline/realside.py
- trainworld/docs/world.md
