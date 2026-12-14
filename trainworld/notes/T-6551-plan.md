# T-6551 plan: a joint keeps the joins it was laid with (takes in T-6552)

**Calls after the code review (orchestrator, 12-14 17:20; artifacts/trainworld/claude-reviews/t6551-code.md):**
- **Finding 1 is in this task.** When two rails of one piece meet each other at the joint and lead into the same track, `settle_old_joins` keeps both joins, and I6 accepts them. A save repair never cuts a line or a passing track off. Rails that lie a spacing apart (her Berlin links) are settled as planned. Test: a station with passing tracks as 0.5.0.2 laid them, island and side, opened as an old save: every line that ran still runs on its own track.
- **Finding 2 is in this task.** The stored join is the one truth, so `track_trace`, `way_conns`, `joint_slot` and `corridor_step` read it, and `way_conns` adds no pair between two pieces of 2+ tracks. Test: shift a joint (delete on opposite sides), then reverse a track; the same with a station on the joint.
- **Finding 3 is in this task:** at a fresh cut made for passing tracks, the line's own tracks join themselves, paired by track key as `split_conns` does. Adding passing tracks never shifts the line.
- **Findings 4 and 5 are not:** 4 becomes its own task (as on master today), 5 can't be reached by a player.

**Build it with the fixes in item 5 of notes/T-6551-check.md (Neon, PASS WITH FIXES, 12-14); where they differ from this plan, the check wins:** a new track from Add a track or the panel never merges into a track already joined across, but Add passing tracks still joins the line at both ends (else they are dead ends; notes/passing-tracks-shape-2026-12-14.md), with a test; two new tracks of one edit that follow the same neighbour across a joint join each other whatever their spacing (10 m out beside a side platform, 4 m past it; test: two track side platform station, plain joint 30 m past it, one track added, one track through the joint); `1 -> 2+` widening still clears the single's old ends; `split_conns` stays (or all-new joints pair aligned rails, never the fan); the three ignored real-save tests are updated.

Anita, 12-14 16:05, the rule for added tracks: "they can join a loose end they line up with and not merge into the track beside them."

One landing, Gemini Neon, about 110 minutes. After T-6501 lands. Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/` or `app/`.
Read on master 1b4d73927 and probed on 8800's simulation build (f2c471673) in Node. No new code was run. Probes: `artifacts/trainworld/scratch/t6551plan/`.

## Cause
A joint whose track ends have no ids holds no joins. Every read works them out again by counting tracks (`connector` through `pair_window`). Three things follow when a piece gains or loses tracks:

| What she sees | Why | Probe |
|---|---|---|
| Thin diagonal links, lines pushed along them | 6 against 4: the 4 are centred on the 6, the extras merge into placed tracks | `b1.mjs`, `b5.mjs` |
| Every track and route steps one track sideways, then runs straight | Equal counts again, but on other tracks (add one on the left, delete the right one): joined in order, so all shift. On 4 tracks: 2 links of 4 m; on 6 with three added and three deleted: 6 links of 8 m | `sh2.mjs` |
| Deleting an added track breaks every line at the station, with a warning | Three tracks added beside a 6 track station, one deleted: 8 against 9. Added ends are loose, but the window still counts and ranks them wrong, so all six old tracks lose or change their join. 3 of 3 lines break, with tracks added on the right, or two deleted on the left | `ln.mjs` |
| Placed rails bend into the neighbouring track | `Op::lay` marks every end of a re-laid piece as laid, so `end_eases` bends its placed tracks onto the rail they are wrongly joined to. Delete two, add one: 1 or 2 placed rails of the 6 track piece move 4 m | `sh2.mjs` |

Control (`sh3.mjs`): with joins stored before the same 20 edit sequences, no links in any, and no placed rail moves. (The rails it still lists are new tracks that took a deleted track's key.)

**Where a rail lies:** each track stores its own offset (`TrackRec::off`), which a delete or an add keeps. Its end ramps (`TrackEase`) are the part that goes wrong, since they follow the joins.

**Her save.** The only bad joint is node 1. Drawing the double on from the loose pair ran `convert_node`, which wrote the guess down. Stored pairs there, north track against south track counted from the west: 1-1 right; 2-1, 3-2, 4-3, 5-4, 6-4 wrong; 5 and 6 into the double right. The northbound line arrives on south track 4, can only leave on 6, and takes automatic crossover e50 back to 4. That explains the forced route fully. Storing joins from now on does not repair this joint, because it already holds wrong ones. The load step below does.

**"Complains about converging track"** is not a refusal. The double is laid (`add_route` returns 0). It is R58's red badge, "Unusable converging one-way track": the wrong joins get written at that moment and pair tracks that run head on. With joins stored first: no badge, 8 of 8 (`b2.mjs`, `b3.mjs`). Same cause, no separate task.

**The same station case with joins stored first** (`ln.mjs`): 0 of 3 lines break in all six variants, and no links. On her own save, three tracks added on the left and two deleted from the station's piece breaks Line 2.

## Model and invariant
**A join is made once, when track is laid, and stored. Only the new track's end can be given a join or be bent. Deleting a track removes its joins and changes no other.**
So after any edit or load, every track end at a joint of two or more pieces has an id, and the stored pairs are the whole truth.

**Why not simpler.** Converting the joint inside the delete only (25 minutes) leaves the panel, Add a track and every old save on the guess. Deleting `pair_window` outright is not possible: it is also the rule that picks the first joins for new track (passing loops, single to double, 0.4 saves). It stops being read after that.

**Why one landing.** Storing alone leaves her save and every old one broken. Dropping merges alone leaves the sideways step, which has equal counts and no merges.

## Changes
1. **net/conns.rs, new `store_joins`**: for given nodes, the ops that give every end without an id one, with its first joins.
   - A piece where every end there is new: what `convert_node` gives today.
   - A new track beside placed tracks of its own piece: the rail across nearest its own, never the count window. `Join::Loose` ends get an id and no pair.
   - Two placed ends are never given a new join.
2. **world/reroute.rs `apply_rerouted_inner`**: run it on the nodes the edit derived, before `end_ops`, in trials too, folded into the inverse like the steps around it. One owner for every edit.
3. **wasm/mend.rs `mend_one`**: the same call where it stores `end_ops` for kept sketches.
4. **wasm/rebuild.rs `edge_ops`**: a piece made wider keeps its placed tracks' ids; only new tracks start without. Making a piece single in the panel keeps joining both tracks of a double, as today.
5. **net/conns.rs `drop_cross_pairs` becomes `settle_old_joins`**, run once on a save or clip below the new level, where it runs today (wasm/saves.rs `load`, wasm/copy.rs `paste`). Per joint: drop what `off_track_pairs` refuses, give every end an id and its joins, then between each two pieces of 2+ tracks across it:
   - a join whose rails meet (within `LEAD_M`, drawn offsets) stays;
   - an end whose join doesn't meet takes the rail that meets it, if one does and it isn't loose;
   - the rest go nearest first, one join an end; extra merges are dropped.
   Joins with a single on either side are left alone. Lines that ran and now don't go into `link_broken`, so `mend_old_cycles` routes them again as after T-6150.
6. **invariants.rs `after`**: I6 also reports an end without an id at a joint of 2+ pieces, and an end with two joins to one piece of 2+ tracks where one of them doesn't meet (what `leads_at` draws).
7. **save.rs**: level constant renamed for the new level; `trainworld/sim/save-levels/T-6551.level`, no block.
8. **Docs.** track-rules.md: R13 reworded ("A track end's joins are stored when track is laid; deleting or adding a track changes no other track's joins"), I6 in its check. track-and-service.md: the plain joint paragraph (T-4757, T-6150). net/conns.rs head comment. DECISIONS.md (Track): replaces the 12-08 leftover "one nobody has edited since ... still connects by the old default". test-scenes.md: her Berlin save.

## Deletes
- wasm/links.rs `plan_removal` / `post_split_removal_ops`: `split_conns`, its id and pair code, and that parameter.
- wasm/rebuild.rs `keep_rebuild_conns`: the second half (T-4932 loop joints), and clearing placed ids in `edge_ops`.
- save.rs `FAN_TRACK_LEVEL` (renamed, not kept beside).
If a test shows one is still needed, keep it and name it in the report.

## What stays guessed
Nothing after an edit or load. Inside a plan not yet applied (`sketch`), ends without ids still read the laying rule; the halves of a cut are the usual case, joined track for track, which is right. `loop_link_ops`, `pair_route_ends`, `link_end`, `bundle_ends` still write their own joins for new track. Folding them into `store_joins` is a cleanup, not needed for any player.

## Readers and writers (from a search; tests left out)
```
connector         net/conns.rs:383 (owner) 537 681 929 964 995 1047  bundle_ways.rs:26  compile.rs:604  loops.rs:338
                  wasm/oneway.rs:350  wasm/route.rs:1503  wasm/saves.rs:113
pair_window       net/conns.rs:243 (owner) 325 333 404
convert_node      net/conns.rs:528 (owner)  save/decode.rs:632  wasm/route.rs:923 925 1824 1914 2078 2205 2271
conns_at          net/conns.rs:172 (owner) 384 489 517 546 862 873 900  compile.rs:651 1194  loops.rs:358  save/decode.rs:631
                  wasm/copy.rs:325  wasm/crossovers.rs:1122 1123 1601 1602  wasm/flyover.rs:506  wasm/links.rs:138  wasm/oneway.rs:343
                  wasm/rebuild.rs:689 821  wasm/route.rs:975 977 1823 1912 2076 2203 2270  wasm/saves.rs:90
Op::Conns written loops.rs:399  wasm/copy.rs:327  wasm/crossings.rs:507  wasm/crossovers.rs:809 1173 1174 1610  wasm/flyover.rs:304 318
                  wasm/links.rs:1339  wasm/oneway.rs:426  wasm/rebuild.rs:760 762 829 831 1645
                  wasm/route.rs:1052 1053 1885 2008 2172 2241 2326 2414 2519 2520  (applied: world/ops.rs:609)
set_conns         net/conns.rs:178 (owner) 518  save/decode.rs:587 652  world/ops.rs:613
drop_cross_pairs  net/conns.rs:507 (owner)  wasm/saves.rs:202  wasm/copy.rs:163
conns_old         net.rs:1460  net/store.rs:217  save/decode.rs:69  wasm/saves.rs:171 191  wasm/mend.rs:82 102
off_track_pairs   net/conns.rs:483 (owner) 513  invariants.rs:473
keep_on_track     net/conns.rs:493 (owner)  wasm/route.rs:1973  wasm/rebuild.rs:757
way_conns         wasm/oneway.rs:294 (owner) 470  wasm/draw.rs:582  wasm/links.rs:221 1400  wasm/platforms.rs:1283  wasm/rebuild.rs:1253
leads_at          ends.rs:429 (owner)  wasm/polylines.rs:136 446 663  wasm/service.rs:773  wasm/snapshot.rs:125
FAN_TRACK_LEVEL   save.rs:459 465  save/decode.rs:69  tests: conns_tests.rs:1307  lane_preview_tests.rs:687  trackflip_tests.rs:1060
```

## Tests, in wasm/conns_tests.rs unless named
**First, failing on master: the station case (Anita, 12-14).** `ln.mjs`' shape, built by hand: a 6 track station with 6 tracks carrying on at both ends, three lines, three tracks added beside it on one side, then one and two of them deleted, each side. Expected: the removal report names no line, no line breaks or changes its path, every other track keeps its joins and rails, no links; undo puts all back. The same on her save with Line 2.
- **Second: the delete table.** Two 6 track strokes end to end, slots 4 and 5 of the south piece deleted. Expected: no links; tracks at 10, 6, 2 and -2 run straight on; -10 to -2 refused. Then 3 to 8 tracks, 1 or 2 outer ones deleted, either side, either piece, blueprint and built, one at a time, then undo.
- **The shift table:** the ten sequences of `sh2.mjs` (delete, add, add then delete on the other side), on 4 and 6 tracks. Expected: no links and `assert_rails_kept` for every track that stayed. A new track may reuse a deleted one's key, so compare tracks that were never deleted.
- **Panel:** 6 to 4, 4 to 2, 6 to 3, 4 to 3, 2 to 4, 4 to 6: tracks that stayed keep their joins and rails. 2 to 1 still joins both tracks of the double.
- **Her redraw:** after the delete, a double from the loose pair, with and without a picked track: laid, no badge (`node_unusable` 0), it joins the two loose tracks, lines on all four straight tracks run.
- **Real forks stay:** a single into a double, 4 tracks drawn off 2, a passing loop: same joins as master's.
- **Every end has an id** after each edit above, and preview equals edit.
- **mend_tests.rs, ignored, her Berlin save** (`artifacts/trainworld/scratch/orchestrator/berlin/trainsworld-berlin-day-2.save`, read as `load_real` does). At node 1: tracks 1 to 4 from the west join 1 to 4, 5 and 6 join the double, no links, no badge. Line 2 runs, its northbound path has piece 45 and not crossover 50. Nodes 36 and 40 (drawn forks) keep their pairs. No rail moves. Saved and loaded again: nothing changes.
- **Held saves once** (a scratch run, not a standing test): the Downloads saves of `sv.mjs`. Every line that ran still runs; print the lines that moved and what the mend laid. Any stopped line: stop and report it.
- **Stop rule:** an existing test that fails and states another rule. Expected to change on purpose: the level constant in three tests, and t6150's old clip case, where extra merges with no meeting rail now go. Report each with old and new line.

On 40 of the newest held saves (under 900 KB), 21 have such links: 474 at 226 joints. In 432 of them one of the two tracks has a rail straight ahead that it should join instead (`sv.txt`, read from stored offsets, ramps not counted).

## What the player will see
1. Adding tracks beside a station and deleting some again leaves its lines running, with no warning.
   Delete, add or change the number of tracks on one side of a joint: the tracks that stay keep running straight on. No diagonal links, no sideways step, no bend.
2. A deleted track's other half ends at the joint as a loose end.
3. Drawing on from the loose pair joins those two tracks, without the red badge.
4. Opening her Berlin save: the links and badge are gone, and Line 2 runs straight on its track. The automatic crossover it was pushed over may stay until the line is next edited.
5. Opening any older save: the same links go. A line that could only run over one is routed again, with a crossover where it needs one, or is listed as stopped by the existing notice.

Changelog (track, fix): "deleting or adding tracks no longer shifts the tracks beside them onto each other". No new in-game text.
**Not covered:** rails already bent and saved that way. They meet the track they bend into, so they look like drawn curves and stay; undo, or delete and redraw that piece. Her held save has none at this joint.

## Not asked for
- The fork where a single opens into a double is drawn plain grey in direction mode, since the link carries no direction. Colour it by direction? A small app task, about 30 minutes.

## Found beside it, for its own task
Adding a track on the left of Berlin Central (piece 43) moves four placed tracks' station curve by up to 6 m, and deleting the track doesn't put it back; on the right nothing moves (`sh2.mjs`, first lines). That is the station laying its curve again on a count change (R8, `apply_spread_updates`), not joins, so T-6551 doesn't change it. Rule: an added track gets its own push and no other track's changes. Check it again on T-6501 first.
The refusal in platform2.png ("Track can't join both tracks where a station is curving them apart") probably comes from the same guessed joins through `opened_spreads`; not reproduced.

## Order with other work
- **T-6501 first** (about to land): it rewrites the lines right after change 2 in `apply_rerouted_inner`, and its `unconnected_end` reads joins.
- **T-6366 first if it is ready**: both edit wasm/saves.rs `load`. Its "longer" flag uses `conns_old`, which now covers more saves.
- **T-6515**: net/conns.rs `joined_ends` only, no shared function; any order.
- **Then T-6476** (net/conns.rs `bundle_pick`, wasm/draw.rs): which ends are free is now right, so its step 0 may read differently. **Then T-6491**, whose `added_pick` replaces the "nearest rail" line in change 1.
- **T-6485, T-6542**: no shared function (stations, turning room).

## What T-6491 would do at this station
- **As its plan stands:** each added track merges into station track 6 at both ends of the stretch, since no loose track lines up. That is not what she asked for here ("adding track should just add the track and not connect anything").
- **Under the orchestrator's working assumption** (an added track may join a loose end that lines up, and never touches a join that exists): nothing connects here, and gloomilktea's Seoul case still joins. T-6491 then loses the "merges into its neighbour" and "curves onto it" rows and its change 6, and gets smaller.
- **T-6551 needs no answer:** Add a track's ends stay loose, as today, and `store_joins` gives a loose end an id and no pair. Both readings build on it, since a deleted added track then takes only its own joins.

## Edit time and derived state
Per edit: the joints it touched, a few ends each. No world scan. Loading an old save: one pass over joints and a second derive of what changed; report load time and save bytes on the NYC save against master's in the same run. Derived state: none, it removes one.

## Done command
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, the ignored Berlin test with `--save`, `node trainworld/checks/gates.mjs --change fix`, then `agent_cargo.py wasm` and one game run on her save: open it, add a track at Berlin Central, delete another, look at the joint.

## Production files
```
trainworld/sim/src/track/net/conns.rs#store_joins#settle_old_joins#drop_cross_pairs#convert_node
trainworld/sim/src/track/world/reroute.rs#apply_rerouted_inner
trainworld/sim/src/track/invariants.rs#after
trainworld/sim/src/track/wasm/mend.rs#mend_one
trainworld/sim/src/track/wasm/rebuild.rs#edge_ops#keep_rebuild_conns
trainworld/sim/src/track/wasm/links.rs#plan_removal#post_split_removal_ops
trainworld/sim/src/track/wasm/saves.rs#load
trainworld/sim/src/track/wasm/copy.rs#paste
trainworld/sim/src/track/save.rs#FAN_TRACK_LEVEL
trainworld/sim/src/track/save/decode.rs#decode_at
trainworld/sim/save-levels/T-6551.level
trainworld/docs/track-rules.md
trainworld/docs/track-and-service.md
trainworld/docs/test-scenes.md
trainworld/DECISIONS.md
```
Plus wasm/conns_tests.rs, wasm/mend_tests.rs, and the level constant in wasm/lane_preview_tests.rs and wasm/trackflip_tests.rs.

## Estimate
About 110 minutes, a guess: first tests 15, storing 25, load step 30, deletes 10, tests and full suite 30. Nearest landings: T-6150 (+237/-181), T-6146 (+232/-89). If it runs over, the deletes and the panel part (change 4) can follow; changes 1, 2, 3, 5 and 7 must land together.

VERDICT: simplest
