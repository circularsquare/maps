# T-6491 plan: an added track connects by itself

**Call made mid-build, 12-16 18:47 (orchestrator, answering t6491's question 1):** Orchestrator: don't use your shorter wording (it changes her words: 'copies', 'aligned', 'direction'). Use this 30-word version of her approved text, same meaning: 'Adding a track takes its neighbour's drawn shape and spacing (10 m or more beside an outward platform); its ends join free ends they line up with, taking their way.' Keep 'lines up' = within 0.5 m in the docs. Carry on. Question: "T-6491 feature gates reject the exact approved R90 at 35 words (max 30). Keep it for an orchestrator override or approve this shorter wording? I recommend: An added track copies neighboring shape and spacing (at least 10 m beside outward platforms) and joins only aligned free ends, taking their direction. The 0.5 m is in docs."

**Call made mid-build, 12-16 19:05 (orchestrator, to t6491):** Orchestrator, after Neon's diagnosis (r-2d908ce7) and Neon's review (VERDICT ok, artifacts/trainworld/review/T-6491-code-review.md): the failure is the test setup, not the code. The station=true case places a side-platform station (old_pick defaults to TEMPLATE_SIDE), so R90 lays the added track 10 m clear of the outward platform, 6 m from wx's rail, and it rightly doesn't join. Place an island-platform station there as the plan asked (add_station_as with TEMPLATE_ISLAND, like t5240), keeping the expected results. Then run the other planned tests, agent_cargo.py test --full, the source gates, and report. A failing test: CLAUDE.md 'A failing test'. A rebase conflict: agent-tree.mjs continue t6491, never git add.

**Call made mid-build, 12-16 19:22 (orchestrator, answering t6491's question 1):** Orchestrator: approved, setup only: remove station E, reverse the Y-E double with set_tracks_way before the sequential adds, undo both adds and check save bytes, and undo the setup reversal for the combined pick so it tests the way against the default. Keep every assert. If after that an added track's end still doesn't take the way of the free end it joins, that is a code fault under R90 ('taking their way'): fix the code, not the test. Question: "The third planned test fails at Y, None instead of Some((3,0,2)). chain_with_tracks puts a station at E so R90 makes the Y-E addition 6 m out of line. Also a default Y-E addition runs opposite its neighbor, unlike the outer quad way, and must keep its placed way in the next edit. I recommend setup only: remove station E, reverse the Y-E double via set_tracks_way before sequential adds so the first added track gets the quad way, undo both adds and verify save bytes, undo the setup reversal for the combined pick so it tests propagation against default. Keep all asserts. Approve or prefer differe"

Rewritten 12-16 against master 0a2b00c37 (after T-6718, 418114e7f); revised the same day after Neon's check
(`notes/T-6491-check.md`: the extra trial per hover, ways across several picked stretches, a missing caller). Read
only; nothing built or run. Paths are under `trainworld/sim/src/track/` unless they start with `app/` or `trainworld/`.

## Her words, and what is settled
- 12-14: "i guess we ned to have add a track connect a new track by itself, yes ... just reverse the 11-21 calll
  completely." The 11-21 call (asks-log a-2026-11-21-21: "loose, manual connection only") is reversed.
- 12-14 16:30: "they can join a loose end they line up with and not merge into the track beside them." (DECISIONS.md
  2026-12-14 already records it.) So no curving onto an end to the side and no merge into a track already joined.
- 12-16: "adding a track should change no other track's joins ... adding a track should justadd another track beside.
  there should be no fake hops added."
- Direction (R68, her 12-11): an added track runs the way of the track it joins. Side choice stays as master has it
  (her 12-14: "whatever we currently do, we can juts keep it like that").
- Old saves only need to load and come out the same (her 12-14), so nothing is joined on load.

**One landing**, about 75 min, Astra. The 12-14 plan's landing 2 (join old saves on load) is dropped: it changes how
old saves come out. An old loose end is joined instead the next time a track is added beside it.

## Model and invariant
**The added track joins exactly what a single drawn by hand to that spot would join, where that end is free (no
partner, loose or not) and lines up with the new track's end within `LEAD_M` (0.5 m). No join that exists changes, no
other track's direction changes, and nothing placed moves.** Where no such end exists, the new end is stored
`Join::Loose`, as on master. The new track takes the way of the placed track it joins.

The rule is decided once, where joins are already decided: `store_joins`, in the edit's own apply. Add a track only
marks which ends are its new track's segment ends (`Op::Laid`). So the per-segment trials, the price hover's trial and
the click's run all get the same answer, with no extra trial.

| Across the joint | The new track's end |
|---|---|
| A free track end lined up, unjoined or `Join::Loose` (gloomilktea's Seoul joint) | Joins it, takes its way |
| A track added in the same edit, or earlier, lined up | Joins it; ways carry on from whichever reaches placed track |
| A track already joined (a fan, a single that carries the neighbour, a passing loop end) | Stays loose |
| Nothing lined up, a bare end, a busway | Stays loose |

**Why nothing simpler works.**
- **Store `Join::Auto` at the segment ends and stop there** (one word in `segment_ops`). `store_joins` (T-6551) would
  join gloomilktea's joint, but it also joins a fresh end to "a lone non-branch single" across even when that single
  carries the neighbour already (a double tapering to single, a passing loop's end, a junction with a single branch),
  which is the merge she ruled out; an end that finds nothing stays unjoined `Auto`, which drops the "Draw from here to
  connect this track" dot and `link_pick`'s hand link (both read only `Join::Loose`/`Link`); `store_joins` never pairs
  with a `Join::Loose` end, so a track added beside an earlier added one stays broken; and beside a double the new
  track runs opposite its neighbour, which meets a quad drawn A A B B head on.
- **Decide in `add_track_plan` from one more trial** (this plan's first version). Correct, but a one-segment price hover
  goes from 2 trials to 3, and `trial_light` prices the whole save when a station is touched.
- **Change `store_joins`' rules for every tool** (free singles only, loose ends free). Passing tracks at a branch, the
  panel's widen and flyover pieces go through the same rules; changing them all to fix one tool is wider than asked.
- **A synthesised click through `clicked_ends` + `link_end`** (the 12-14 plan). A second picker beside `store_joins`,
  and `link_end` writes hand links (`Join::Link`) on both ends.
- **Join old saves on load.** Breaks "old saves load and come out the same".

## Changes (master as it is)
1. **ends.rs `LaidEnds`**: one more field, `added: Vec<Vec<(u32, bool, u8)>>`: each added track as its run of
   `(piece, rev, key)` in segment order, so its two segment ends are the first piece's end at the start and the last
   piece's end at the finish. `is_empty`, `of` and `run` list it (their literals name every field);
   `world/reroute.rs` `marked` extends it like `runs`.
2. **wasm/crossings.rs `segment_ops`**: segment ends get `Join::Auto` (today `Join::Loose`), and the segment's
   `Op::Laid` also carries its run in `added` (keys from `add_tracks_on`'s `keys`, now dropped as `_`). A ring has no
   ends and no `added`. `add_track_plan`: if a side's trial is refused, try that side once more with
   `segment_ops`' master ops (ends `Join::Loose`, no `added`), so a join never costs a segment that master accepts.
   This costs a trial only after a refusal.
3. **net/conns.rs `store_joins`** takes the added ends (`(edge << 1 | end, key)`, from `laid.added`). Each such end at a
   node takes one rule and none of the others: it pairs with the nearest end across, on any port, that has no pair, is
   not `Join::Link`, and lies within `LEAD_M` of it (`pos_m`), loose ends included; that is the 2+ branch of step 2
   with the loose refusal lifted and the single branch, fan branch and `side_fresh` skipped. A loose end it pairs with
   becomes `Join::Auto` in `edge_map`, as `link_end` turns one into `Link`. An added end left with no pair is written
   `Join::Loose` in `edge_map`. Every other end goes through the rules as today.
   `world/reroute.rs` `store_joins_ops` passes them through; `apply_rerouted_inner` passes `laid.added`'s ends (its
   `laid` is read before the apply); `wasm/mend.rs` `mend_one` and `bench.rs` pass none.
4. **world/reroute.rs `end_ops`** (already the owner of lay-time copied ways, R68): for the `added` runs, after the
   joins are stored. A run takes its way from a segment end whose partner (`Network::track_partner`) is placed track,
   the start end first. Then, until nothing changes (at most once per run), a run with no way yet takes it from a
   segment end joined to another added run that has one. That carries the way along stretches picked together, as if
   added one after the other. The way is written on the run's new record on each piece (flipped where `rev`), `set`
   left false; a run that reaches no placed track keeps the way `segment_ops` gave it.
5. **net/conns.rs `carried_ways`**: its `partner_way` closure becomes one `Network` helper (the way a partner
   `(edge, end, slot)` carries into the end it is read from), called by `carried_ways` and change 4.
6. **Comment and docs**: the `add_track` doc comment's 11-21 sentence; docs and wiki below.

No change to `addtrack.rs`: `add_tracks_on` takes the ends' join from `Addition.join`, and `widening_recs` keeps every
existing track's joins and way (T-6718). `LaidEnds::gained` marks only the new keys on 2+ pieces, so `end_eases` bends
only the new track's end onto the rail it joins.

## Readers of what moves (grep on master, tests left out)
What moves, each with its one owner:
- the join stored at a new track's segment ends, and a placed loose end becoming `Auto` when one pairs with it
  (owner: `store_joins`, for the ends `segment_ops` marks);
- the pairs at those nodes (owner: `store_joins`, written as `Op::Conns` by `store_joins_ops`);
- the new track's way (owner: `end_ops`);
- `LaidEnds::added` (owner: `segment_ops`; read by `marked`, `apply_rerouted_inner`, `end_ops`).
```
Join::Loose / loose flag read
  compile.rs:84 apart  compile.rs:114 end_at  compile.rs:570 compile_piece  loops.rs:413 loop_link_ops
  net/conns.rs:134 auto_rank  :241 node_ends_with  :376 connector_with  :620 :637 :644 :701 :707 store_joins
  net/conns.rs:824 :825 :841 :842 settle_old_joins  :1146 bundle_widen  :1194 meet_ends  :1557 :1586 nearest_pairs
  net/corridor.rs:68 inline_other  :119 track_step  tracks.rs:51 code  :60 of_code  :81 apart  :603 loose_at  :714 valid
  wasm/draw.rs:989 link_pick  wasm/oneway.rs:298 :341 way_conns  wasm/route.rs:1027 drawn_tail_merge
  wasm/route.rs:1732 :1748 end_target_offs  :1813 link_end  :1929 pair_route_ends  :2075 bundle_ends
  wasm/route.rs:2540 test_pick_from_point  wasm/saves.rs:110 has_auto_off_track_step
  wasm/snapshot.rs:911 loose_track_ends_from -> app/src/workers/stateRowsParts.ts:416  ways.rs:198 end_vote
pairs read through partners
  compile.rs:384 line_slots (loops, stub turns, upkeep)  net/conns.rs:958 :966 clicked_ends (unconnected_end)
  net/spread.rs:1067 is_loose_end  net/stations.rs:1619 continues_across  shunt.rs:86 :87 past_platform_start
  wasm/draw.rs:1019 joins_only_loose_tracks  :1066 branch_end  wasm/polylines.rs:552 line_polylines_in
  wasm/route.rs:430 drawn_crossover
LaidEnds literals and merge
  ends.rs:68 is_empty  :73 of  :86 run  world/reroute.rs:670 marked  (addtrack.rs:600, wasm/route.rs:2452,
  world/load.rs:238 use ..Default)
callers
  add_track_plan: wasm/crossings.rs:32 add_track, :43 preview_add_track; app: workers/clockEdits.ts:255 (add_track),
  :785 (preview_add_track), game/blueprintPick.ts:316, ui/TrackPicture.tsx:30, ui/inspector/PlatformPicture.tsx:116
  store_joins: world/reroute.rs:37 store_joins_ops <- :108 apply_rerouted_inner, wasm/mend.rs:247, bench.rs:168
  carried_ways: world/reroute.rs:422 end_ops, wasm/crossings.rs:392 drawn_added_track
```
None of the `Join::Loose` readers changes: an end that joins nothing is still `Loose`. The pair readers see a joined
end as joined, which is the point: `line_slots` now counts a joined added track for loops and stub turns (T-6718
counted only joined tracks for this reason), and `is_loose_end` no longer treats it as a loose end for spreads.

## Deletes
- The 11-21 sentence in `add_track`'s doc comment ("connects to nothing at the segment's ends (her 11-21 call:
  connections are manual)").
- `segment_ops`' `Join::Loose` at segment ends (the `end` closure's Loose branch); the end is now decided in
  `store_joins`.
- The sentences in docs/track-and-service.md "Add a track" and wiki/tracks.md that say an added track connects to
  nothing.

## What the player will see
Adding a track where the track beyond carries on as a free track (a double drawn off the middle of a wider bundle, as
on gloomilktea's Seoul map) connects the new track straight into it, running that track's way, so lines use it with no
crossovers. Two stretches picked together, or one after the other, join each other where they meet and run the same
way. A track added beside an older loose end it lines up with joins it, old saves included (when the track is added,
not on load). Where nothing lines up, or the track across is already joined, the end stays loose with its dot, as
now. No placed track moves, and no other track's joins or directions change.
Changelog (track): "Add a track joins the new track to a free track it lines up with at either end." No new in-game
text; the hover "Each segment goes to the next junction or track end" stays true.

## Not asked for
- Curving onto an end beside the new track, or merging into a joined track (she ruled both out).
- Joining old saves' breaks on load (the old landing 2).
- The same rule for other ways of adding track (the panel's widen, passing tracks, flyovers).
- Showing the connect dot on other unjoined ends, or changing which side the track goes.

## Edit time and derived state
- **Edit time:** no extra trial: a click and a price hover run as many applies as on master (a second trial only for
  a side that is refused). Inside each apply, per added segment end, one pass over the node's ends (`O(ports)`) in
  `store_joins`, and in `end_ops` a `track_partner` read per end plus at most one pass per run over the runs. No
  whole-world scan.
- **Derived state:** none new. Joins are stored pairs, a joined loose end is a stored `Join::Auto`, the way a stored
  record, the bend a stored ease from `end_eases`, all as for drawn track. `LaidEnds::added` lives only inside one
  edit's ops (its inverse is empty, as for every `Op::Laid`).

## Save level
**No.** No new stored value and no load change: `Join::Auto`, `Join::Loose`, pairs and ways are written as today, and
old saves load untouched. `save.rs` and the held-saves check are not touched.

## Track rules
Sent to Anita as a new row R102 after R70:
| R102 | An added track's end joins a free track end across that it lines up with, loose or unjoined, and takes its way; otherwise it stays loose, and no other track's joins or ways change. | rule | `wasm/crossings.rs` `segment_ops`; `net/conns.rs` `store_joins`; `world/reroute.rs` `end_ops` | `wasm/addtrack_tests.rs` `t6491_added_tracks_join_free_tracks_they_line_up_with`, `t6491_an_added_track_never_merges`, `t6491_added_tracks_join_each_other_in_any_order` |
**Fold instead (goal T8, the check's item 6):** no new row; R90 becomes "Adding a track takes its neighbour's drawn
shape and spacing (at least 10 m beside an outward platform), joins at each end only a free track end it lines up
with, taking its way, and deleting one removes only its own." with the code and tests above added to R90's columns.
I'd fold: it is the same act R90 already owns, and the row count stays at the T8 baseline. R13 and R68 need no new words.

## Fixture
gloomilktea's Seoul save is not in docs/test-scenes.md "Her saves" (only her Korea day-1737 save is), and old saves
test only conversion, so the nearest scene: `chain_with_tracks(api, [4, 2, 2, 4], None)`. Its double X-M is drawn off
the quad W-X's end, so the quad's outer two tracks are free at X, the shape of node 139 near Yongsan (six tracks with a
double off their middle). At Y the quad is drawn off the double and fans onto it, so the same add also shows an end
that must stay loose. `single_loop()` for a passing loop's ends; `chain_with_tracks(api, [4, 2, 2, 2], Some(400.0))`
(the bypass makes X and Y junctions) for two stretches.

## Tests, in wasm/addtrack_tests.rs
- **First, fails on master:** `t6491_added_tracks_join_free_tracks_they_line_up_with`. `[4, 2, 2, 4]`, both running
  sides. Assert the quad's outer tracks at X have no partner. Add a track on X-M, side +1, then -1. Each new track's
  end at X has `track_partner` = the quad's outer track on its side, its way equals that track's (on master it runs
  the other way from its neighbour), and at Y both new ends are `Join::Loose` with the quad's fan pairs unchanged
  (`conns_at(y)` equal before and after). The pairs at X between the old tracks are unchanged. The price hover
  (`preview_add_track`) before each add equals the charge.
- `t6491_an_added_track_never_merges`: `single_loop()`, Add a track on the loop's double. Both ends `Join::Loose`, the
  singles' pairs at the loop ends unchanged, `on_loop` and the quote's station part the same as before.
- `t6491_added_tracks_join_each_other_in_any_order`: `chain_with_tracks(api, [4, 2, 2, 2], Some(400.0))`, both
  running sides. The bypass makes X and Y junctions, so X-M-Y and Y-E are two stretches meeting at Y. X-M-Y reaches the
  quad's free outer track at X; Y-E reaches nothing free. (a) Add on Y-E, then on X-M-Y, same side: Y-E's end at Y
  (stored `Loose`) becomes `Auto` and joins X-M-Y's, and both runs take the quad track's way. (b) Undo both (the save
  bytes come back), then add both in one pick: the same pairs and the same ways, the Y-E run's way coming through X-M-Y
  (change 4's carry-on).
- Nothing placed moves: the scene checks (I3, I4) run on every test edit; add `offset_tests::assert_rails_kept` on all
  placed rails in the first test, plus one case with a station placed on X-M near X before the add (its spread at
  the joint). If that one moves a rail, stop and report: it is its own task.
- Expected to stay green unchanged: `t4024_double_to_four_tracks_in_two_adds` (its ends at X and Y face joined
  doubles, so they stay `Loose`), `connect_tests::t4067_four_tracks_connected_by_singles`, `conns_tests` t4826 cases,
  `bundle_ways_tests::quad`. Any other test whose expected result changes: stop and report it with old and new.

## Done command
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (joins move routes), then
`node trainworld/checks/gates.mjs --change fix`. Budget row "Trip figures, sim": no game run, no benchmark in the
tree. The orchestrator's NYC figure run at landing should show no change (no added-track end there is known to line
up with a free end); a change there is worth a look.

## Production files
```
trainworld/sim/src/track/wasm/crossings.rs#add_track#add_track_plan#segment_ops
trainworld/sim/src/track/net/conns.rs#store_joins#carried_ways
trainworld/sim/src/track/world/reroute.rs#store_joins_ops#apply_rerouted_inner#end_ops#marked
trainworld/sim/src/track/ends.rs#LaidEnds#is_empty#of#run
trainworld/sim/src/track/wasm/mend.rs#mend_one
trainworld/sim/src/track/bench.rs
trainworld/docs/track-rules.md
trainworld/docs/track-and-service.md
trainworld/wiki/tracks.md
trainworld/wiki/read/tracks.md
trainworld/DECISIONS.md
```
Tests:
```
trainworld/sim/src/track/wasm/addtrack_tests.rs
```
Docs: track-and-service.md "Add a track": replace "Its ends are `Join::Loose` at the segment's two end nodes ...
connecting is the player's." with the model above in two sentences, and the way sentence gains "unless an end joins
a track, whose way it takes". wiki "More tracks": "connects to nothing at its ends, so no line uses it until it is
joined to other track" becomes "joins a free track it lines up with at either end and runs that track's way; an end
with nothing to join stays loose until you draw track to it". DECISIONS.md, Track: "2026-12-16 (T-6491): an added
track joins a free end it lines up with, loose ends from earlier adds and old saves included, takes its way, and
otherwise stays loose; the edit's own join pass decides it, so the hover costs what it did; nothing is joined on load
(her 12-14: old saves only load the same)."

## Estimate
Astra (track sim). About 75 min: first test 10, `LaidEnds` and `segment_ops` 10, `store_joins` 20, `end_ops` ways and
the helper 15, the other tests 10, docs and gates 10. About 110 production lines. Nearest landings: T-6729 (+140/-63,
Astra 45.5 min), T-6718 (+107/-157, Astra 25.8 min for its last run), T-6476 (Astra 11.6 min).
**Split, if needed:** ways (change 4) can land on their own after the joins; without them a joined track keeps
master's way, which can meet the track it joins head on, so both should ship in the same release.

**Least sure of:** (1) whether the bypass single at Y sits on the new tracks' side; if it lies within `LEAD_M` of
them the builder puts the bypass on the other side (negative `bypass_y`) and says so. (2) A joined added end at a station's spread: R59 reads it as connected now; T-6478 should keep placed rails, and the
station test checks it. (3) An old save's `Join::Loose` end with no id: `store_joins` gives it one as today and the
added end may then pair with it; checked by the second half of the third test only for ends laid now.

VERDICT: simplest
