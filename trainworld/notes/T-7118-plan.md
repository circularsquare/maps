# T-7118 plan: rails that meet at a node are joined (landing 1 of 2)

**Call made mid-build, 12-19 14:03 (orchestrator, to t7118):** Design round done: read the 'Design round 12-19' section at the top of notes/T-7118-plan.md (it overrides the older sections). The Warsaw ends are Add a track's old loose ends (before T-6491), not player intent: pair lined-up ends that have no pair there, loose ones included (set Auto), nearest first, one to one; at edit time leave alone loose ends laid by that same edit. Its Neon check (notes/T-7118-check2.md) passed with three gaps: verify each against the code and handle it as the check says, or say in your report why not. Her 12-19: 'yes lets please attach any loose ends that match up exactly. we can fold in R90 sure.' So also fold R90 in docs/track-rules.md: old 'Adding a track takes its neighbour's drawn shape and spacing; its ends join free ends they line up with, taking their way.' new 'Adding a track takes its neighbour's drawn shape and spacing, and its ends take the way of the tracks they join.' R9's approved wording goes in as planned. Stop rule: if any Add a track test's outcome changes, stop and report. Then full agent_cargo.py test, agent_cargo.py wasm, held-saves.mjs, gates.mjs, and report.

**Call made mid-build, 12-19 15:18 (orchestrator, to t7118):** Landing stopped: the rebase onto master hit a conflict in trainworld/sim/src/track/wasm/mend_tests.rs (T-7155 landed changes there). Your review passed (trainworld/notes/T-7118-review.md, nothing to fix). Resolve the conflict keeping both sides' tests, then run node trainworld/checks/agent-tree.mjs continue t7118 (git add is refused), then agent_cargo.py test (the full suite) and agent_cargo.py check, and report Fate: left as before. Ask before changing any test's expected result.

Builds on notes/T-7118-diagnosis.md and notes/warsaw-2026-12-19.md. Read-only planner, 12-19. Neon check:
notes/T-7118-check.md (pass with three fixes, all folded in below).

**Orchestrator calls (12-19):** lines keep their saved routes after the heal (no reroute on load); no badge for
unpaired ends beside track; R9's new wording approved by Anita 12-19 ("7118: sure").

## Design round 12-19 (after Neon's build, report r-823c1ba8; this section overrides the ones below)

**Finding.** All 7 of Katia's cuts have a `Join::Loose` end at the joint (read-only probe on master's WASM,
`loose_track_ends` at each cut: n266 e234 both outer tracks; n503 e481; n585 and n679 both sides; n626 e612's -2
rail; n681 e679). The game writes `Join::Loose` in two places only: Add a track (`wasm/crossings.rs`
`segment_ops`, at the segment's end nodes) and `store_joins` (an added track's end no free rail across lines up
with). Load, copy, merge and split only carry or clear it (`decode.rs`, `world/join.rs`, `Tracks::cleared_at`). No
tool lets a player set it. Until T-6491 (12-16, first published in 0.5.0.4), Add a track left every new track loose
at both segment ends (her 11-21 call, "connections are manual"). T-6491 made it join a free end it lines up with
(R90), at laying only. Since then it is also loose when the joining try is refused (`segment_tries` falls back to
`connect = false`). So the root cause is Add a track's old rule, carried in her day-357 game from 0.5.0.3 or
earlier: an added outer track lined up with the track across and was never joined. It is not `lay_joins`' drop,
which leaves ends Auto. Not player intent: a loose end lined up with a rail across is drawn as one continuous
track, and R90 now joins exactly that case when the track is laid.

**Revised invariant.** At a node, two track ends on opposite sides, on different pieces of 2+ tracks, both with ids,
neither linked and neither with any pair there, whose rails meet within `LEAD_M` are paired, and a loose one of them
becomes Auto. This is R90's laying rule (`store_joins`' added-end step: nearest free end within `LEAD_M`, set Auto)
applied whenever rails come to meet, and once to old saves. "Neither with any pair" replaces "neither loose": the
heal never makes a merge onto a joined track (as `store_joins` never does), and an end meeting two rails takes the
nearest, one partner each.

**What changes for the worker.**
- `meet_pairs` counts loose ends, skips any end that already has a pair, pairs nearest first one to one, and returns
  the loose ends it pairs so the caller sets them Auto (`Op::Edge` at edit time; the records directly in
  `pair_met_ends`, before its `take_touch` and `derive`).
- `lay_joins`: the completion leaves loose the ends this same edit laid (in `laid.ends` or `laid.tracks`). Those are
  Add a track's fallback, whose joining try was just refused, or ends `store_joins` already tried; pairing them
  would refuse the fallback too and cost the player the segment (the `segment_tries` comment).
- I6's new check skips loose ends (it has no laid set). held-saves counts every end, loose included, after load.
- `t7118_her_warsaw_joints_heal_on_load`: all 7 cuts carry on after the heal (n626's -2 rail from e612 onto e619,
  and likewise the other six), none of those ends is loose, and every line has the same path as in the unhealed load.
- Stop rule added: any Add a track test (`addtrack_tests.rs`, `connect_tests.rs`) whose outcome changes: stop and report.

**Rule wording.** None needed. R9's approved wording ("...rails of multi-track pieces that meet there are joined...")
now holds without a loose exception. Optional fold, orchestrator's call (it is a shortening, so an ack): R90's join
clause becomes a copy of R9. Old: "Adding a track takes its neighbour's drawn shape and spacing; its ends join free
ends they line up with, taking their way." New (21 words): "Adding a track takes its neighbour's drawn shape and
spacing, and its ends take the way of the tracks they join."

VERDICT: simplest (one rule, R90's, applied at laying, when rails come to meet, and once on load)

**Differs from the task as filed (9c):** this landing covers rails that meet but have no pair (Katia's Warsaw: 7
joints, 2, 3 and 4 tracks each side). Wider-to-narrower joints whose extra tracks lost their merge (diagnosis writers
1, 2 and 4) are split off to landing 2, which needs a design round first (see "Landing 2"). No refusal or rollback is
added and no goal gets less true (T3 "trains run only on the track you can see" gets truer).

## Simplest model and invariant

**Invariant: at a node, two track ends on opposite sides, on different pieces of 2+ tracks, both with ids, neither
loose nor linked, whose rails meet (within `LEAD_M`, measured by `end_pos_m` as `unmet_joins` and I5 measure it) are
paired.** With T-6779's converse (a stored pair between 2+ pieces meets within `LEAD_M`), the pairs between
multi-track pieces are the rails that meet. One owner: `Network::meet_pairs`, the only code that finds missing pairs,
called by the last step of `lay_joins` (every track edit), by the load heal, and by I6 after every edit in tests.

Why nothing simpler works:
- Fix the one writer: the save doesn't record which edit cut n626, the code has more than one way to do it (below),
  and about 20 producers write `Op::Conns`. A per-writer patch leaves the next one.
- Derive moves from geometry at plain joints (store no pairs there): undoes T-6551. Joins must survive edits, and
  fans, hand links and narrowings don't follow geometry.
- Draw an unpaired end as a gap: map and model would agree, but she redraws by hand (the goal says no redrawing).
- Heal on load only: a cut made in a session stays until reload, and saves at the new level skip the heal.
- Badge every unpaired end (R58): badges real narrowing stubs too, and the route still doesn't exist.

## Root cause from the writers

All `Op::Conns` producers and `set_conns` callers were read or classified (search below). Removers that can leave
a rail end with an id and no pair at an equal-count joint:
1. `world/reroute.rs` `lay_joins`, last step (T-6779, 12-17, in 0.5.0.4; both her saves say `release v0.5.0.4`,
   level 100): drops every new pair between 2+ pieces still over 0.5 m apart after easing, even when that leaves both
   ends unpaired. T-6779's plan meant it for the second partner of one end (its case C). Rails apart at that moment
   (a station push reaching the joint, an end the edit didn't ease) that later come back together stay cut.
2. `addtrack.rs` passing tracks at a fresh cut: every end of the outer piece gets an id, only key matches are paired.
3. What makes both permanent: `store_joins` skips a node whose ends all have ids, so nothing ever re-pairs them.
`keep_on_track` (rebuild, route), `drop_cross_pairs` and `settle_old_joins` step 3 drop only crossing or diagonal
pairs, never one between rails that line up. Which one cut n626 isn't in the save: likely 1, not proven. The fix is
the completion step, which makes 1 and 2 harmless; 1's drop stays (it drops only pairs a track apart, which the
completion never adds back). If I6 names another writer in the suite, that writer is reported, not patched here.

## The heal rule

Once on load, for saves below a new `MET_PAIRS_LEVEL` (no new bytes): every node gets the pairs `meet_pairs` finds.
- Pairs: ends as in the invariant, not already paired. An end meeting two rails (a co-located fan-in) pairs with both.
  A pair `off_track_in` would refuse is not added, so I6 stays clean.
- Never: moves a rail (≤ `LEAD_M` is joined for I5 and T-6618, so no ramp), removes a pair, reroutes a line.
- Runs after `meet_old_joins` in `load`, so ends T-6618 eased are measured where they now lie.
- Lines keep their stored routes. The next line drawn or edited through a healed joint routes through it.

## Rule rows (track-rules.md): 0 added, 0 removed, 1 rewritten

- R9 old: "Tracks meet end to end at nodes, and trains take only the moves stored there."
- R9 new (23 words): "Tracks meet end to end at nodes, rails of multi-track pieces that meet there are joined, and trains
  take only the stored moves." Code column gains `net/conns.rs` `meet_pairs`; tests gain the two below.
Loose and linked ends are explicit "connects to nothing / by hand" settings (tracks.rs `Join`), so the row needs no
exception. Not a new row: it is R9's own "meet end to end" made true in the model.

## Changes

- **net/conns.rs** `meet_pairs(nodes)`: the missing pairs `(node, pair)`, read-only. `pair_met_ends()`: the load heal,
  `set_conns` at each node `meet_pairs` names over all nodes, then `take_touch` and `derive` as `meet_old_joins` does
  (`set_conns` only marks the node, and `rebuild_service` derives nothing, check fix 3); returns those nodes.
- **world/reroute.rs** `lay_joins`: one more batch after the drop: `Op::Conns` adding `meet_pairs` at `nodes`, the
  nodes of `t.joined`, and the end nodes of the pieces I6 checks (`t.edges`, `der.edges`, `t.spread_edges`, the set
  `EditProbe::after` gets in world/history.rs). `t.spread_edges` is needed: a station push moves rails through
  `set_station_spread`, which records `touch.spread_edges`, not `touch.edges` (check fix 2); `world/ops.rs` calls
  `lay_joins` with no nodes. Runs through `apply`, so undo covers it.
- **wasm/saves.rs** `load`: `pair_met_ends` below `save::MET_PAIRS_LEVEL`, after `meet_old_joins`.
- **save.rs**: `MET_PAIRS_LEVEL = 101` with its `assert!(LEVEL >= ...)`; **sim/save-levels/T-7118.level**.
- **invariants.rs** `EditProbe::after`: I6 notes "rails meet unjoined" at a touched node where `meet_pairs` finds any.
- **wasm/snapshot.rs**: export `unjoined_meets()` (node, a, b triples from `meet_pairs` over all nodes), read-only.
- **checks/held-saves.mjs** `compare`, `extract`: a save that loads with any unjoined meet fails (as `diagonalLeads`);
  `loadName` gains `meet_pairs|pair_met_ends`; checks/held-saves.test.mjs gets a case for the new failure.
- **Docs**: track-rules.md R9; track-and-service.md §6.2 joins paragraph: one sentence for the edit step, one for
  the load heal. A wiki page that states the joins rule changes with it (builder greps `wiki/read` for "join").

## Deletes

- Nothing. Considered: `lay_joins`' drop stays (case C); `store_joins`' "free rail within `LEAD_M`" step overlaps the
  completion for fresh ends but also covers singles, so the fold is left to the code health review.

## Readers, from a search (`conns_at(`, non-test; owner of node pairs: `Network::set_conns`)

addtrack.rs:535; compile.rs:423, 780, 1352 (`ends_paired`, R58); ends.rs:166 (`unmet_joins`), 183; loops.rs:407;
net/conns.rs:449 (`connector`), 566, 650, 654, 816, 832, 863, 958, 992, 1325 (`live_conns`, save), 1336, 1362
(`joint_slot`); save/decode.rs:647; wasm/copy.rs:331; wasm/crossovers.rs:1083-1084; wasm/flyover.rs:502;
wasm/links.rs:138; wasm/manual_crossover.rs:396-397; wasm/oneway.rs:308; wasm/rebuild.rs:32, 751; wasm/route.rs:977,
979, 1744, 1834, 1994, 2155, 2224; wasm/saves.rs:90; world/ops.rs:924; world/reroute.rs:81. All read pairs as stored;
more pairs only add moves. `Touch.joined` (owner `set_conns`): world/reroute.rs:67, 80, 583.

## What the player will see

In a game like Katia's Warsaw, after loading, the westbound rail at the joint east of Warsaw East is joined: a line
drawn or changed there can use Track 1 westbound, so "No route to this platform" goes away there. Her other six cut
tracks join the same way. Lines already running keep their routes until she changes them (Line 2 keeps its two
reversals until she edits it). New edits never leave rails that meet unjoined. Nothing new on screen.

## Not asked for

- Decided by the orchestrator 12-19 (see top): no reroute on load, no badge for unpaired ends.
- Idea (Warsaw note): name partway reversals at non-stop places in the line panel; today only stop reversals show.

## Edit time and derived state

Per edit, `meet_pairs` reads only the touched nodes' ends (at most 32 a node, pairwise): no whole-world scan, no loop
over stops or lines, no cache skipped. The load heal scans every node once, old saves only. Derived state: none.
Since the heal makes the invariant hold on load, the edit step only ever pairs rails that edit brought together (T2).

## Done command, tests, fixture

- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (moves change), then
  `node trainworld/checks/gates.mjs --change fix`. Orchestrator at landing: `held-saves.mjs` (load path) and the NYC
  figure run beside it. Budget row: Trip figures, sim. No benchmark asked (the heal runs once, old saves only).
- Fixture: copy her save to `checks/fixtures/t7118-warsaw-day-357.save` (75 KB; the t3302 and t7112 ones are 32-42 KB).
- `mend_tests.rs` `t7118_her_warsaw_joints_heal_on_load`: loaded at its level, `meet_pairs` over all nodes is empty and
  e612's -2 rail carries on at n626 onto e619 (`track_on`); loaded again with the level set to `MET_PAIRS_LEVEL`
  (heal skipped) it finds n626's pair (the report gives the count beside cuts.txt's 7; cut rails that don't meet stay
  for landing 2), and every line has the same path in both loads.
- `join_tests.rs` `t7118_an_edit_joins_rails_that_meet`: two doubles end to end laid the game's way; an edit storing
  the node's pairs without one rail's pair (as `t6726_an_unmarked_join_gets_its_ramp` does) ends with that pair back.
- `conns_tests.rs` `t4826_a_pair_decides_the_move` (check fix 1): its cut of two aligned doubles' pair goes through
  `a.run`, so the completion puts it back. Setup change, expected results unchanged (planner's call, no ask): write
  the cut with `set_conns` and `derive` (as the test's own inert-pair step does) and set the pairs back the same way
  in place of the undo; the edit path's behaviour is now `t7118_an_edit_joins_rails_that_meet`'s.
  `t6726_an_unmarked_join_gets_its_ramp` still passes (its second `Op::Conns` sets the pairs whole), but its first
  run becomes a no-op: drop that run.
- Stop rules: I6's new check firing in any suite test means a writer outside `lay_joins`: report test and writer, no
  loosening. Any existing test whose expected pairs change: stop and ask. held-saves: no route changes, no rail lost.

## Production files

- trainworld/sim/src/track/net/conns.rs#meet_pairs#pair_met_ends
- trainworld/sim/src/track/world/reroute.rs#lay_joins
- trainworld/sim/src/track/wasm/saves.rs#load
- trainworld/sim/src/track/save.rs#MET_PAIRS_LEVEL
- trainworld/sim/save-levels/T-7118.level
- trainworld/sim/src/track/invariants.rs#after
- trainworld/sim/src/track/wasm/snapshot.rs#unjoined_meets
- trainworld/checks/held-saves.mjs#compare#extract#loadName
- trainworld/checks/held-saves.test.mjs#*
- trainworld/sim/src/track/wasm/conns_tests.rs#t4826_a_pair_decides_the_move
- trainworld/sim/src/track/wasm/join_tests.rs#t6726_an_unmarked_join_gets_its_ramp
- trainworld/sim/src/track/wasm/mend_tests.rs#t7118_her_warsaw_joints_heal_on_load
- trainworld/sim/src/track/wasm/join_tests.rs#t7118_an_edit_joins_rails_that_meet
- trainworld/checks/fixtures/t7118-warsaw-day-357.save
- trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md

## Landing 2 (split off; T-7118 stays open with it)

Wider-to-narrower joints whose extra tracks have no pair (diagnosis writers 1, 2, 4: `settle_old_joins` step 3,
`store_joins`' fresh unequal cut, `connector`'s `na != nb && stored` line). Design round first: a stub a deleted
track left (links.rs pairs survivors by key, stub unpaired on purpose) and a merge lost on load look the same in a
save (an unpaired end a track away from the rail across), while R105 and R66 say extras merge into the outer track.
For `finish --left`:
- Title: Wider track meeting narrower track loses its outer joins
- Context: Landing 1 joined rails that meet. Left: at a joint where a wider piece meets a narrower one (four tracks
  onto two), the outer tracks can have no join, so lines find no route there (秋分's Taikou Dori, box 1797326185,
  1797586849, Noyaxae). Three writers leave them (notes/T-7118-diagnosis.md 1, 2, 4). Design round first: a deleted
  track's stub and a lost merge look the same in a save.
- Goal: At a joint where wider track meets narrower track, every track drawn reaching it is joined, on old saves too.

## Estimate

About 75 minutes, Gemini Neon. Similar: T-6618 (load heal at a new level plus a held-saves count, 66+5 lines) and
T-6779 (`lay_joins` step, 110+69 lines); this is both, about 150 lines with tests.

VERDICT: simplest
