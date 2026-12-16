# T-6718 plan (T-6612 folded in): a track end nobody acts on keeps its joins

**Call made mid-build, 12-16 14:30 (orchestrator, to t6718):** From the orchestrator: t6703 (T-6703) also changes wasm/rebuild.rs. You keep your part of it (edge_ops_strip) and land first; keep your rebuild.rs change to what your plan needs.

**Call made mid-build, 12-16 14:36 (orchestrator, to t6718):** Review findings (Neon): artifacts/trainworld/gemini/t6718-review.md. (1) The t6612 failure is the test: the scene is constructed, so set_edges_tracks (built_ok false) skips it; widen it the way the panel does on built track (rebuild_pieces) and keep a blueprint set_edges_tracks case on an unconstructed single if useful. (2) PLAN CHANGE, settled by the orchestrator from her rule 'adding a track should change no other track's joins': keep the stored joins; pair_window / off_track_in accept a stored equal-count fan at a junction (p.n >= 3) too, the same as at a plain joint, so widening S1 in the review's S1/D0/S2 scene keeps both joins with I6 clean and reload's drop_cross_pairs drops nothing. Do not bring the id reset back. Add the review's S1/D0/S2 scene as a test, with a reload. Then the full Rust suite (agent_cargo.py test --full), held saves if your change reaches load, and check. General rule: fix your own code and carry on; stop and ask with question.py before you change an existing test's expected result, loosen or skip a check, or change a rule.

**Call made mid-build, 12-16 14:41 (orchestrator, answering t6718's question 1):** Keep L running; don't change the line expectation. The rule, general and not a special case: widening changes only what it adds. Each existing track keeps its direction (and its joins), on the panel edit, on Add a track, and after Construct; only the new track takes the default direction. So a two-way single widened to two tracks stays two-way on its own track. This follows her 'adding a track should change no other track's joins'; T-6491 later makes the added track connect by itself. Put it in Tracks::widened (one place), test the panel case and the Add a track + Construct case, then carry on to the full suite. Question: "Built rebuild_pieces succeeds, keeps ids, joins, rail positions and passes I6, but runs(&a,l) fails at addtrack_tests.rs:118. Tracks::widened sets the old two-way single to default one-way, and the new track has no join. Add a track holds both ways only until Construct. To keep L running on the built panel edit, may I preserve the original two-way direction on a widened single whose fan leaves no path on the new track? Or keep the panel direction rule and change the line expectation? I prefer preserving the two-way direction but need your call on scope and the exact rule, including after Const"

**Call made mid-build, 12-16 14:42 (orchestrator, answering t6718's question 2):** Keep the drawing rule (route.rs's Auto split is not this task's). Use the stored three-port fixture with both S1 joins restored, then widen and reload: it tests what the review found, that a stored equal-count fan at a junction is accepted and kept. Note in notes/T-6718.md that drawing alone doesn't reach that state today. Carry on to the full suite. Question: "The S1/D0/S2 drawing sequence deliberately removes one S1 join before widening in wasm/route.rs:2093 (T-3344/T-3609/T-5172 splits an Auto single when a second single leaves the double). I propose keeping that drawing rule intact and using a stored three-port fixture with both original S1 joins restored before widening to test the legal stored fan and reload. Or do you want the drawing rule changed? I prefer the fixture to avoid changing split behaviour."

**Call made mid-build, 12-16 14:43 (orchestrator, answering t6718's question 3):** OK to both. New track direction: each tool keeps its default on 2+ tracks; beside a single, default_way in both tools. Update only the expectations this call directly supersedes (t4024 Broken -> running, t4520, t5441, the double_tests one-way widening, and any others whose only change is the existing track keeping its way), each listed old -> new in your report with one line why. Anything else that changes: ask. Question: "Direction scope and tests: Add a track currently gives the new track the opposite of its neighbour on 2+ tracks (A B A B), while panel Tracks::widened uses default_way. I propose retaining each tool default on 2+ and using default_way for every new track beside a single in both. OK? May I update only directly superseded expectations in t4024_single_with_a_line_both_ways (Broken to running), t4520_built_single_keeps_running_until_construct and t5441 (no temporary hold, original two-way after Construct, price still checked), double_tests plain one-way widening (old way retained), and equivalent "

**Call made mid-build, 12-16 14:44 (orchestrator, answering t6718's question 4):** Yes: one shared helper for Tracks::widened and add_tracks_on, no duplicate. T-6702 has landed, so those files are free; t6703 also changes rebuild.rs (windows), so stay in widen there. Touch addtrack.rs, tracks.rs, rebuild.rs::widen and the two test files as you list, and name them in your report as outside the launch list. Question: "Your direction update overlaps t6702 files. Add a track builds its records separately in addtrack.rs::add_tracks_on. To keep one rule I plan to share a helper between Tracks::widened and add_tracks_on that copies old records with the actual single way from net.slot_way and bundle ways as laid. It touches addtrack.rs, tracks.rs, rebuild.rs::widen, capacity/tests.rs and derived_tests.rs (signature and test setup). OK to touch those in this tree? Alternative: keep addtrack.rs alone and duplicate the single resolution at panel and bar."

**Call made mid-build, 12-16 15:00 (orchestrator, answering t6718's question 5):** From the orchestrator: Yes, all four, as direct consequences of the 14:41 call (each existing track keeps its way). For t4520, t4628 and double_tests::the_stretch_ends: assert NothingToConstruct on the built re-lay and that the line runs before and after. For built_single_track_rebuilds_as_double_for_its_full_price: keep the full-price assert, and assert the SingleTrack margins after widening equal the count before (widening adds no margin), with a one-line comment that the margin stays while the original two-way track is still shared. List all four old -> new in your report with one line why, and in notes/T-6718.md say that widening a two-way single no longer removes its single-track waits until its tracks are set one-way. No routing or capacity change. Then the full suite. Question: "Module tests: 385 pass, 4 fail. t4520, t4628 and double_tests::the_stretch_ends... get NothingToConstruct after setting the line again because the old two-way track allows turnback without crossovers. built_single_track_rebuilds_as_double_for_its_full_price expects zero SingleTrack margins but gets 3 (old bidirectional tracks still shared). May I assert NothingToConstruct for these built re-lays, check running before and after, assert the same count of shared margins as before instead of 0, and document that the margin stays where the original track is still shared? I prefer this to changing r"

**Call made mid-build, 12-16 15:12 (orchestrator, answering t6718's question 6):** From the orchestrator: Don't pin the 3. Lines newly running past each station to turn back on the stubs is a routing change this task causes, and the settled rule is that widening changes only what it adds (other tracks and the lines on them stay as they were). So the test's expectation of no new turnbacks stands. Find why the paths move: if it is loops::on_loop (or its caller) no longer recognising the loop because the widened stub now has two tracks, and the fix is reading the stub's track the same way as before (one place, no new special case), fix it here, since this task made the stub wider. If the cause is bigger than that, stop: report Code written with this one test failing and your diagnosis (which function, what it reads, why widening changes it), and I'll settle it. Either way, don't change routing or loop rules beyond restoring today's paths. Question: "Full-price test instrumented: SingleTrack count before is 1 with both runs on pieces 1,4,2. After widening all three singles (including both stubs beyond the two station loops), paths change: lines turn around past each station on pieces 0 and 3, both new SingleTrack sections each used by just one run, and the middle still shared by both runs with identical occupancy. Likely loops::on_loop no longer sees a single next to either loop. May I pin 1 shared section plus the 2 turnbacks (3 total), preserving the pricing and line checks? Or address loop recognition separately? I recommend flagging ch"

**Call made mid-build, 12-16 15:18 (orchestrator, to t6718):** From the orchestrator: the watch counts 3 runs of built_single_track_rebuilds_as_double_for_its_full_price without a pass. Stop rerunning it. Read the code instead: follow how loops::on_loop (and whatever chooses where a line turns back) reads the stub piece before and after widening, and name the line that changes its answer. If that gives a one-place fix, make it and run the test once. If not, or if that one run still fails, stop and report Code written with the diagnosis (function, what it reads, why widening changes it) and the test still failing.

**Call made mid-build, 12-16 15:25 (orchestrator, to t6718):** Design settled by the orchestrator (Opus design round): trainworld/notes/T-6718-design-stubs.md, read it first. Invariant: loop and stub-turn recognition read the tracks a line can use (each track with a pair at one of its ends at least), never a piece's track count or slot 0; a track added loose changes nothing until it is joined. Add one helper, Network::line_slots(e, built), beside built_tracks, and switch the call sites the note lists (stubturn.rs stub_part, stub_links, stub_at, stub_walk counts, stubs_use_single; pair_walk.rs; loops.rs on_loop, passing_loop_end, loop_joint). Crossovers and turnless stay on the real piece count. No rule rows change; add the new functions to R27's code column. built_single_track_rebuilds_as_double_for_its_full_price keeps its expectation (1 shared section, today's paths). Stop and ask if the new track turns out joined at a loop end. Then the full Rust suite (agent_cargo.py test --full), the held saves (node trainworld/checks/held-saves.mjs), gates, and report. General rule: fix your own code and carry on; ask before changing another test's expected result, loosening a check or changing a rule.

**Call made mid-build, 12-16 15:27 (orchestrator, answering t6718's question 1):** From the orchestrator: Confirmed, all of it: the inline array behind an ExactSizeIterator with no heap use; stored pairs from conns_at first and has_track_partner for Auto ends with no id; a single candidate taken as today without a lookup (so every one-track piece answers as now); a built track paired to a blueprint neighbour counts, as the note says; stubturn.rs:212's shunt-only count stays outside the listed calls. Name that last one in your report with one line on why it doesn't need line_slots. Question: "Design read at f05f12485. No SmallVec dependency in this crate. May I implement line_slots as an inline [usize; MAX_TRACKS] returned as impl ExactSizeIterator<Item=usize> (len and next) with no heap allocation, use stored pairs from conns_at for cheap common case and has_track_partner for Auto ends with no id, and skip pair lookup when only one candidate (same fallback)? linked_ends alone omits Auto and allocates per slot. I would count a qualifying built track with a pair even to a blueprint neighbour as written, and leave the shunt-only count at stubturn:212 outside the listed calls. Confirm"

Written 12-16 against master cd2ebd4a0, read only; nothing built or run. Paths are under `trainworld/sim/src/track/`
unless they start with `trainworld/`. Sources: T-6685's L1 note (`.tw-trees/t6685/trainworld/notes/T-6685.md`, reruns
5-6), artifacts/trainworld/claude-reviews/t6551-code.md finding 4, notes/T-6551-check.md item 18, notes/T-6150-plan.md
(her 12-11 words), notes/T-6491-plan.md, docs/track-rules.md R13 and R66.

## One model for both
- **Invariant: a join is made only between track ends an act names (the end a track is drawn from or to, and the new
  track's own end); a track end no act names keeps exactly the joins it had.**
- **T-6612 breaks it.** Widening a single to two tracks clears the old track's end ids, and `store_joins` pairs the
  joint again rank to rank, so the old track loses (or swaps) its join to the double across. Three writers do this:
  Add a track (`wasm/crossings.rs` `segment_ops`, `clear_end`), the panel (`wasm/rebuild.rs` `edge_ops_strip`), and
  the station tool's passing loop (`loops.rs` `loop_tracks`, `extend_tracks`, and `loop_link_ops`' `re_pair`).
- **Why they clear** (notes/T-6551-check.md item 18): I6 and `off_track_in` demand one to one between two pieces of
  the same count, so a single's fan kept after it became a double was a "break". That count rule is the real fault:
  at a plain joint (two pieces, end to end) a fan is valid at any counts, as it already is when the counts differ.
- **T-6718 is this invariant working, not a fault.** Drawing a triple onto a placed single's end names the single's
  end for all three new tracks, so all three fan onto it. Drawing a single onto a placed triple's end names one track
  end (the click), so the single joins that one and the other two stay free. `store_joins`' window for a new double on
  a placed quad is the same thing ("leave extra placed rails alone").
- **Why "same joins in either order" can't hold.** Merging the triple's other two placed tracks into the new single
  gives tracks nobody acted on a join. Under her T-6612 rule ("adding a track changes no other track's joins") that
  merge could never be undone by a later track, so it would break:
  - T-6183's second piece off the same end (`t6183_fewer_tracks_carry_on_off_a_quad_end_past_a_station` asserts the
    second double carries on quad slots 2 and 3);
  - T-6491's gloomilktea case (Add a track joins the free tracks a double drawn off six left);
  - her 12-11 words on drawing off a wider piece: "draws from the two closest tracks to wherever you click ... id like
    to keep it this way".
  Making the other order match instead (a wider piece drawn onto a single joins one track) leaves its other tracks
  dead, so lines on them can't run. Precedence agrees: the click (1) and placed ends staying as they were (2) outrank
  reach (3). A line whose clicked track runs the wrong way gets a crossover from the router (D1), or shows broken with
  automatic crossovers off.
- **Why nothing simpler works:** keeping the clears and repairing the joins afterwards is what fails now; a rule that
  merges placed extras breaks the three cases above. Storing nothing new: the joins are already stored once.

## Track rules
- **R66 changed** (states both drawing directions, and "track end" as T-6197 made it): old "Fewer tracks drawn off a
  station end continue one to one around the clicked track, the rest ending, without a split or refusal." New:
  "Fewer tracks drawn off a track end continue one to one around the clicked track, leaving the rest free, with no
  split or refusal; more fan onto every track there." (30 words.) Code adds `net/conns.rs` `bundle_widen`; Check adds
  `wasm/conns_tests.rs` `t4993_tracks_drawn_off_a_doubles_end`.
- **R13 text unchanged** (it already says joins "survive track additions"; this makes the code match). Code drops
  `non_meeting_multi_joins`; Check adds the new `t6612` test.
- Added 0, removed 0: 106 rows before and after.

## Landings
**L1, T-6612 (with T-6718 closed by it): "Adding a track beside a single keeps every other join"**, about 60 min, Astra.
1. **net/conns.rs `pair_window`:** two pieces of the same count at a plain joint (`p.n == 2`) are judged as a fan
   (`branch` false, `same_count` kept for the ranks). At junctions (3+ ports) same count stays one to one. For Auto
   (nothing stored) this gives the same rank-to-rank answer as now; only `off_track_in` (I6, `keep_on_track`,
   `drop_cross_pairs`) changes, and it now accepts a fan at equal counts.
2. **net/conns.rs `non_meeting_multi_joins`: deleted.** With fans valid at every plain joint, all it still caught was
   a fan's merge drawn as a lead between two 2+ pieces, which is exactly the kept single fan (her rule keeps it). No
   edit can make a new one: new rails meet what they join, and placed extras get no merges. Its I6 call goes.
3. **wasm/crossings.rs `segment_ops`:** `clear_end` and the loop clearing the old single's ids go. The new track's ends
   are as today (loose at the stretch's ends; `store_joins` gives ids and joins only a free rail it lines up with).
4. **wasm/rebuild.rs `edge_ops_strip`:** the `old_n == 1` clear goes. `keep_rebuild_conns` already skips ends that
   keep ids; the new track's ends go to `store_joins` like Add a track's.
5. **Docs:** track-rules.md R66 and R13 as above. track-and-service.md: the plain-joint paragraph ("a fan at a plain
   joint at any counts"; drop the `non_meeting_multi_joins` clause; "A new narrower piece takes only the matching
   tracks of a placed wider piece" stays). docs/test-scenes.md line 46: say it is R66's rule. DECISIONS.md (Track):
   T-6718 closed as designed, with the three cases; equal-count fans valid at a plain joint, replacing T-6551 check
   item 18. No changelog for T-6718.
- **Stop rules:** `t6551_panel_track_count_changes`' 1->2 tail (comment says "1->2 clears the single's old ends") may
  change only in its comment; if its pair count or `off_track_pairs` assert fails, stop and report. Any t6111, t6146,
  t6150 or t6183 test changing result: stop. The new test's old single moving (`assert_rails_kept`): stop. Held saves
  changing anywhere but a same-count plain joint holding a fan: stop.

**L2 (to file, after T-6617): "A passing loop on a single keeps the single's joins"**, about 40 min.
- loops.rs `loop_tracks`, `extend_tracks`: keep the old track's ids. `loop_link_ops`: `re_pair` goes, and a new track
  joins only a free rail it lines up with (as `store_joins`), never copying the old track's pairs (that would make a
  diagonal beside a kept fan). Read again after T-6617 lands: it is changing `with_loops` and wasm/stations.rs.

## Readers (grep on cd2ebd4a0; tests named where an assert changes)
```
pair_window          net/conns.rs:253 (owner)  :335 beside_through (p.n < 3 returns first: unaffected)  :343 off_track
                     (Auto: same answer)  :414 off_track_in (changes)  :706 :752 store_joins (counts differ / single: unaffected)
off_track_in         net/conns.rs:405 (owner)  :505 off_track_pairs <- invariants.rs:540 (I6), net/conns.rs:786 drop_cross_pairs
                     <- wasm/saves.rs:215 (load), wasm/copy.rs:167 (paste);  :529 keep_on_track <- wasm/rebuild.rs:762, wasm/route.rs:1930
non_meeting_multi_joins  net/conns.rs:563 (owner, deleted)  invariants.rs:548;  tests conns_tests.rs:1320 1746 1780 1802 1821
                     1928 1983 1984 2017 (assert becomes off_track_pairs(..).is_empty());  mend_tests.rs:1459 1710 1898 2290
                     (ignored real-save tests: drop the term from the allowed-drop set; 2290 becomes off_track_pairs)
co_located_fan_in    net/conns.rs:553 (owner)  :601 (goes with the above)  :858 settle_old_joins (stays, now its only caller)
old single's ids     wasm/crossings.rs:224-240 clear_end (owner, goes)  wasm/rebuild.rs:791-794 (goes)  wasm/rebuild.rs:662
                     keep_rebuild_conns (skips kept ids)  net/conns.rs:620 store_joins (ids the new track)
                     loops.rs:333-336 :443-444, :394 re_pair, wasm/stations.rs:924 :1770 (L2)  tracks.rs:606 single_at (2+ -> 1, untouched)
```

## Deletes
- `Network::non_meeting_multi_joins` and its I6 note in invariants.rs `after`.
- `segment_ops`' `clear_end` and the id reset; `edge_ops_strip`'s `old_n == 1` reset and its comment.
- L2: `loop_tracks`' and `extend_tracks`' id resets and their T-6551 comments, `loop_link_ops`' `re_pair`.

## What the player will see
Adding a track beside a single track that meets a double (the bar's Add a track, or the panel's track count) leaves
the old track joined as it was, so the lines through that joint keep running on the same tracks. The new track ends
unjoined there unless a free track across lines up with it; it can be joined by drawing, as today. Drawing order is
unchanged: a single drawn onto the end of a wider piece joins the track clicked and leaves the others free for later
track; a wider piece drawn onto a single fans onto it. No new player text. Changelog (track, `--fix`): "Adding a
track beside a single track no longer changes where that single track connects".

## Not asked for
- Should a narrower piece drawn onto the end of a wider one also merge that piece's other tracks into it, so lines on
  them reach it without a crossover? Those tracks could then never be continued or joined by an added track.
- Making a double single in the panel joins the kept track to both tracks of a double across (T-6551's call). By your
  rule, should the kept track keep only the join it had?

## Fits with other plans
- **T-6491** (Add a track connects) conflicts in two places: its change 3 keeps `clear_end` for a single made double,
  and its change 6 lets an added track take a merged end's join (`keep_on_track` dropping the old merge). Both would
  undo T-6612. Land this first, then revise T-6491 to: the old single keeps its ids, and an added track joins only an
  end with no join. Its gloomilktea test still holds (those tracks are free).
- **T-6483** (R57, R66, R69 fold) rewrites R66: start from the wording above.

## Edit time and derived state
Edit time: no new scan, no cache skipped; one node's ports per call as now, and I6 loses a per-node pass. Derived state:
none. Joins stay stored once; this deletes the step that re-derived them after a widen.

## Production files
```
trainworld/sim/src/track/net/conns.rs#pair_window#non_meeting_multi_joins#co_located_fan_in
trainworld/sim/src/track/invariants.rs#after
trainworld/sim/src/track/wasm/crossings.rs#segment_ops
trainworld/sim/src/track/wasm/rebuild.rs#edge_ops_strip
trainworld/docs/track-rules.md  trainworld/docs/track-and-service.md  trainworld/docs/test-scenes.md  trainworld/DECISIONS.md
L2: trainworld/sim/src/track/loops.rs#loop_tracks#extend_tracks#loop_link_ops
```
Tests: wasm/addtrack_tests.rs (new), wasm/conns_tests.rs and wasm/mend_tests.rs (the asserts listed above).

## Tests and done command
- **New, must fail on master:** addtrack_tests.rs `t6612_add_track_beside_a_single_keeps_its_joins`, from
  `scenes::single_off_double(None)` (the double was drawn on from the single, so the single joins both its tracks).
  Add a track on the single's stretch, then (fresh scene) the panel's 1 -> 2 on that piece. Each: the old track's
  pairs at `joint` are the same ids as before; the new track's end there has an id and no pair; `off_track_pairs`
  empty; `assert_rails_kept` (offset_tests.rs:1275) on every placed rail; line L runs on the same path.
- Filters: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6612 conns_tests addtrack_tests t6551 t6150
  t6183 invariants_tests`, then `agent_cargo.py test --full` (the load drop can move routes: "Trip figures, sim").
- **Held saves must run:** `node trainworld/checks/held-saves.mjs`, after T-6603 lands. `drop_cross_pairs` on load now
  keeps a fan at a same-count plain joint instead of dropping its merge. Only lines through such a joint may change,
  each pinned with that reason.
- `node trainworld/checks/gates.mjs --change fix`. No game run (no app change), no benchmarks.

## Estimate
L1 about 60 min, Astra: about +60/-50 lines plus 13 assert edits. Similar: T-6667 (delete, +21/-12) 17 min Astra;
T-6583 (+87/-27, reruns) 40 min Astra; plus the held-saves run and the full suite. L2 about 40 min after a short re-read.

## Overlap
L1 touches none of T-6603's, T-6617's or T-6610's files; run its held-saves check after T-6603 lands. L2 waits for T-6617.

VERDICT: simplest. It deletes the clears and one I6 check and widens one count test. T-6718 needs no code; its goal
is the one thing that conflicts with her T-6612 rule and her 12-11 words.
