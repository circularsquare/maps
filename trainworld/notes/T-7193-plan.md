# T-7193 plan: where both stop, the slower line takes the passing track

**Track lead's call, 12-30 evening: a line that is broken doesn't count when lines are sorted at passing tracks, as built. It can land.** It runs no trains, so nothing has to keep apart from it. In the New York saves of day 489 and 506, C and A shared the passing track while AX is broken;
now C goes in and the two lines that run are apart, each with one train fewer for the same trains per hour. The 20 "newly shared" pairs are all C with AX, so the count for lines that run is 0 (mark: at most 1).
Run on the tree's WASM of 16:45 (`artifacts/trainworld/scratch/track-lead/t7193/restart.mjs`, bit 8): a double with an express, a middle and a local line. Express's track deleted: the middle one goes in. Track laid again: it goes back out at Construct, the express inside alone.

**Call made mid-build, 12-30 18:27 (orchestrator, on the close check's finding):** Deleting, shortening, rerouting or breaking a line sorts the lines left at its passing stations in the same edit, as built. R117's words, which Anita approved, hold at all times and name no exception for deleting; without the sort the same lines would move at the next edit there, for no reason the player sees. Undo puts them all back. On the typical save 2 of 50 deletions moved others, two lines each.

**Track lead's call, 12-30 07:00: the lists of the last round (`n2` in `scratch/t7193-krakow/fleet`) are good enough to land.** Run again by me against s104: "other ends here" 3, newly shared 1 (Medina), over 1% fewer trains only the accepted 42, 62, 63 and sandbox 18, Krakow's lines 1 and 2 as on s104, 8,318.4 -> 8,318.1 trains an hour in all.
They are from before the change of 06:51 (`change2.py`: several inner platforms, and slower lines go back in where the fastest stays out). So the same three lists once more on the final code; it lands without me where they are no worse: at most 3, at most 1, no other line over 1% fewer.
**R117, waits for her yes:** "At a station with passing tracks, lines stopping there with no platform picked use them, and the fastest of several keeps apart, even if that moves a line drawn earlier." It says both cases, has no "except", and passes the row check. The game's rule stays as built.

**Call made mid-build, 12-30 03:25 (orchestrator, to t7193):** One more small mend, decided by the track lead on the saves: trainworld/notes/T-7193-plan.md in the main folder, section 'The landing round on stack105' (wins over what is below it). The rule: a line goes in to the inner track only when every slower line there can leave it; lines that end there count as slower. In outer_plat_ops: before an inward aim at a way, look at its users that aren't fastest and stop there; if one stands on inner, or has inner in its platform list, and can't be moved, nobody gets an inward aim at that way. 'Can be moved' is one function for this and move_stops (Auto, no list, no waypoint on that track). The two tests it names: a Terminal with passing tracks with two lines ending on the inner pair, both platforms in their list, and a through line on the outer track: nothing moves; the same with one Auto slower line on the inner track: both swap. Palos de la Frontera stays as it is. Update docs/track-and-service.md if it says when a line goes in; R117's words stay. Then check, the t7193, overtake, passloop, oneleg and impact filters, gates. The save lists are the landing agent's.

## The landing round on stack105 (track lead, 12-30; wins over the marks below)

**Hold the landing for one small mend. Both missed marks were my counters' fault, but looking into them turned up a real fault they don't show.**

- **The fault: a fast line goes in to a track that isn't free.** At Krakow Glowny (Poland, day 15922) lines 1 and 2 stood on the outer tracks, apart from the lines that end there. They moved in, onto the platforms where eight lines turn round. Those eight can't
  leave: their platforms are a Terminal's list, and `move_stops` moves only Auto stops without one. So lines 1 and 2 lost 3.5% and 3.3% of their trains. My count (`e279.py`) skips lines at their last station, so it said nothing. With them in
  (`e304.py`): 29 pairs at 10 stations, on 4 of 37 saves, that stood apart before. At 7 of the 10 a line went in like this: Krakow Glowny, Warszawa Glowna, Riyadh, Medina,
  Southeast Las Tablas, South Los Molinos, San Fermin (26 pairs). At the other 3 a slower line went out to the passing track, where a line ends: T1A (42) at stations 1253 and 1290, line 17 at Gifu. That is right: both belong there.
- **The rule:** a line goes in to the inner track only when every slower line there can leave it. Lines that end there count as slower, as they already do in `rank`.
- **The change, in `outer_plat_ops`:** before a line gets its inward aim at a way, look at the users that aren't `fastest` and stop there. If one stands on `inner`, or has `inner` in its platform list, and can't be moved, nobody gets an inward aim at that way. `slower`
  then finds the outer track taken and gets none either, which `outside` gives already. "Can be moved" is what `move_stops` asks today (Auto, no list, no waypoint on that track): one function for both, no second copy.
- **Tests:** a Terminal with passing tracks, two lines ending on the inner pair with both platforms in their list, a through-running line stopping on the outer track: nothing moves. The same with one Auto line of the slower kind on the inner track instead: both swap, as today.
- **Not covered, and fine:** the slower line may be free to leave, but the search finds no way to the outer track. Palos de la Frontera is one: there Line 2 would have to run 10 to 22 km further. The faster line stays in and shares. That
  is the 2 joined pairs. Neither line loses trains there (2.19 and 2.99 an hour, before and after). No third round for it.

**The other mark was wrong: 187 shared ways aren't 187 faults.** `e281` doesn't see lines that run through without stopping. With them counted on both runs (`e300.mjs`, 261 shared ways on the saves it reached): 239 are right, since a third line runs through and every
stopping line belongs on the passing track; 21 would send a line another way (over 100 m longer or shorter); 1 is Palos. na-883's rise from 20 to 28 is the same: Mexico (156) runs through Zona CAPU and its neighbours, so Guadalajara joins America on the passing track.

**Marks for the next round:** `e304.py <new tag> <old tag>`: "other ends here" only the 3 that went out, T1A twice and line 17 at Gifu. `e279.py`: joined at most the 2 at Palos. Krakow's lines 1 and 2 back at 4.02 and 3.20 trains an hour. `e281` is dropped.

**Two more, looked at 12-31 by the track lead, no fault** (`scratch/track-lead/t7193-31/`; saves the comparison left out). Korea line 51 (9.92 to 9.70 an hour) does change platform, at Yangjiro only: the KTX line 130 has fewer stops per km, so it takes the inner tracks and 51 goes to the outer ones with 44, 50 and 52. That is R117 as worded; 51 keeps the same pieces of track and crosses nothing. The five lines there go from 25.4 to 25.8 trains an hour together. Its price: 0.75 trains an hour have the inner tracks, 25 the outer. game-day-324 line 150 (2.27 to 2.24 from this change) keeps every platform and waits about 110 s more a round trip, for lines 29, 100, 148 and 149, which run more trains.

**Lines over 1% fewer trains:** 42 (-2.5%), 62 (-1.1%), 63 (-3.4%) and sandbox 18 (-2.2%) are accepted: over the 37 saves the trains an hour come out the same (10,162.8 to 10,162.2). 1 and 2 are the fault above. Any other line over 1% after the mend comes to me.

**Call made mid-build, 12-29 20:31 (orchestrator, answering t7193's question 1):** Go on as you recommend: the focused tests, compile check and gates now, no rebase. Leave both edit-work counts and the full Rust run for the landing and list them under Left. In place of the counts, say by reading what an edit now does more or less than before on a big network. Question: "T-7193 WASM built but edit-work typical exited before counting because master app advanced. The suggested agent-tree rebase commits dirty work, forbidden here. Should I continue with the focused test and check now, leaving both counts for after orchestrator rebase, or stop for rebase now? I recommend continuing to the code-written checkpoint to get a reviewable test."

**Call made mid-build, 12-29 21:03 (orchestrator, answering t7193's question 2):** Do as you recommend: the compile check, then report Code written. Put the focused test's exact command under Left; I run it with first place in the queue while the review reads the diff. Question: "The focused t7193_slower_line_takes_the_passing_track test timed out after 1800 seconds waiting for 2 cores, no build or test. Gates green. Should I retry the same filtered command or do the unclaimed agent_cargo.py check and report Code written for review now? I recommend the latter given the queue."

**Call made mid-build, 12-29 21:13 (orchestrator, to t7193):** Review: trainworld/notes/T-7193-review.md in the main copy (Opus, FIX 5). All five are yours, and each gets the test the review names under "Tests": 1. On opening, the sort runs after light_old_ends, so a Terminal's platforms never move; then see whether only_tracks_differ still needs its implicit-return branch. 2. A stop that can't get its platform drops out, the rest are kept. A failed search isn't repeated for the same route on every edit and preview. 3. Lines are counted both ways, with one scan for all touched stations. 4. A way where every line ends isn't sorted. 5. Only built track or stations that changed, and running lines whose stops or route changed, start a sort: never a rename, recolor or blueprint edit (R33, R32). Also from its Tests list: a line fastest at one station and slower at the next, three speeds with the 10% band just inside and outside, a stop with a platform list, a preview against its edit (R36). T-8334 lands before this: Op::Outer goes in the rebase, that is the landing's. LOCALS_OUT_LEVEL is computed from the level files if that's one line; otherwise name it in the report as the landing's to raise. Count the work per edit by reading: one edit on a trunk of 500 lines with ten passing stations, before and after; no square growth in through_places. No expected result of an existing test changes beyond what the plan names; if one would, stop and say which. Then the focused tests, compile check, gates. The full run, edit-work, the lines moved on the held saves and the riders' shift are the landing's, listed under Left. Settled with the session that designed the rule: a way where some lines end and others carry on is still sorted; setting or clearing a stop's platform counts as a change to that line's stops and starts a sort; deleting a line does not start one (two slower lines may then share the passing track until the next real edit there: name that leftover in notes/T-7193.md, no code for it).

**Call made mid-build, 12-29 21:15 (orchestrator, answering t7193's question 1):** No memo: leave out beforehand the targets a waypoint on that stop's track rules out, and let other misses be tried again, at most one search per moving line and round. Nothing kept between edits. If your reading shows a common network where another miss repeats on every edit, name it in the report with its cost. Load: yes, no forward sorts while a save loads, only the one load step after light_old_ends; check that a save opened, saved and opened again gives the same platforms. Question: "T-7193 review 2 requires no repeat of a failed platform search on the same route. I propose a transient per-line memo of missed platform targets against the resulting line route, cleared for built track/station changes, checking current route and aims on reuse, no save bytes. Is this acceptable or prefer only filtering incompatible waypoint targets up front and retrying other misses? Also propose suppressing forward edit sorts during load (load_lines present) since lay_old_passing otherwise runs before light_old_ends, keeping just the load step."

**Call made mid-build, 12-29 21:24 (orchestrator, answering t7193's question 2):** Leave full Rust, WASM and held-saves with landing. Run only the focused tests, compile check and gates. The earlier focused run at the front of the queue was mine; I stopped it while it was still compiling because you had begun changing the tree, so it has no result and nothing counts as passed. If your focused tests don't get cores within ten minutes, report Code written and put under Left: the exact test commands not run, plus held-saves with the check that a save opened, saved and opened again gives the same platforms. A second Opus review follows either way. Question: "The resumed brief assigns full Rust to landing, though the generated closing lines name full Rust and held-saves now. Should I run WASM and held-saves after the focused tests, or leave that with the other landing checks? I would leave both with landing since the last focused test timed out after 30 minutes queued and this one has 15 cores worth of requests ahead. Did the prior focused test run with priority and if so what result?"

**Call made mid-build, 12-29 21:57 (orchestrator, to t7193):** Diagnosis: trainworld/notes/T-7193-diagnosis.md in the main copy (Opus). All three failures are the tests' scenes; the code is right and stays as it is. 1 and 2: the lines were still blueprint (their crossovers), and the rule moves built lines only. Construct after the express, as listed there, with: if !a.w.net.line_constructed(l) { assert_eq!(a.construct_all(), 0) }. Not after the local at passloop_tests.rs:87, since Construct clears undo; assert line_constructed(local) there instead. 3: every station of passing_scene is named "S", so the line has one stop. Distinct names, and construct at the places listed. The other subcases have never run: a failure in one of them is news, so stop at it, write what it shows, and don't change an expectation to make it pass. Correct the wording in the note and the docs: a new line that needs its own crossovers moves the earlier line when it is constructed, not when drawn, and Ctrl+Z doesn't take that back; "in the same edit, and Ctrl+Z puts it back" holds for a line that runs as soon as it's drawn. Not now: replacing passing_stations_touched by the edit's own lists. Name it as a proposed task. Then the three focused tests, compile check, gates. Everything else under Left as before.

**Call made mid-build, 12-29 22:10 (orchestrator, answering t7193's question 1):** Yes, let this run finish: these are the three tests your session is about, so the ten minute rule doesn't stop them. Put all three filters in one run, so you queue once. While it waits, finish the note. If no cores by 23:00, report with the runs under Left. The full Rust run, WASM, held saves and counts stay with the landing. Question: "T-7193 first individual rerun is queued 8 minutes, 11 cores of older claims. Should the ten minute cutoff from the previous session apply to these new runs? I recommend letting this one finish and continuing individually while time allows, with full Rust, WASM, held-saves and counts still left to landing."

**Call made mid-build, 12-29 22:35 (orchestrator, to t7193):** Read trainworld/notes/T-7193-review-2.md (Opus) whole. The test at passloop_tests.rs:210 is right, the code is wrong; three fixes, in its order: 1. CarryLine keeps its lines out of touch.backs as well as route_lines (world/ops.rs:778, :814): a renamed route is never a changed one. 2. The station half of the trigger: only pieces and nodes noted before the forced cuts, and a station comparison of built, one, and each laid platform's track key and face. Buying park and ride never sorts. 3. Use the edit's own lists for lines (your own idea, and the cleaner one): route_lines + backs + newly running lines; the RestoreLine arm and the tracks helper go. Changing a line to Fast trains then sorts it. The rule for docs/track-and-service.md: a running line is sorted when a built line's stops, platform choices, route or train type change, when a line starts running, or when built track or platforms at the station change. Planning never sorts. Tests: the ones it names under fixes 2 and 3, and the two-way line in a_renamed_line_is_not_rerouted; existing expectations stay. Then all t7193 cases in one run. No cores within ten minutes: Code written, with the commands under Left.

**Call made mid-build, 12-29 23:01 (orchestrator, to t7193):** Third Opus review: trainworld/notes/T-7193-review-3.md. The game code passes, all three fixes are in. Left: 1. One test is probably wrong: wasm/passloop_tests.rs:227-231 compares a line's whole data from the preview with the data after the real edit. The real edit recalculates trains per hour, a light preview runs no timetables. Compare only the stops, the route and the return path. (Approved: it still checks that the preview shows the real platforms.) 2. notes/T-7193.md: after an express is deleted, two lines within 10% on stops per km stay on the passing track until the player picks a platform or one becomes clearly faster, not "until another edit". A task is filed for it, change no code. 3. Your three Rust commands, with --min 2 and up to 40 minutes of waiting for cores, since nothing here has run since the last fixes: t7193 first, then a_renumbered_line_is_not_rerouted. The full run is the landing's. If a test fails on its setup, fix it; if an expected result looks wrong, stop and report.

**Call made mid-build, 12-30 01:10 (orchestrator, to t7193):** The landing's full Rust run (GitHub 52691036566, tree stack100: yours on today's master) has one failure: t4796_four_track_aabb_anchor_becomes_six_tracks, sim/src/track/overtake/tests.rs:673. A player adds passing tracks at a four-track station and presses Construct; the edit's answer should report that the local's stop moved (Impact::StopMoved), and edit_impact() is empty now. The assertions before it hold, those after it never ran. The expected answer is Anita's word (2026-12-05: reported, not asked first), so the test stays as it is. First bring your tree onto master (git merge or rebase as agent-tree.mjs does it). Find the cause by reading: does the sorting move the stop before the impact is taken, does the impact compare after the sorting on both sides, or does the local now rightly not move. Write that in ten lines in notes/T-7193.md, then mend it at the place where impact reads the stops, so that every edit that moves a stop by sorting reports it, not this one test. If the local rightly keeps its stop now, stop and report with the platforms before and after: that is a question for the track lead. Then the whole overtake and impact tests by filter, and agent_cargo.py check. Trains an hour on two lines of player-big are looked at apart from this, don't touch them.

**Call made mid-build, 12-30 01:40 (orchestrator, to t7193):** The track lead has answered both points, in trainworld/notes/T-7193-plan.md in the main folder (a5f1f6b6a); read these two sections again, they win over step 4: 'Which moves count as a change of track' and 'A move has to hold'. (1) t4796 stays as it is. only_tracks_differ compares the way, not the pieces, for all three uses: both runs pass the same stations in the same order and neither gets more than 100 m longer or shorter; so a way over crossovers is a change of track. (2) move_stops: during that search every stop of the line is held, the aimed ones at their target, the other Auto ones where they stand; afterwards each has its own pin and lit again, nothing held reaches the stored line, the undo or edit_impact. If that fails, one search as now, kept only if at least one aim landed and no stop without an aim moved. At most two searches per moving line and round; no new cost, no change to the router. The two together haven't been tried: your focused tests must show t4796 passing with the hold in, unchanged, beside the section's three tests. If they work against each other, stop and report with the trace, no third mechanism. Then agent_cargo.py check, the overtake, passloop, oneleg and impact filters, gates, notes/T-7193.md. No player save runs: the landing makes them. No cores within ten minutes: Code written, with the commands under Left.

**Call made mid-build, 12-30 02:18 (orchestrator, to t7193):** Opus review of the two mends: trainworld/notes/T-7193-review-4.md in the main folder, FIX 2, small. (1) passing.rs:321: a stop with a list of platforms (a Terminal end) isn't held: set s.lit = 0 before s.hold() in the hold pass; line 329 gives the list back. (2) Two tests in the scenes you have: a line that moves and ends at a Terminal with two platforms, the other one quicker or less run through: it stays, the list and Auto are back afterwards; and a line with two aims, one impossible: the retry keeps the other, no unaimed stop moved. (3) Its remark under (3): compare with the line as it was before the sort (net.line_data), not with round 1's result, so that both rounds together stay within the 100 m, if that is a line. Nothing else. Then agent_cargo.py check, the t7193, overtake, passloop, oneleg and impact filters, gates. Wait for cores up to 40 minutes.

Track lead, 12-29, against master 35a29a950 (T-7911's landings 3 to 5). Read from the code, with one count over players' saves. No test was run. Checked 12-29 (`T-7193-check.md`, pass with fixes, all worked in). The plan of 12-20 is in this file's history.

**Anita, 12-19:** "yes slower line can aim at passing and express keeps through." **12-29, to the rule below:** "okay" (through the orchestrator).
**Differs from "aim":** aiming can't do it alone, because the line drawn first can't know what comes later. So the other line's stop moves too. The rule she said okay to says so.

## What happens today

- A new stop with no platform picked takes the platform fewest lines use, then the running side. At a passing station the running side is the passing track. Once it has a platform it keeps it (`net/cycle.rs` `Pass`, `Aim::Other` counts only for a stop with no platform yet).
- `passing.rs#outer_plat_ops` puts slower lines on the passing track, but only for stations marked by `Op::Outer`: passing tracks being laid or constructed. It never moves the fastest line, and does nothing where that line already stands on the passing track.
- So a line drawn at a station that already has passing tracks is never sorted.
- **How common** (55 players' saves, `artifacts/trainworld/scratch/track-lead/e232.txt`; some are the same network on several days): 45 have built passing tracks. At 2,038 ways through a station, lines stop whose stops per km differ by more than 10%. At 1,059 of them, the fastest and a slower line share one platform, so neither can pass (not counted apart: ways where a third line runs through without stopping). 2 have a picked platform.
- Report 1798127386 (Shizuoka) is this. Report 1798337522 (Kikuna) isn't: its lines already stand right, and its trouble is the timetable.

## Simplest model and invariant

**After an edit, at every built passing station it touched, each way: slower lines stopping there with no platform picked stand on the passing track, and the fastest stands on the track beside it.**

- One owner: `outer_plat_ops`. What it moves is stored where it is now, in the stop's `place`, which the route keeps. Nothing new is stored.
- **"It touched" is read from the edit, so the marker goes:** the station's own track was laid, built or changed, or a line the edit routed (or that starts running with it) stops at or runs through the station. `Op::Outer` and its three helpers are deleted.
- Why nothing simpler works: a lean in the router alone gives the wrong answer in one of the two drawing orders, and copies the ranking into the search.

**Rules: 0 added, 0 removed, R117 reworded** (28 words, checked, hers).
Old: "When passing tracks are built, lines stopping there with no platform picked move onto them, except the fastest of several."
New: "At a station with passing tracks, lines stopping there with no platform picked use them, except the fastest of several, even if that moves a line drawn earlier."
R32 (untouched lines keep their way) gives way only as the row says, and only by a change of track on the same way ("Which moves count as a change of track").

## A move has to hold (track lead, 12-30, after the first landing round; this wins over step 4)

**Found on the landing's build (stack100), opening players' saves on copies.** The ranking is right. The moves mostly don't happen, and some move a stop nobody aimed at. Both come from `move_stops`: it writes the platform into an Auto stop and
searches, and in that search an Auto stop's platform is worth 0.05 s (`AUTO_MOVE_TIE_S`).
- **Too weak to move:** any way that is 0.05 s quicker wins, and the passing track is a little slower to enter. On half of the 55 saves, a fast and a slower line still share a platform at 202 of 636 ways (255 before the change). Picked by
  hand, 63 of 65 such ways on `na-883` and `asianita-678` separate over the same pieces, and three lines took all their 14, 13 and 15 picks at once. (Some ways counted there are right as they are: a third line runs through.)
- **Too weak to stay (HSR5, player-big):** line 44 ends at Banha and line 99 at Shibin El-Kawm; both turn back over the inner track, and `plat_uses` counts that as running through, so the router leans 1.5 s off it. HSR5 stood on the inner
  track there. Its aims at four other places make it search again, and 1.5 s beats 0.05 s. Picking Banha side 0 by hand does the same on today's master.
- **HSR1 and HSR6 join HSR4 (Al Shahid Abd Al Moneim Riyad St):** they moved in as the fastest, and HSR4 should have moved out. By hand it can, over the same pieces. That its aim lost to a quicker way is my reading, not traced.

**Rule: in this search, a stop stands where it is aimed, and every other stop stands where it stood.**

1. In `move_stops`, hold every stop of the line for the search as a picked platform is held (`RunStop::hold`: the aimed ones at their target, the other Auto ones that have a platform where they are), then give each stop back its own `pin` and
   `lit`. Nothing held may reach the stored line, the undo or `edit_impact`.
2. Keep the result only if `only_tracks_differ` and every held stop is where it was held.
3. If that fails, search once as now, with the aims unheld, and keep it only if at least one aim landed **and no stop without an aim moved**. So one bad aim doesn't cost a line its others. At most two searches per moving line and round.
4. No new cost and no change to `AUTO_MOVE_TIE_S` or the router.

**Tests** (in the ones this task adds):
- Passing station B, and a third line that ends at the next passing station and turns back over its inner track. The express stands on the inner track at both. An edit that makes it move at B leaves its stop at the other.
- The slower line is on the inner track and the passing track is slower to enter: it still moves out.
- After a move every stop is Auto again, with its list as before; a later edit can move it.

**On the landing's build** (scripts in `artifacts/trainworld/scratch/track-lead/`): `term1229/p4.mjs` on both builds, then `e279.py`: **pairs joined must be 0** (4 now: player-big 2, sandbox day 73 2). If a pair still joins, a slower line can't leave the
inner track there: send me the place. `e281.mjs 0 2` (point `dir` at the build): shared and other together well under 202 of 636. More lines move than in the first round, so the list of lines over 1% fewer trains is made again.

**Judged:** lines 42 (3.76 to 3.68 an hour) and 246 (8.48 to 8.43) on the outer track are the rule's price, and fine. With every shared way of `na-883` sorted by hand, two slower lines get 18% and 24% quicker round trips and a third gets 1.4% longer.

### Which moves count as a change of track (track lead, 12-30, for `t4796_four_track_aabb_anchor_becomes_six_tracks`)

**The test stays as it is; the plan was wrong.** On master an edit takes whatever route the search finds; only the two steps on opening an old save compare pieces. This plan put that comparison on edits too, which nobody meant. In the test the local
reaches the new outer platforms over four crossovers, each beside the piece it replaces, and that is a change of track.

**`only_tracks_differ` compares the way, not the pieces: both runs pass the same stations in the same order, and neither run is more than 100 m longer or shorter than before.** (And something changed, as now.) This replaces the piece comparison
for all three uses: the sort, `move_off_through_tracks`, `reroute_off_passing_sides`.
- Why not "a crossover beside the piece it replaces, between the same two ends": a node between the crossover's ends cuts the piece beside it in two, and tracks laid as a piece of their own beside the others are the same case again. Length and stations cover all of
  them, with no word about crossovers.
- 100 m is my pick: a crossover or a passing track adds centimetres to a few metres, and another way worth the name adds more.
- Rename it to say what it is now (`same_way`, say). In `track-rules.md` R32 and R117 keep their wording.
- **Flat junctions:** the sort uses built crossovers only and lays none. Where the way over them crosses the other direction, the line can lose trains. The router doesn't price that today, so it isn't refused here either: the landing's list of lines
  over 1% fewer trains shows it. A line on that list that crosses the other direction's track to reach its platform comes to me.
- **Test:** `t4796` unchanged. One case more: where the only way to the passing platform is over 100 m longer, the line stays.
- **Landing:** opening the saves is counted again, player-big and the held saves, both lists (pairs joined, lines over 1% fewer trains).

## Changes (under `trainworld/sim/src/track/`)

1. **`world/reroute.rs#apply_rerouted_inner`**: after the line pass (`rederive_ops` applied), on forward edits, call `outer_plat_ops` with the stations from a new helper in `passing.rs`, `passing_stations_touched`. It takes the edit's touched pieces and the lines to look at: those in `affected`, and those of the pool that weren't built before and are now. It returns stations with `station_passing_state` 2 among the edit's touched stations (`Touch::stations`), those anchored on or at an end of a touched piece, and those on the built lines' way out and back. Read a piece's own anchors and end nodes, not `platforms_on`, which walks the neighbourhood of every piece. Walk each line's pieces once.
2. **Lines that don't run yet** are neither ranked nor moved: a blueprint express must not move a running local (R33). They are sorted by the Construct that makes them run (the second group in 1). Use `was_built`, as the step does now, so the load step reads the same.
3. **`passing.rs#outer_plat_ops`**, per station and way:
   - Rank as today with one change: "fewest stops" becomes **fewest stops per km of the way out**, so a short branch isn't faster than a long express (my call). Order: a line that ends here comes last; then lines running through before lines stopping; then stops per km; then Fast trains first.
   - **Lines within 10% of the fewest stops per km count as equal** (my call; 266 of the 2,304 ways found are this close). Equal lines are not sorted among themselves. Without it, four near-identical locals would crowd three onto one platform.
   - One line alone: the passing track, as today. All equal: nothing moves, as today.
   - Else first the fastest: where its unpicked stop is on the passing track, it goes to the platform this way nearest the passing one (`place_slot`) whose track also passes `passes_beside_track`. Then the slower ones go to the passing track, unless a fastest line still stands there after its move (picked by the player, or no such platform).
   - Do it in two rounds over all stations, fastest first, each line's second round starting from its first. A line can be fastest at one station and slower at the next.
4. **What a move may do**: keep a line's new data only if its stops landed on the platforms aimed at and only its tracks differ (`only_tracks_differ`, moved here from `wasm/saves.rs`; the load step and `reroute_off_passing_sides` read it here). If the round fails that, the line stays as the round found it. While an old save loads, a line can have no stored way back yet: compare with `net.back_path` there, or every move is refused.
5. **A stop with a list of platforms (`RunStop::lit` not 0) is never moved**, here or by the load step: `RunStop::put` would drop the list, which is T-7911's. It still counts as standing on its `place`.
6. **The moved lines are part of the edit** (R34, R102): before applying the ops, `frozen.hold` them and add them to the pool, so `diff_impact` gives each a `StopMoved` row. Their ids still go to `gone_ops`. The inverse is folded in as now.
7. Trials run the same code, so a preview shows it (R36).

8. **Saves are sorted once on load, by the step that already does it** (`move_off_through_tracks`, T-7403): a new save level (a file of its own in `trainworld/sim/save-levels/`, as the comment above `LEVEL` says), and `LOCALS_OUT_LEVEL` set to it. This replaces my earlier "no step on load". It costs one number, players get the fix without an edit (hers, 12-19: "is there a way to do that without much additional complexity? if so sure"), and the first edit on an old trunk doesn't have to move every line there. `undo_worse` still puts back a line the step leaves worse.

Known and left: where a line ending at the station turns back beyond it over the inner track (the `t7658` shape), the router leans off that track, so the fastest line may stay on the passing one. Then the slower ones stay too, as today.

## Deletes

- `Op::Outer` (`world.rs`), its arms in `world/ops.rs` and `world/history.rs#has_other_cost_op`, `world/reroute.rs#outer_stations`, the push in `passing.rs#passing_ops`, and the `pass_st` part of `wasm/links.rs#construct_batch`.
- `faster_outside` and the "fewest stops on the line" rank.
- The filter in `wasm/saves.rs#move_off_through_tracks`: `outer_plat_ops` does it.

## Readers (grep, master)

| Thing | Read at | Owner after |
|---|---|---|
| `outer_plat_ops` | `world/reroute.rs:280`, `wasm/saves.rs:163`, `overtake/tests.rs:1002` | `passing.rs` |
| `Op::Outer` | `passing.rs:95`, `wasm/links.rs:310`, `world/history.rs:1882`, `world/ops.rs:876`, `world/reroute.rs:687`, comments at `world.rs:119`, `wasm/links.rs:294`, `overtake/tests.rs:60` | gone |
| `outer_stations` | `world/reroute.rs:198`, `:684` | gone |
| `only_tracks_differ` | `wasm/saves.rs:165`, `:192` | `passing.rs` |
| `station_passing_state` | `wasm/links.rs:300`, `:301`, `wasm/saves.rs:161`, `wasm/upgrades.rs:207` | `compile.rs`, unchanged |

## Tests

New, in `wasm/passloop_tests.rs`, `t7193_slower_line_takes_the_passing_track`: the scene of `t7403_locals_use_passing_tracks_built_later` (`straight_on(api_rich_side(rh), 2, 8000.0, …)`) with stations A 500, X 2250, B 4000, Y 5750, C 7500, passing tracks built at B. Express A, B, C; local all five. For both running sides it must show:
- Express first and local first end the same: at B, each way, the local on the passing track, the express on the other.
- A second local shares the passing track; the express stays alone.
- Undo gives every line's data back exactly; redo gives the moved state; the edit's impact has a `StopMoved` row for the line drawn earlier.
- A platform the player picked for the express on the passing track stays, and the local stays off it.
- Two lines with the same stops: neither moves.
- A save of the wrong order (as `t7403_…` puts one together), loaded at the level before the new one, comes out sorted; at the new level it is left alone.
If the scene shows no fault on master in 2 runs, stop and report the shape you need.

One more case in the same test or beside it: a blueprint line drawn through B moves no running line until it is constructed. If that needs a shape the scene can't give in 2 tries, say so and leave it out.

Changed: `overtake/tests.rs#t7658_…` asks whether `outer_plat_ops` would move the express at D. In the control case the edit has now moved it already, so read the express's platform at D instead: on the passing track in the control case, not moved by the line in the other two. Same three expected answers. No other expected result changes: these hold as they are: `t4858_*`, `passing_tracks_not_reoffered_and_local_moves_to_outer`, `construct_moves_a_lone_stopping_line_and_keeps_existing_picks`, `t7119_express_keeps_the_through_track`, `t7403_…`, `t5417_no_silent_change`. If one fails, stop with what it expected and got.

Done command: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`. It changes routes, and it runs on edits: also `node trainworld/checks/edit-work.mjs <tree> --saves typical`, then once with `--saves big`. One game run with a picture: B with express and local, both drawing orders.

## Edit time

- Each forward edit and preview: the pieces of the affected lines' ways once, then the lines at the passing stations on them. `through_places` walks each of those lines once however many stations. No scan of the whole save.
- A route search only for a line that has to move, at most two each. Saves are sorted on load, so an edit moves only lines whose order it changes: those stopping at the stations of the line being edited.
- **Count this first**, before the tests are written: `edit-work` on the typical save, then the big one. If either fails against master, list only the stations where the edited line's own stop is new or stands elsewhere than before the edit (`frozen.runs`), and count again. If that fails too, stop with the counts. Never skip the step in previews (R36).
- Loading: one route search per line moved, once per save. Give the number of lines moved on both saves in the report.

## Derived state

None. The place is stored in the stop.

## What the player will see

Draw an express and a local that both stop at a station with passing tracks, in either order. The local's stop goes to the outer platform and the express's to the inner one, so the express can pass while the local waits. If one of them was there before, its stop changes platform in the same edit, and Ctrl+Z puts it back. A platform you picked stays. In a save from before this, lines are sorted the same way once when it opens. Where a question already lists what an edit changes (a removal, a change of direction), a moved line's stop is in that list.

## Not asked for

Nothing. (Until 12-30 this said that deleting an express starts no sort; the call at the top replaces it.)

## Docs and changelog

- `trainworld/docs/track-rules.md` R117: text above; code column `passing.rs outer_plat_ops, passing_stations_touched; world/reroute.rs apply_rerouted_inner`; add the new test.
- `trainworld/docs/track-and-service.md`: the sentence from "When passing tracks enter service" to "once on load at every station with built passing tracks (T-7403)", rewritten for the above.
- Wiki `station-upgrades.md`, Passing tracks: one sentence that the line with fewest stops per km keeps the inner track, unless you pick a platform.
- Changelog, area `track`, a fix: "Where an express and a local both stop at a station with passing tracks, the local now takes the passing track, whichever you drew first."

## Production files

- `trainworld/sim/src/track/passing.rs#outer_plat_ops#passing_ops#passing_stations_touched#only_tracks_differ` (the last two new here)
- `trainworld/sim/src/track/world/reroute.rs#apply_rerouted_inner#outer_stations`
- `trainworld/sim/src/track/world.rs#Op`
- `trainworld/sim/src/track/world/ops.rs#apply_raw`
- `trainworld/sim/src/track/world/history.rs#has_other_cost_op`
- `trainworld/sim/src/track/save.rs#LOCALS_OUT_LEVEL`
- `trainworld/sim/save-levels/T-7193.level` (new)
- `trainworld/sim/src/track/wasm/links.rs#construct_batch`
- `trainworld/sim/src/track/wasm/saves.rs#move_off_through_tracks#reroute_off_passing_sides#only_tracks_differ`
- `trainworld/sim/src/track/wasm/passloop_tests.rs#t7193_slower_line_takes_the_passing_track` (new)
- `trainworld/sim/src/track/overtake/tests.rs#t7658_a_line_turning_back_beyond_its_last_station_passes_nothing_there#set_passing`
- `trainworld/docs/track-rules.md`, `trainworld/docs/track-and-service.md`, `trainworld/wiki/station-upgrades.md`, `trainworld/changelog/next.json`

## Goals

None less true. Track 1 (placed track stays put) is about rails, and no rail moves. No new refusal.

## Order, time, builder

Can start now. T-7911's landing 6 changes none of these functions but `wasm/links.rs#construct_batch` or `wasm/saves.rs` near them: a small rebase for whichever lands second (the save `LEVEL` too, if landing 6 takes a new one). About 85 minutes (T-7403, the same step, was 101 lines added). Astra, with an Opus review: a wrong rank would look plausible.

VERDICT: simplest
