# T-8473 landing 1: a network keeps its running side in a game of the other side

**Call made mid-build, 12-30 20:23 (orchestrator, to t8473):** Opus's second look found three more pairs that run turned round without the mark: C:\Users\anita\projects\maps\artifacts\trainworld\review\t8473-T-8473-code-written-20261230193854787457-opus.md. The track lead answered with one rule for all three, now at the top of the committed notes/T-8473-plan-L1.md ('Mend after Opus's second look'): build exactly that table, its tests (one per finding, laid the game's way, seen failing first), and take out the marking steps it replaces. Everything else in the review passed: leave it. Then compile checks, the filtered tests in one call, held saves, WASM and typecheck only if the interface changed, gates, report. No full suite and no rebase (the landing does both); cores are tight.

**Call made mid-build, 12-30 20:25 (orchestrator, answering t8473's question 1):** Yes to all. Slots 0,1 of the default quad run [2, 1], the game's own default, so no mark is the expected result there, as for slots 0 and 3. If they run otherwise in the scene, say so. Test 1 as you describe. Four red cases in one filter, then folded into t3297. WASM built once for held saves, no app changes. Question: "Second look: pick_window takes consecutive slots. For outer two in test 3 I would use slots 0,1 (outer pair). OK? Test 1 draw the single by picking slot 0, using placing arrow 1 if needed. Run four red cases separately named in one filter then fold into t3297 per cap. Held-saves requires fresh WASM even if API unchanged so build just WASM for that, no app changes. OK?"

**Call made mid-build, 12-30 20:28 (orchestrator, answering t8473's question 2):** Yes, rerun the fourth alone before the mends, laid as a player does: auto crossovers on, an explicit pick of the source piece's end so all four new tracks continue its four, and log joins, ways and partners of both pieces. First check that the widened double itself runs [1,2,1,2]; if it doesn't, copy the track lead's scene for it (artifacts/trainworld/scratch/track-lead/sides/widen.mjs). Expected then: the new piece copies [1,2,1,2] and needs the mark, Automatic gives the game's side. If with all four joined it still comes out [2,1,2,1], nothing was copied, so no mark is right: keep that as the test's expected result, go on with the three mends, and put the log in your report for the track lead. Question: "Four red. First three on intended marks, outer 0,1 correct. Fourth: isolated double 0 to 3000, add left then right, draw 4 from node at 3000 to 6000, set_quad_by_direction(false): new piece runs [2,1,2,1] not copied [1,2,1,2]. May be loose added ends. I would rerun fourth alone before mends with auto crossovers on and an explicit pick on source, logging joins, ways, partners. Which setup would lead like?"

**Mend after Opus's second look, 12-30 night (track lead, to t8473): yes to one rule for its three findings, asked where directions are copied or kept, not over the whole edit.** All three hold by reading; nothing was run.

**The rule: a piece whose directions an edit copied or kept, and which now runs on another side than the piece they came from, gets the mark on all its tracks.** The comparison is `mark_turned(game, near)` as it is.
`near` is always `net.side_near(source)`, never the game's side. It is asked once per piece, after the last direction is written.

| Edit | The piece it came from | Where |
|---|---|---|
| Tracks deleted | the same piece before the edit | `Tracks::without` takes `near` as an argument; `wasm/links.rs` 1423, its one caller outside tests, gives `side_near(edge)`. The `if laid_side ...` round the call goes. |
| A track added | the same piece before the edit | `segment_ops` and the platform track in `addtrack.rs` keep their call: a ring, and a track added without joining, never reach `end_ops`. |
| An added track then takes the direction of the track it meets | the same piece before | `end_ops`, the `laid.added` loop: for each piece it writes to, `side_near(e)` read from `self.net`, which this loop doesn't change; the comparison after the whole loop, since two added tracks can be on one piece. There the piece still has the provisional direction, which has the old side or none. |
| New track drawn on from, or branching off | the piece slot 0 copies from | `carry_run`, so flyovers have it too. `carried_ways` also gives that piece, from the end it copied from. |

- **`carry_run` skips a piece when no direction changes.** Compare the side there too: a pair copied from a network of the other side can be the game's own default, and then needs the mark with no direction written.
- **Where two pieces meet:** an added track's piece is compared with itself before the edit, whatever it joins. Drawn track copies from one end only (`carried_ways` takes the first end that gives every slot a direction); if its
  slots come from two pieces, slot 0's counts. Two placed pieces are never merged with different marks (`net/corridor.rs` 422), so merging needs nothing.
- **A new piece that comes from none** has copied nothing: it is laid by its side, and isn't compared. The same for a station's loop and passing tracks, whose side is given.
- **Automatic, Reverse, a direction the player picks, undo and loading** go through none of these four places, so Automatic can't mark its own result. That is why this isn't one pass at the end of every edit: such a pass sees only
  that a side changed, not that Automatic changed it on purpose, and would need an exception for each of them.
- **What comes out:** the condition in `without`. The two calls for added tracks stay. The copied mark in `carried_ways` stays as well: it carries a direction the player set where no side changes, such as both tracks one way.
- **Replaces two lines below.** "`without` does the same", with the game's side: now the piece's own. "Left as it is", four tracks drawn on from a double widened on both sides: they come from a piece of the game's side and read
  as the other, so they get the mark and Automatic turns them, as on master.
- **What a player sees:** a double branched off the middle two of a default quad shows its arrows as set, and Automatic turns it. Name it in the report.

*Tests, each seen to fail first, in t8473 tests; after each edit no piece it touched is unmarked with a side other than the network's.*
1. Finding 1 as Opus wrote it: the piece runs [1, 2] marked; Automatic on the reversed double turns both back.
2. A left-hand network in a right-hand game, its quad [1, 2, 1, 2] with the outer tracks deleted on one piece: [2, 1] marked, also after save and load; with quad left beside it, `side_near` there is left, and
   Automatic gives what the same edit gives in a left-hand game. The mirror in a left-hand game. A
   default quad in a one-side game still behaves as `t8473_outer_tracks_deleted` says.
3. A double off the middle two of a default quad: [1, 2] marked, Automatic gives [2, 1]. The same off a left-hand network's quad in a right-hand game: marked, though it is the game's default. A double off the outer two of a default quad: no mark.
4. Four tracks drawn on from a double with a track added on each side: marked, Automatic gives the game's side.
In 3, off the left-hand network's quad, don't assert what Automatic gives: `side_near` doesn't walk through a branch, so it gives the game's side. That is T-8490's, and such games can't be started yet.

The marks in `t6080_carried`, `t6080_t6108_wider` and `t6188` should stay as they are now. If one changes, or any direction in an older test does, stop and send it to me. Then `autoq.mjs`, `widen.mjs` and `single.mjs` again as below.

**Call made mid-build, 12-30 19:21 (track lead, to t8473): the app's side comes from the sim, in this landing.** It agrees with the orchestrator's answer to question 8 except for which pieces are sent.
Why now: with the app's own reading, a double with a track added on each side in an ordinary game gets no Automatic button (`canMakeAuto` thinks it is there already; master offers it), and the stop halves, the
station's side and both inspectors flip at its stations. Landing 1 promises that one-side games stay as they are.
- **The sim sends** `own_way_sides()` and `own_way_sides_of(ids)` beside `own_way_pieces` in `wasm/snapshot.rs`: pairs of edge id and side (1 right-hand, 2 left-hand), for each piece with `piece_own_ways` whose
  `laid_side` is Some. The side itself, also where it is the game's: sent only where it differs, it would go stale when the player switches the game's side, since that edits no piece. Nothing for a marked piece or one
  without a clear side. `own_way_pieces` keeps its format, the check scripts read it.
- **The app keeps it** as `side?: boolean` (true right-hand) on `ClockEdge` and `TrackEdge`, by the same way as `setSlots`: a map in `trackSets` (`stateRowsParts.ts`; `patchTrackSets` and `trackDifference` then take
  it along), `edgeRow`, the comparison at 579 (so a side that changes alone reaches the page), `clockSnapshot.ts` 209, `types.ts`.
- **Three readers, and `sideOf` and `SideEdge` in `trackShare.ts` go:** `canMakeAuto`: `e.side ?? game`. `stationSide`: `edge?.side ?? rightHand`. `isApart`: `!!e.ways && e.side === undefined`, which keeps a double
  the player reversed and one running [1, 1] in two strokes. None of them needs `setSlots` for it any more. All three read pieces of the world only; if you find one that reads a preview, it uses the game's side.
- **Tests:** the `sideOf` cases in `trackShare.test.ts` go; the mock in `stateRowsParts.test.ts` gets the two reads. In the Rust test of the widened double: `own_way_sides` gives the game's side before Automatic. One
  game run: a double, Add a track on each side, Automatic is offered and turns it to the game's side, and a station there keeps its sides.
- **`station_add_ops`, `loose_near: Option<bool>` in place of `loose_new`:** yes. It has two callers, a platform's track (Some) and passing tracks (None), and the mark goes on before `meet_across`. Its doc line says both
  things it means: the new tracks' outer ends stay loose, and the side the piece had.
- **T-8490 stays after this.** It adds the side of a piece the player reversed, for stations, and one read for what Automatic would give.

**Call made mid-build, 12-30 evening (track lead, to t8473): `t6108_wide_track` keeps its setup and its expected ways. It found a fault, and reversing the feeders first won't cure it.**
The feeders aren't the cause. The quad there is a double with a track added on each side, which runs [1, 2, 1, 2] in a right-hand game (run on master). `laid_side` looks at the outermost two only and calls that
left-hand; `side_near` takes the piece's own side before any neighbour's, so Automatic gives [1, 1, 2, 2]. A player gets this from a double, Add a track on each side and Automatic, with nothing reversed:
master turns it to the game's side, this code leaves it (or turns it to [1, 1, 2, 2] with quads by direction). `station_sides` reads the same wrong side there. 11 of 36 held saves have such a piece, 22 in all.
- **How a piece's own side is read, in `laid_side` (`tracks.rs` 282), second version, 19:17: from its innermost pairs.** Take `self.pairs(&self.ways(game))`, the pairs of two different slots, and leave out each
  pair with another pair inside it. Left track `WAY_BA` and right track `WAY_AB` is right-hand, the other way round left-hand. All agree: that side. They disagree, or there is no pair: None. Any track `set`, or
  all ways implicit: as now. The outermost two are no longer read. (The first version said partners in *neighbouring* slots: wrong for a triple, whose pair has the two-way track inside.)
  Why it holds: tracks added round a pair go outside it, and `pairs` keeps stored partners. A quad drawn A B A B pairs 0-1 and 2-3 and keeps its own side, also in a network of the other side.
- **Add a track marks what it turns.** Where `added_track_way` chose the way (`segment_ops` and `platform_track_plan` in `wasm/crossings.rs`): if the widened piece then reads another side than the `near` it was
  given, all its tracks get `set`. It is the rule of point 1: an unmarked pair the wrong way round is a network's own, and one an edit of the player's made carries the mark. `without` does the same for
  removals: one helper for both. Not for a station's loop or passing tracks, whose side is given.
- **Do single, double and wide pieces differ? One rule for all; only a single needs the mark.** From a double or wider the first bullet is enough: the piece still has the pair it started with. A single has none, so the
  first pair can really be the wrong way round: a two-way single with two tracks added on its left runs [1, 2, 3], a one-way one [1, 1, 2] or [1, 2, 2] (run on master, `single.mjs`). In a copy of these functions
  (`pairs2.py`, 1,143 sequences of up to six added tracks, networks of either side) nothing unmarked reads wrong. No held save has one of these three. The player sees such a triple's arrows as set by
  the player: name it in the report.
- **T-8490 doesn't settle it and doesn't come first.** [1, 2, 1, 2] drawn in a left-hand network and [1, 2, 1, 2] from a widened right-hand double have the same directions; only the pairs tell them apart.
  T-8490 drops the mark from one reader, `side_of`, and will read the side by the same innermost pairs.
- **Test**, both sides, in a function called from a t8473 test. Add a track, nothing reversed: a double, left then right; a triple, left then right; a two-way single, left twice; a single one way a to b, right twice.
  Each time `side_near` is the game's and Automatic on the whole piece gives the game's side, with quads by direction on and off. The double's two added tracks deleted again: the game's side, no mark. A network of
  the other side, a double widened the same way: `side_near` stays that side, no mark.
- **Check on your WASM**, `WASM=<your track WASM folder>`, in `artifacts/trainworld/scratch/track-lead/sides/`: `node autoq.mjs 0 1`, sorted, is `autoq-master.txt` (22 lines, each ends in 2121). `widen.mjs` and
  `single.mjs`: the Automatic column as in `widen-master.txt` and `single-master.txt`; only the marks column may differ. Anything else: stop and send it to me.
- **Left as it is:** four tracks drawn on from such a widened double pair 0-1 and 2-3, so they read as the other side, and Automatic leaves them running as the track they continue.
- **The other three tests** (`t6080_carried`, `t6080_t6108_wider`, `t6188`): the marks turned round are right. Every one copies a direction the player set; the picks off an unmarked quad stay unmarked.

**Call made mid-build, 12-30 18:49 (orchestrator, to t8473):** Your tree is rebased onto 25c740564 (round B is in: T-7193, T-8418, T-8479), compiles and passes the gates; no tests were run after it. The one conflict was passing_ops in passing.rs: your sides are kept, and your Op::Outer step is gone because T-7193 removed it. Read that part once. Then build the mends at the top of C:\Users\anita\projects\maps\trainworld\notes\T-8473-plan-L1.md ('Mends after the Opus review', track lead): points 1 and 2 and the one line of point 4 that belongs to this landing. Point 3 and the rest of 4 are T-8490, not yours. Write each test as it says and see it fail first. If a rule there doesn't fit the rebased code, ask with question.py before choosing another. Then the filters of the modules you touched and all t8473 tests, compile checks, WASM, gates, and the track lead's two scripts on your WASM, artifacts/trainworld/scratch/track-lead/sides/fresh.mjs with '0 2' and '1 2' (0 differences) and act.mjs bru (0 broken), if you are allowed to run them; otherwise say so and the landing does. No full Rust suite: the landing runs it. Release your core claims after each run. Report with the strings (the reused hover on a drawn-on piece's arrows) and Fate.

**Call made mid-build, 12-30 18:53 (orchestrator, answering t8473's question 1):** Keep the four tests, each names its own rule; if a gate's test cap refuses them, fold the quad and the single beside a reversal into one case and keep every assertion. Yes to the second: pass the edge and wins slice to loop_splits and drop LoopPlan::new, so only real loop plans have a side. That touches wasm/stations.rs too: name it in the report. Question: "Mends: I wrote four t8473 tests for the requested red runs (drawn-on, quad, single beside reversal, joint). Keep them as four as suggested by all t8473 tests, or fold into t3297 per original cap? Also LoopPlan::new in addtrack and wasm/stations is used only for splitting without a side. I would pass edge and wins slice directly to loop_splits and drop that constructor so only true loop plans have side and no dummy value is needed. OK?"

**Call made mid-build, 12-30 19:01 (orchestrator, answering t8473's question 2):** Yes to both, they are setup changes: built rail runs both ways until Construct, so compare the laid ways before it (as stored_sides reads them) and slot_ways with the picture after it; and turn automatic crossovers off in the single's scene so only the side is tested. Keep every expected value, and both must still fail for the side on the code without the mend. If one passes there with the new setup, it no longer tests the fault: stop and tell me. Question: "Red run: copied pair and quad fail missing mark as expected. Joint at 2000 gives [1,2] vs picture [2,3] because west built rail held two-way. I would compare slot_ways to picture after Construct. Single drawn from free to B endpoint then normal double, Construct, Add track gave [2,1,2] not [2,3]. I would disable auto crossovers there, check single count and use laid ways as stored_sides does (held rail at station). Keep every expected value. OK to rerun those two before code?"

**Call made mid-build, 12-30 19:02 (orchestrator, to t8473):** The cores are needed for an urgent landing. After the run you are in, write the code, docs and changelog of all the mends before your next Rust run, so that one build tests them together.

**Call made mid-build, 12-30 19:03 (orchestrator, answering t8473's question 3):** No diagnostics, and one combined run after the code: yes. The single's scene as you describe. It then hasn't been seen failing: write in the report which line of the old code would make it fail and why, and the reviewer checks that. The plan wins on the changelog: none for the hover, and my word 'changelog' was only meant for one the plan asks for. Question: "Joint now red on ways [1,2] vs [2,1]. Single still setup: end_width forces 2 drawing to a double. Will draw single first and join reversed A to it with B so B is drawn on. May I use cfg(test) diagnostics? Prefer no diagnostics and one combined run after code as just ordered, instead of red again. Also plan says no changelog, hover only per style, latest says changelog: which? I suggest none for hover."

**Call made mid-build, 12-30 19:09 (orchestrator, answering t8473's question 4):** First: yes. The mark now goes with a copied player direction, so those asserts turn round only where the copied direction is the player's; every way, pick and unmarked case keeps its value. List each, old and new, with why the source counts as the player's. Second: yes as a setup change, if the final expectations stay and Automatic on the wide piece already leaves out neighbors the player set (name the line that does it). If instead the same single edit now gives a player another result than on master, that is a change of behaviour: keep the test red, say what a player would do to see it, and stop there. Run the failed filters together, in one build. Question: "179 passed incl t8473. Four old failures. bundle_ways_tests t6080_carried, t6080_t6108_wider, conns_tests t6188 expect copied player ways unset. Suggest invert only those set asserts where player ways copied (including singles), preserve unmarked picks. t6108_wide_track starts [1,1,2,2] vs [2,2,1,1] as quad(rh) applies Automatic while reversing feeders in same edit. Suggest reverse feeders first then reset quad so marked feeders ignored. Approve? Run failed filters together or one by one?"

**Call made mid-build, 12-30 19:11 (orchestrator, answering t8473's question 5):** Good stop. Leave it red, no mend of your own: the rule for a piece's own side when tracks were added goes to the track lead. Finish the approved mark asserts, the compile checks and gates, then report with this as the one thing left, with the player's steps (right-hand game: normal double, add a track left, then right, AABB, Automatic) and both results. I resume you with the mend. Question: "Stopping on t6108_wide as directed. In a right-hand game add left then right track to a normal double: added_track_way inverts adjoining way, set false (addtrack.rs:45,133), leaving [1,2,1,2]. With AABB checked, Automatic on that quad reads its own side before neighbours (conns.rs:1510), gives [1,1,2,2] vs master [2,2,1,1]. UI does not mix Reverse and Automatic like lay, but Automatic alone has this issue. Leave red and report after approved mark asserts and compile check, or lead mend?"

**Call made mid-build, 12-30 19:14 (orchestrator, answering t8473's question 6):** Yes, as the plan's cap says: named helpers called from t3297, each keeping its own comment and assertions, so a failure names its case. Then the focused eight, compile check, gates, report. And yes, no WASM or app build while t6108_wide_track stays red. Question: "Gates rejects all 4 new t8473 test names (1034 -> 1038 unlisted), merging quad and single alone will not suffice. Propose calling all four as named helpers from t3297_flip_keeps_a_flyover_grade_separated per original cap, no assertions lost, then focused eight cases, compile check, gates. OK? Is the WASM/app build deferred to the next round while t6108_wide stays red?"

**Call made mid-build, 12-30 19:15 (orchestrator, to t8473):** Track lead, on the four old tests. The three mark tests: your changes are right, go on. t6108_wide_track: do NOT change its setup and keep its expected ways [2,2,1,1]; it found a real fault. The feeders are not the cause: the quad is a double with a track added on each side, which runs [1,2,1,2], and laid_side reads only the outermost two, so it calls it left-hand. A player gets this with double, Add a track on each side, Automatic, nothing reversed; master turns it, this code doesn't. 22 such pieces in 11 of 36 saves. Mend laid_side: read the side from partners in neighbouring slots that run opposite ways; all agree: that side; disagree: None; no such pair: outermost two as now. The full text, the test and a check to run on your WASM (autoq.mjs) are at the top of C:/Users/anita/projects/maps/trainworld/notes/T-8473-plan-L1.md, first paragraph. This replaces the orchestrator's yes to reversing the feeders first. If the rule doesn't fit the code, ask with question.py before choosing another.

**Call made mid-build, 12-30 19:17 (orchestrator, answering t8473's question 7):** Build the Rust rule now, as the track lead wrote it. The app side waits for the lead's word, which I'm asking for: don't change the snapshot yet, but look up whether the partners already reach the app in any form, and what a player sees where app and sim disagree on such a widened double (the Automatic button gray or live when it shouldn't be, stationSide's use), and put both in your report or send them as a question. The landing runs autoq, widen, fresh and act. WASM and app checks once t6108 is green, as you say. Question: "Partner rule fits Rust. App sideOf currently mirrors outer ways, SideEdge has no partners, so canMakeAuto and stationSide can disagree. Lead wants only Rust for now and T-8490 for app mirror, or extend snapshot now? Prefer lead call before changing app shape. Worker cannot run scripts outside own scratch, please run autoq, widen, fresh and act at landing. I will do WASM and app checks after t6108 is green."

**Call made mid-build, 12-30 19:18 (orchestrator, to t8473):** Track lead: second version of the rule, it replaces the one I sent before. Read the first paragraph at the top of C:/Users/anita/projects/maps/trainworld/notes/T-8473-plan-L1.md again (91715d545). Two changes. 1: laid_side reads the innermost pairs of self.pairs(ways), leaving out each pair with another pair inside it; not only neighbouring slots, and never the outermost two. 2: Add a track (segment_ops and platform_track_plan) marks all tracks of a piece that afterwards reads another side than the near it was given, with one helper shared with without. Tests and the checks to run on your WASM are there too. t6108_wide_track keeps its setup and its expected ways.

**Call made mid-build, 12-30 19:19 (orchestrator, answering t8473's question 8):** App: yes, in this landing, since a player sees it. But one owner: the sim sends the resolved side of a piece only where it has one of its own that isn't the game's; the app reads that, else the game's side, and its own reading of the ways (sideOf's body) is deleted rather than kept beside it. If a piece can be drawn in the app before the sim has answered (a preview), say what it uses then. Keep the snapshot's stamp or diff aware of the field, so that a side that changes alone reaches the page. Sim: yes to loose_near as an Option in place of the bool, if it only carries the station's near side the plan's point 2 asks for and passing tracks behave as before; name it in the report as a changed signature. If the track lead writes something else to you, that wins on both. Question: "App snapshot stateRowsParts.ts:411,559 sends ways, setSlots but no partners. With widened double 1212, ABAB, canMakeAuto uses left and blocks Alt-click in directionClicks:34, hover hint and TrackPicture canAuto. stationSide flips stop halfFill, LineInspector and RelatedStops sides and station keep. Recommend sending only resolved laid side when differs from app. For sim station_add_ops replace loose_new bool by loose_near Option<bool> (Some for platform, None passing), mark built tracks before meet_across and pass is_some as loose. OK?"

**Call made mid-build, 12-30 19:19 (orchestrator, to t8473):** Track lead, on question 8: app side in this landing, sent by the sim, and sideOf's own reading goes. One change to the orchestrator's answer: send the side of EVERY piece with its own ways and a clear laid_side, not only where it differs from the game's (it would go stale when the player switches the game's side). New reads own_way_sides and own_way_sides_of; own_way_pieces keeps its format. App: side?: boolean on the edge row, by the way setSlots goes; canMakeAuto e.side ?? game, stationSide edge?.side ?? rightHand, isApart !!e.ways && e.side === undefined. loose_near as an Option: yes. Full text, tests and the one game run: first paragraph of C:/Users/anita/projects/maps/trainworld/notes/T-8473-plan-L1.md; the rule for laid_side is the paragraph after it.

**Call made mid-build, 12-30 19:20 (orchestrator, answering t8473's question 9):** OK: one sim method, sparse, and the app reads both answers from it. The separate-drawing flag must come from the same function the sim's drawing uses (compile.drawn_by_track), not a second copy of its test. After an edit only the pieces that edit touched may be asked again, as the state rows do it now: no scan of all pieces per edit; say in the report how that holds. If the lead writes otherwise, that wins. Question: "isApart(e) also uses sideOf undefined to separate doubles with explicit ways but no side in sync with compile.drawn_by_track. Propose one sim method way_exceptions(ids) for own-way IDs already gathered in stateRowsParts, returns sparse (id, flag) only for side opposite game or double needing separate drawing. No change to own_way_pieces wire used by scripts. Worker diff tracks exceptions. App uses game unless opposite, isApart uses separate flag. OK or other lead call?"

**Call made mid-build, 12-30 19:34 (orchestrator, answering t8473's question 10):** Right: the landing runs edit-work typical and big after its rebase, with the lead's scripts. Nothing else, report now. Question: "Filtered 180 passing, compile, WASM, TS, Vite, games, held saves, gates green. Master has 11 sim files changed since 25c740564. edit-work.mjs:349-351 refuses comparison if master sim differs from merge base, no worker rebase allowed. Please run typical count after rebase at landing with lead scripts, or want another step? Ready to report."

**Mends after the Opus review, 12-30 evening (track lead, to t8473; do them after the rebase on round B).** All four points hold in the code. 1, 2 and one line of 4
are this landing. 3 and the rest of 4 are a landing of their own before mixed games ship (landing 4), text below. No rule row changes its words: R68 says a
drawn-on track takes the direction, R55 that a direction is the player's or automatic; the mark only says which. The comment on `TrackRec::set` and the paragraph "Stored
ways and lay-time copying" in `docs/track-and-service.md` get the new sentence: a direction copied from a track the player set counts as set by the player.

*1. The mark goes with the direction.* The rule: a pair running the other way round without the mark is a network's own; with it, it is the player's doing.
- `net/conns.rs` `carried_ways` also gives, per slot, whether the partner's direction is the player's: `set` on a piece of 2 or more, a stored way on a single (there it is
  the mark). `carry_run` writes it wherever it writes a way, and only there. Where the ways already agree nothing is written, so a flyover's far piece gets no mark.
- `tracks.rs` `without`: deleting the outer two of a quad laid A B A B leaves a pair the wrong way round with no mark (run on master: [2, 1, 2, 1] becomes [1, 2]). Where
  what is left has a side other than the game's and the piece didn't have that same side before, every track left gets `set`.
- Seen by a player: the arrows of a piece drawn on from a reversed one now look set by the player, and the hover says so (reused string). Before they looked automatic,
  though Automatic did turn them. Name it in the report. Nothing else reads `set` in a way that changes a train.
- Old saves are not converted: pieces drawn on from a reversed double before this keep no mark, so Automatic leaves them and Reverse turns them. In 30 saves (about 98,900
  pieces of 2 or more tracks) there is no pair the wrong way round at all, marked or not.
- *Test, both sides:* A drawn and reversed with `set_tracks_way`, B drawn on from its end. Both have the reversed ways and the mark. Automatic on A: both have stored
  way 0 and no mark. That is what master does (`artifacts/trainworld/scratch/track-lead/sides/auto.mjs`). Again with a quad A B A B, its outer tracks deleted, Automatic on
  what is left: way 0. And a single between the reversed A and a normal double: Add a track, a station's loop and passing tracks there all take the game's side.

*2. A station's loop has one side.* My "Left as it is" further down was wrong: the case can be reached, and is mended.
- The side is the station's, `station_sides(n).near`, read before the splits. `loop_plans` goes station by station: where one of the station's pieces already has a side in
  this edit it takes that, else its own, and gives it to all its plans (`LoopPlan.side`). `loop_edit` hands it with each part through `loop_edges` to `loop_tracks`, which no
  longer asks `side_near` itself. So two stations whose loops share a piece agree too.
- `wasm/platpic.rs` 453 asks `station_sides(n).near` instead of `side_near(e)`.
- *Test.* A loop across a joint has two parts on master (`joint.mjs` there: singles 0 to 2000 constructed and 2000 to 4000 planned, doubles beyond both ends, a 200 m
  station at 2000 and again at 2060). In the turned save: the west double from the save, the east one drawn after opening, so it has the game's side. Both parts have the same
  `slot_ways`, equal to the picture's rows; a line over the whole stretch still runs after Construct.
- Left as it is, today's behaviour too: a single so short that the loop fills it to both ends, between doubles of different sides, still meets one of them the wrong way.

*4, one line now.* `wasm/platforms.rs` 1829 asks `side_of` of the home piece (else the game's side) instead of `station_sides(s).near`. That is the app's rule (`stationSide`),
so riders and platforms agree at every station. It is only drawing.

**Its own landing, before landing 4: the side a pair runs on is read from its ways, whoever set them** (3 and the rest of 4)
- *Why apart:* it changes one-side games. A flyover off a double the player reversed gets the right leg over (today it stays flat), and platforms, drawn riders and ties on such
  a double follow the way its trains really run. Landing 1 promises that one-side games stay as they are. It gets its own changelog item.
- *Two questions in place of one.* `side_of(e)`: which side it runs on, from its ways alone, the mark ignored. `laid_side` keeps skipping marked tracks and is read only by
  `side_near` (what new or Automatic track follows) and by the drawing (`drawn_by_track`, the app's `isApart`), so a reversed double keeps its two strokes.
- *Readers that then use the ways:* `flyover.rs` 480, `platgoal.rs` 299, `net/stations.rs` 228 and 608, the ties in `net/conns.rs` and `end_join.rs`, `draw.rs` 1161,
  `platforms.rs` 1829, and in the app `stationSide`.
- *The app's Automatic button:* `canMakeAuto` guesses what Automatic would give. The sim should say it: one read next to `agreed_ways`, for the track the player has picked
  only, that gives the way `oneway_plan` would lay for way 0. The button is offered where that differs or the mark is set. No side per station needs sending.
- *Tests:* a flyover off a reversed double, both sides; the platform order and the drawn riders on one; the Automatic button on an [1, 2, 1] triple in a turned save.
- *At landing:* `fresh.mjs` on the saves. I expect no line to change, as none of the 30 has such a pair.

**Call made mid-build, 12-30 17:27 (orchestrator, to t8473):** The track lead found it, and it is a fault of this tree, not of the scene: the mend is at the top of trainworld/notes/T-8473-plan-L1.md on master (2c06f0498; read it with git show master:trainworld/notes/T-8473-plan-L1.md). In short: a new branch copies its main's directions only in end_ops, but with_flyovers plans before that, so the branch still reads as the game's side and every candidate is dropped. Take the direction-copying part of end_ops out as one function and let with_flyovers use it to put the branch's directions into the edit before it plans. First check it with your prints: the 'plan J' line for the turned save should show fwd and branch with opposite ways. If they are the same, stop and say so. Then mend, take the prints in flyover.rs and flip_tests.rs out again, keep every assertion, and go on with the plan's checks.

**Answer to the failing flyover scene, 12-30 (track lead, to t8473).** The scene is right and the code is one reader short; my plan missed it. Keep every assertion.

*What happens.* The branch gets the main's directions (R68) only as the edit ends: `carried_ways`, called in `end_ops` from `lay_joins`. `with_flyovers` plans before
that, on an unchecked `sketch`, which doesn't run `lay_joins`. So there the main says [2, 1] and the new branch still has no ways of its own, which reads as the
game's [1, 2]. `lay_flyover` now asks `side_of(fwd)` and picks the right leg to go over, but `build_flyover` takes the branch's track for the plain leg and the far
ends by those ways (`d.tracks.ways`, `far_d.tracks.ways`), so the legs swap sides at the cut, `junction_crosses` says so and every candidate is dropped. In a game
of the main's own side the two agree, which is why only the turned save fails.

*Run on master* (`artifacts/trainworld/scratch/track-lead/sides/fly2.mjs`, `fly3.mjs`): your whole scene lays the two legs with ramps in the save opened as it is, both
sides, main planned or constructed, and a flat double branch in the turned one. And with the main on the game's side, so `crossing_out` is right on master too: a branch
given the main's ways gets its flyover, one given the opposite ways gets none, in all four cases. That is the state the tree plans from. Not run: the tree itself.

*The mend: the flyover is planned on the branch as it will be laid.*
1. `world/reroute.rs`: take the part of `end_ops` that copies ways (its `for run in &laid.runs` loop) out as one function that gives the pieces of a run whose ways change
   and their tracks; `end_ops` uses it. No second copy of the rule.
2. `wasm/flyover.rs` `with_flyovers`: in the first junction's sketch, ask it for `route_edges`. Where it gives anything, unsketch, add those `Op::Edge`s to `ops` and sketch
   again, before `plan_flyover`. They stay in the edit, also where the junction stays flat: the end of the edit then finds nothing left to copy. Where branch and main
   agree it gives nothing, so nothing is added and the edit is what it was.
3. Nothing else plans on a branch before its ways are copied: the preview's flat badge reads the full trial, `finish_single_way` handles singles itself. `side_of(fwd)`
   in `lay_flyover` stays, and `build_flyover` keeps decoding with the game's side.

Not `sketch_ended` in place of `sketch`: it stores the end eases too, and those would change flyovers that are right today.
The prints in `flyover.rs` and `flip_tests.rs` go. If the turned save's branch still differs after this, print `slot_ways` of `re` and `fwd` at the top of `lay_flyover`: they
must be the same side; if they are, stop and report.

**Call made mid-build, 12-30 16:55 (orchestrator, to t8473):** The track lead judged the failing check and reviewed your diff. Its text is at the top of notes/T-8473-plan-L1.md on master (commit 9dfc53cd5): follow it as written.  In short: your code's direction 1 is right; the new test's scene was wrong (Mid's station lays its passing loop at once, so the added track was a third one).  Change in the code: (1) loops.rs 480-495 `loop_tracks`: a new station's loop takes the near side, `default_way(2, slot, net.side_near(p))`. (2) `added_track_way` and `passing_sides`: a stored 0 is always read by the game's side; only the choice of a new track's side uses the near side. (3) `station_layout`, `may_stop`, `station_add_quote` and `station_add_ops`: one helper for all four.  Change in the new part of the test only: the three scenes the note gives, with its expected ways. No older expectation changes; if one fails, stop and ask.  Then finish landing 1's remaining checks from the plan and report done. The cores are full: one run at a time. fresh.mjs and act.mjs are run at the landing.

**Call made mid-build, 12-30 17:10 (orchestrator, answering t8473's question 1):** Yes: match flyover_game's setup (main a blueprint through the save, auto crossovers on) and keep every assertion. One thing beside it, by reading only: say in the report why a branch from a constructed main gets no ramps here, and whether master does the same in that case. If only your tree does, that is a fault of this landing: stop and say so. Question: "T-8473 rerun passed the three revised scenes up to flip_tests.rs:126, then failed legs.len() >= 2 && legs.iter().any(nonempty ramps). The extra branch is drawn on a constructed main after reload, unlike flyover_game which branches from a blueprint with auto crossovers on. May I adjust only the new flyover setup to match flyover_game (keep the test main blueprint through save, enable auto crossovers), keeping every assertion, or stop for track lead review? I prefer matching the known working setup."

**Call made mid-build, 12-30 17:22 (orchestrator, answering t8473's question 2):** Yes to the diagnostics, as one run that prints everything at once: which of the saves fails, the side and ways of the main and of each leg laid, whether a flyover was asked for and what the planner answered, and the same figures from the old scene in this test that passes. The answer should come from comparing the two. No change to setup, assertion or code before you know which value differs. The track lead reads the case beside you; if its answer comes first, take it. If your tree lays it otherwise than master would, that is a fault of this landing: report it. Question: "T-8473: same flip_tests.rs:126 failure after leaving the main blueprint and auto crossovers on. The assertion does not distinguish home/away or missing legs vs ramps. Both master and tree support built branches via Cut::Plan, and a blueprint uses Cut::Split. May I rerun with diagnostic assertion messages (game side, main ways, new legs and ramps, flat count, track counts) and diagnose further? No assertion changes. I would do this since built vs blueprint alone does not explain it."

**Answer to the failing check, 12-30 (track lead, to t8473).** The code's 1 is right and the test's scene is wrong. But the scene leads to a place
the plan's table missed, and that one is a real fault: `loop_tracks` in `loops.rs`. "Run" = today on master's WASM, "read" = from the tree's code.

*Why 1 is right (run).* A station with both platforms on a two-way single gets its passing loop at once, so (2000, 4000) is no longer single track:

    x:  -2000 ===== 0 ----- 1915 ===== 2085 ----- 4000 ===== 6000        === double [2,1]   --- single
                                  Mid

`add_track(&[e], 1)` there adds a third track left of a double [2,1]. Its neighbour runs 2, so the new one runs 1: [1,2,1]. That is the rule for
three tracks and has nothing to do with the side. The passing check after it can't pass either: Mid is on a loop, so Add passing tracks is refused
(`PassingHere`), and a two-way single never becomes three tracks that way.

*Fix 1, the missed place (run on master, read in the tree).* `loops.rs` 480-495, `loop_tracks`: both records get `way: 0`, which means the game's side.
A station built on a single between other-side doubles gets a loop running against both. Set the ways by slot after the tracks are in place, for
either order: `default_way(2, slot, net.side_near(p))` on slots 0 and 1 of the chosen `laid_beside` result; `repair` in `set_edge` turns them back to
0 where they are the game's. `side_near` is read before the edit, as now everywhere else. `planned` and `held` stay as they are. `platpic.rs` already
draws this loop by `side_near`, so today the picture and the track disagree. `extend_tracks` copies its target's ways and needs nothing.

*Fix 2, one reading and one choice (read).* `added_track_way` and `passing_sides` use one `right_hand` for two things: to read ways stored as 0, and
to choose the new track's side. A stored 0 always means the game's side. `station_add_ops` (`addtrack.rs` 685) hands them `side_near`, so a double
whose direction the player set to the game's own (`set`, stored 0, no laid side) beside other-side doubles is read backwards, and its passing tracks go
on the wrong edges. Give both functions the two sides apart: `ways(..)` and `run_ways(..)` always with `net.right_hand`; the near side only in
`added_track_way`'s single case and in `passing_sides`' tie. Then the "1 track" guard in `segment_ops` (`crossings.rs` 484) can go.

*Fix 3, the same side for checking and laying (read).* `station_layout` (282), `may_stop` (401) and `station_add_quote` ask `side_of(e)`, but
`station_add_ops` lays by `side_near` of the home piece. On a one-way single between other-side doubles the room, the joints and the price are then
worked out for a track on the other edge. One helper, the station's side (`home_of(n)`, then `side_near`, else the game's), for all four.

*The test (scenes run on master, so the shapes hold; the directions are what this landing must give).* `ways` as you have it, [2,1] for right.
1. Leave Mid out of the stored scene, so the single stays single from 0 to 4000.
2. Second track: `add_track(&[single], 1)` in `away` gives slot 0 `ways[0]`, slot 1 stays 3 (both ways). Master gives 1 and 3 for right.
3. Loop, for fix 1: in a fresh `away`, `add_station(2, single, 2000, y, 120, "Mid")`; the piece at 2000 has 2 tracks and its ways are `ways`.
   Master gives the game's.
4. Passing, for fix 3: another single with a double at each end, on a free height, set one way a to b before its station is added (one-way track gets no
   loop). After `add_passing_tracks` in `away` the piece at the station has 2 tracks, both running 1, and the planned one is slot 1 for right,
   slot 0 for left. Master has it the other way round.
Everything else in the test stays. No old expectation changes.

*Rest of the diff (read): no other mistake of this kind.* `side_of`, `side_near`'s walk, Automatic, the flyover legs, the joins, the platform choices
and `drawn_by_track` match the table. App: `sideOf` agrees with `laid_side`, player-set tracks included; `keep` goes through both copying paths and
`SAME_FIELDS`, and a station is worked out again when its home piece changes.

(Withdrawn 12-30 evening, see 2 at the top.) *Left as it is:* a platform across a joint between two singles, with doubles of opposite sides at the far ends, could get a loop whose halves disagree. No
network has mixed sides today, so no code for it; name it in the report.

*Proof at the landing, unchanged:* `fresh.mjs` reports nothing on all 61 networks and `act.mjs bru` gives 0 broken. Fix 1 also runs when a save opens
and lays an old loop, so `fresh.mjs` has to be run after it, not before.

**Call made mid-build, 12-30 16:17 (orchestrator, to t8473):** Your plan is checked, not a draft: notes/T-8473-check-L1.md passes (the tool looked for another file name). Build landing 1 as the plan's settled text says.

Track lead, 2026-12-30. Design: `real-network-join-design.md` "The running side", option A. **Measured** = run today on master's WASM and the
shipped saves (scripts at the end), **read** = from the code, **guess** = neither.

**Check: passed with fixes** (`T-8473-check-L1.md`), all worked in below.

## The four answers
1. **Yes: a stored direction per track is the one model, for joined networks and for T-8405.** Storing needs no new code: `Tracks::ways(their side)` written
   to the records, then `repair(our side)`, as reading a save already does. What is missing is in the readers.
2. **Loading, routes, trains and Settings' side switch already work. Edits and drawing do not.** Table below.
3. **New track:** drawn from existing track, at either end, it copies that track's direction (R68, works today). A second track beside a single, and
   Automatic on a double, take the side of the double track they connect to. On open ground: the game's side. No rule by country or by distance:
   the player couldn't see why two empty spots differ. A track that joins two networks of different sides shows today's red warning (R58).
4. **The planner's check is right but not enough.** A loaded save keeps its settled train rates, so trains would have compared equal whatever the
   tracks did; and it loads without editing or drawing, which is where the faults are.

## Measured
- **All 61 networks (22 left, 39 right; 2,223 lines), each as shipped against its directions stored and the game's side turned over**, train rates worked
  out afresh on both: every line has the same path, round trip, trains, stops and platforms. Same again after the last stop of 4 lines a network
  was taken off and put back (488 edits). The one difference, Moscow's two ring lines' return path, is only the pair drawing below: the call leaves
  the path out when the way back mirrors the way there.
- Settings' side switch, 5 networks (Singapore, The Hague, Brussels, Dubai, Hiroshima): same lines moved, same figures either way.
- **Automatic breaks lines.** On Brussels with its directions stored, Automatic on 3 doubles, one after another, leaves 1, 3, then 4 lines broken; as
  shipped, none (The Hague: none either way). The button shows on every such double, since `canMakeAuto` compares with the game's side.
- **Drawing changes.** A line on a double is one stroke for both ways; with stored directions it becomes one stroke on each rail (`line_run_rows`
  gives pair -1 on every such piece). London would look different in a New York game than alone. The design didn't have this.

## The model
**Invariant: whatever asks "which side do trains keep to here" asks the track there, and the game's side only where no track answers.**
One owner, in `tracks.rs` and `net/` beside `slot_way`:
- `Tracks::laid_side(game) -> Option<bool>`: the game's side on two or more tracks with every way 0 (the common case, answered at once). Else right where the leftmost track runs b to a and the rightmost a to b, left where the reverse. None for a
  single, a track the player set (`TrackRec::set`), or any other pattern.
- `Network::side_of(e) -> bool`: `laid_side`, else the game's. A few compares, for hot reads.
- `Network::side_near(e) -> bool`: `side_of` if the piece answers, else the first double reached along the track from its ends (through plain nodes
  and stations, at most 64 pieces, end b first), else the game's. Only for a click, never in a search or a hover loop.
No saved field, no new rule row: R55 ("2+ tracks keep their laid direction") and R68 already say it. Rows added 0, removed 0.

## Every reader of the game's side (grep `right_hand`, tests left out)
| Reader | Now | Change |
|---|---|---|
| `Tracks::way`, `ways`, `run_ways`, `repair`, `without`, `default_way`, `save/*`, `bundle_ways.rs`, `ways.rs` 563, `corridor.rs`, `turn_end.rs`, `edit.rs`, `impact.rs`, `reroute.rs` | read the stored direction first | none |
| `compile.rs` `drawn_by_track` | any own direction = track by track | a double with a `laid_side` stays a pair. Trains are placed by the signed `side` of `run_samples` since T-6480, not by the game's side (read) |
| `platgoal.rs` `running_rank` | nearest the game's side | `side_of`: on a quad with two platforms one way, it aims at the inner one |
| `wasm/flyover.rs` 469 `crossing_out` | game's side | `side_of(fwd)`: else the wrong leg goes over the main |
| `net/conns.rs` `clicked_window`, `bundle_pick` (1277, 1316, 1385), `nearest_pairs`; `wasm/draw.rs` 1161; `wasm/end_join.rs` 109, 149, 194 | a tie between two tracks goes to the game's side | `side_of` the wider piece being joined, passed in as `right_hand` is today |
| `wasm/oneway.rs` 410 (`quad_ways`, `set_slot_way_with_auto` with way 0) | Automatic = the game's default | the default for `side_near(piece)`, read before the edit; one side for the whole traced stretch |
| `addtrack.rs` `added_track_way` with one track (`crossings.rs` 141, 491), `passing.rs` 25 `passing_sides` | second track, passing loop: the game's side | `side_near(piece)` |
| `wasm/platpic.rs` 454, `wasm/platforms.rs` 1829 | the drawn loop, the picture's two halves | `side_near`, so the picture shows what gets built |
| `net/conns.rs` `pair_window` (the taper, `high`) | which side an odd extra track goes when track counts differ and no join is stored | `side_of` the wider piece |
| `stations.rs` 228, 608 | where a two-way track or a new station's platforms go | `side_of`. 608 already searches by direction and only ties differ |
| `passing.rs` 162 | a tie that can't occur on a double or quad | none |
| `quad_ways` as `draw.rs` 711 and `end_join.rs` 112 call it (a new quad), `links.rs` 1416 (`without`), `compile::span_slot`, `wasm/snapshot.rs`, `crossovers.rs`, `flip_right_hand` | new track on open ground, or both sides turned | none |

App (one helper, `sideOf(edge, rightHand)` in `game/trackShare.ts`, same rule as `laid_side`, from the row's `ways` and `setSlots`):
- `map/networkEdges.ts` `isApart` (read by `clockPatch.ts` 98 too): the app's own copy of `drawn_by_track`, splits every double that has `ways`. It must
  change in the same build as the sim's, or the track is drawn as two and its lines as one.
- `game/blueprintPick.ts` `canMakeAuto`: a track nobody set on a double with a side of its own already is automatic, so no button: `sideOf` goes into
  `defaultWayFor` in place of the game's side, for quads too.
- `map/network.ts` `keep` becomes one value per station (its home piece's side), built and kept with `stationAxis` (`networkStations.ts`
  `StationArrCache`, `networkTypes.ts`, `clockPost.ts` `SAME_FIELDS`), read by `platformCrowds.ts` 176 and `stationLife.ts` 133 (waiting riders;
  this was T-8405's step 5).
- The rail stops' half dots (`stopMarkers.ts` 981, `LineInspector.tsx` 772 and 786, `RelatedStops.tsx` 202) read the game state, not the map's buffers:
  one helper `stationSide(world, id)` beside `sideOf`, from the station's home edge. The map's `keep` is filled by the same helper.
- `trackWay` and its callers already read `ways` first. Ferry dots keep the game's side; buses have their own (`busRightHand`).
- Left as it is: `stationSide.ts`, which side a one-track station's platform is drawn on. Looks only, and either side is true.

## T-8405's sim part: its own landing, right after
Not simpler together. T-8405 turns track round and lets kinds of line vote (its steps 1 to 4, unchanged); this landing changes who reads the result, and
is judged by "nothing differs", which turning would blur. T-8405 drops its step 5 (riders), done here. Its networks need this landing first: without it
Automatic breaks Rome's trams the same way.
Landing 2 (`add_network`) stores the directions while it renumbers. If the sides are equal, nothing is stored.

## What the player sees
Today: one thing. On a double that a player drew off reversed track, a line is one stroke, not two. A double the player turned with the direction tool
looks as today (its tracks are `set`). Everything else shows only in a game with networks of both sides, and there each looks and behaves as it does alone.
Not asked for: nothing. Strings: none. Changelog: none (no such game can be started yet).

## Edit time and state
No derived state. `side_of` is a few compares on a piece already at hand. `side_near` runs once per click. `edit-work.mjs --saves typical` must be level;
**stop** at over 1% more.

## Production files
- `trainworld/sim/src/track/tracks.rs#laid_side#set_slot_way_with_auto`
- `trainworld/sim/src/track/compile.rs#drawn_by_track`
- `trainworld/sim/src/track/platgoal.rs#running_rank`
- `trainworld/sim/src/track/addtrack.rs#added_track_way`
- `trainworld/sim/src/track/passing.rs#passing_sides`
- `trainworld/sim/src/track/net/conns.rs#side_of#side_near#clicked_window#bundle_pick#pair_window`
- `trainworld/sim/src/track/net/stations.rs#platform_one_way#anchor_laid_on`
- `trainworld/sim/src/track/wasm/oneway.rs#oneway_plan`
- `trainworld/sim/src/track/wasm/draw.rs#quad_ways`
- `trainworld/sim/src/track/wasm/end_join.rs#end_join`
- `trainworld/sim/src/track/wasm/crossings.rs#platform_track_plan#segment_ops`
- `trainworld/sim/src/track/wasm/flyover.rs#lay_flyover`
- `trainworld/sim/src/track/wasm/platpic.rs`, `trainworld/sim/src/track/wasm/platforms.rs`
- `trainworld/app/src/game/trackShare.ts#sideOf`, `trainworld/app/src/game/blueprintPick.ts#canMakeAuto`
- `trainworld/app/src/map/networkEdges.ts#isApart`
- `trainworld/app/src/map/networkStations.ts`, `trainworld/app/src/map/networkTypes.ts`, `trainworld/app/src/workers/clockPost.ts`, `trainworld/app/src/game/trackShare.test.ts`
- `trainworld/app/src/map/network.ts`, `trainworld/app/src/map/platformCrowds.ts`, `trainworld/app/src/map/stationLife.ts`, `trainworld/app/src/map/stopMarkers.ts`
- `trainworld/app/src/ui/inspector/LineInspector.tsx`, `trainworld/app/src/ui/inspector/RelatedStops.tsx`
- `trainworld/docs/world.md` "Running side" (it still says the sim reads the side only in the compile and ways modules), `trainworld/docs/track-and-service.md` "One track of a double"

## Deletes
- `Network`-wide `NetworkBuffers.keep`, replaced by the value per station.
- The comment at `Tracks::own_ways` that says keeping to a side would put trains on the wrong track.

## Tests
No new test: R12, R55 and R68 each have their five. Extend `t3297_flip_keeps_a_flyover_grade_separated` in `wasm/flip_tests.rs` in place (its `flyover_game`,
plus a quad and a single between doubles laid the game's way): saved, the side byte turned over, loaded:
a. every line has the same path, round trip, trains and row pairs; b. Automatic changes nothing and breaks nothing; c. the single doubled, and a passing
loop on it, run on the side of the doubles it joins; d. a flyover lays the same legs up; e. a double the player turned gets back,
with Automatic, the side of the doubles it connects to, and the game's side where it stands alone. a's path and trains and the second half of e pass on master today; the rest should fail there.
`trackShare.test.ts`: `sideOf` for a double, both quad orders, a set track, no ways. At landing, by name, the orchestrator's (a worker can't run scratch scripts): `fresh.mjs` on all 61 with `WASM=<tree>` (two halves side by side, about 6 minutes), `act.mjs bru`: 0 broken. `fresh.mjs` also compares the line rows now, so on master it reports `rows` on every network and after this landing nothing.
One picture, the builder's: `artifacts/trainworld/scratch/track-lead/sides/sin-turned.save` (Singapore with its directions stored, right-hand game, ready made)
opened with `play.mjs start` at zoom 15, beside `trainworld/data/packs/real/sin.save`: no difference to see. If it doesn't open or show in 2 runs, stop and report.
**Stop and ask me** if a running line on the player saves changes path or trains, or if a pair on stored directions puts a train on the wrong rail.

Builder: Opus or Astra, 60 to 90 minutes (the design guessed 40 to 60, before the edits and drawing). Order: after T-8472, before `add_network` (landing 2 can be built
beside it, but shipped only after).
Scripts, from the maps root: `artifacts/trainworld/scratch/track-lead/sides/` `load.mjs`, `fresh.mjs`, `act.mjs`, `flip.mjs`, `more.mjs`.

VERDICT: simplest. Simpler still is storing alone, and it was measured: lines run, but the first click on Automatic breaks them.
