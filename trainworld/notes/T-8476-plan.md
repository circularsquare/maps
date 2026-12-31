# T-8476: a station on other tracks doesn't stop trains turning back

**Call made mid-build, 12-30 20:24 (orchestrator, to t8476):** The track lead's call on t5249_remove_platform_with_stopping_lines part 5, at the top of the committed notes/T-8476-plan.md: the route past M is right, the rule gets no limit, only the test's setup changes. Add the built station N past M exactly as written there (platforms on both tracks of M-C, not a stop of the line, about 1800 m, 200 m long), change the comment's reason to N, leave every assertion. If A-B still gets a route with N there, stop and report the route. Then that test and the turn back filters in one call, compile checks, gates, report. No full suite, no rebase.

**Call made mid-build, 12-30 20:31 (orchestrator, answering t8476's question 1):** Your first setup: N as a built node station made like M, M-C split into M-N and N-C, both tracks one way east on both pieces as M-C is now. But put the node at x = 1910, not 1810: M's platforms lie on J-M and end at 1700, so with N's two 200 m platforms on M-N at its N end they run 1710 to 1910, clear of M's and starting 210 m from J, under the 240. A 110 m M-N couldn't hold them. Check from the scene that they start where I say. N is not a stop of the line; every assertion stays; M, J and the platform lengths stay. If A-B still gets a route, stop and report it with the route. Question: "T5249 setup failed before routing. add_station_as for 200 m N at 1810 on M-C returns PlatformRoom meets Station at M (1700, 200 m). Avoiding overlap needs N at 1900+ so platforms start over 240 m from J. I propose add N as a built node station like M by splitting M-C into M-N and N-C both one way east with N at 1810, both platforms on M-N, keeping every assert. Alternative move M and J farther apart from N by shortening J-M or change platform lengths. Which setup?"

**Call made mid-build, 12-30 20:31 (orchestrator, answering t8476's question 2):** You're right about the reach, thanks for checking. Take your alternative: J at 1500, M at 1610, N at 1820, so N starts 220 m from J and the test still holds once T-8487 lands. Verify both spans in the scene. Every assertion stays, also that A-M-B runs before the platform goes and after the undo. Only if A-M-B itself can't run with J-M that short: go back to M at 1700 and N at 1910, and write in the test's comment and your report that T-8487 has to revisit it. No third setup: if A-B still gets a route, stop and report the route. Question: "Geometry check disagrees. net/stations.rs platform_reach halves length for every through node even Where::End. node_platform_span uses that reach. M covers 1600..1800 and N at 1910 covers 1810..2010 so N begins 310 m from J, not 210. reach_room needs at least 201 m M-N. I propose use your 1910 node setup, verify span in the scene and run it since M still prevents a shunt today, note T-8487 must revisit. Alternative shorten J-M to 110 m, N at 1820, M at 1610, giving 220 m. Which?"

**Call, 12-30 (track lead): the route past M in `t5249_remove_platform_with_stopping_lines` part 5 is right. The rule gets no limit; the test's setup changes.**
With its eastbound platform gone, M is no station for the eastbound track (R14), so a train there may run on, turn at the track end and come back against the track to
the switch: that is R121 as written, at 40 km/h past 450 m (R73). Run on a straight double with the switch just before M and M's platform left only on the other track
(`artifacts/trainworld/scratch/track-lead/t8476/tail.mjs`): master sends the line back about 17 km against its track (1.7 trains/h); t8476 runs it 1.8 km past M instead
(10.2/h). With M never there it turns just past the switch (14.9/h), and T-8487 should bring that here too, since M then doesn't end that turn either. Until it lands the
run past M is as long as the track is: 5.8 km gave 4.4/h.

*The setup.* Add a built station N past M with platforms on both tracks of M-C, one the line doesn't stop at, its platforms starting less than 240 m from J (N at about 1800 m,
200 m long). A station with a platform on the train's own track ends both ways of turning, so A-B should have no way after this task and after T-8487. In the straight scene N kept
the line from running past M; the test itself has not been run with it. Every assertion stays. The comment's reason changes to N; "one-way eastbound so trains cannot turn past M" was
never the reason, M's platform was. If A-B still gets a route with N there, stop and ask me with the route.

**Call made mid-build, 12-30 17:08 (orchestrator, to t8476):** The Opus review found one case the change itself makes possible; the track lead wrote the mend at the top of notes/T-8476-plan.md on master (92eda72ba). Follow it as written.  In short: (1) on built track a station ends the walk only where its platform for that track is constructed, sharing one question with `waits_on_stop` (net/cycle.rs), the track found with `key_track`. (2) `turned_past` (wasm/links.rs) also counts a built station when the act lays one of its planned platforms. (3) Both station panel edits go through `commit_station_relay`, so platforms added in the panel plan the crossover the line will need.  Add test case (f) from the plan. No other case's expected result changes; if one does, stop and ask. Shunts are left alone (T-8487).  Then: the regression by filter, the edit reach count on the typical save (at most 1% more), compile check, WASM, gates, and report done. The full suite, edit-work and held-saves run at the landing. The cores are full: one run at a time.

**Call made mid-build, 12-30 17:58 (orchestrator, to t8476):** Opus's look at your mend: C:\Users\anita\projects\maps\artifacts\trainworld\review\t8476-T-8476-final-20261230175535291488-opus.md (FIX 1); everything else in it is right. Check the finding in the code, then mend it: taking a planned platform away again (or dragging it to another track) on a built station leaves behind the crossover that was planned for it, and Construct all then builds and charges for it. In commit_platform_edit collect waits_for over the home piece's lines before the edit and pass it as old_xos, as run_move_nodes does for an unbuilt station; in apply_removal (wasm/links.rs) also count a station with planned platforms (has_blueprint_platforms). Only automatic, unbuilt crossovers that no line uses or waits for may go: one the player drew or another line needs stays. Test: planned platforms added, then removed, once per platform in the panel and once with remove_station; no unbuilt crossover is left and the line still runs; it must fail without the mend. Also the drag to another track if it is the same path. No other expected result changes; if one does, stop and ask. The tree is rebased onto today's master with your work committed as WIP: don't rebase (I do it again after t8418 lands, which also changes net/cycle.rs). Then the regression by filter, the turnback and platform panel tests, compile check, WASM, gates. No full suite, edit-work or held saves: the landing runs them. Anita waits for this one. Claim cores with --min 2. End with Fate: done.

**Call made mid-build, 12-30 18:13 (orchestrator, answering t8476's question 1):** Change the setup: U gets a platform on the walked track, so the test keeps asking what it was written for (an unbuilt station ahead on the train's own track), with every assertion and the shunt code as they are. The old setup's case, U only on the other track, is now the rule of this task: make sure t8476_turn_beside_another_pair holds it, and say so in the report with the setup change. If a second old test turns out to depend on a station on other tracks, stop and list them together. Question: "T-8476 cleanup regression red then green in all three cases. Filter turn failed only t7359_planned_cycle_past_agrees_with_search at turns_tests.rs:2073. t7359_shunt_before_an_unbuilt_station expects stub_move_past true though U has a platform only on the other track. New rule gives false. I propose changing only setup so U serves the walked track (or add a farther unbuilt station serving it), keeping all assertions and shunt code. Alternatively change the obsolete assertion and its dependent paths_past case. Which do you want?"

**Call made mid-build, 12-30 18:15 (orchestrator, answering t8476's question 2):** Yes to that setup, on one condition read from the code first: with U on both tracks at its old place, would master also leave the first leg unmarked, for the same reason (the shorter walk to U offers the same move)? If yes, the old assertion only ever held because U stood on the other track, which is what this task takes away: use your new setup, keep all assertions, and write that sentence in the notes and the report. If master would mark it, your tree changes the shunt mark itself, which is outside this task: stop and report the difference. Question: "T7359 same assertion still fails with U on both tracks. stubturn.rs 249-255 removes the mark because the shorter walk ending at U offers the same move unmarked. With or without a platform U alone cannot mark the first leg. I propose keep U on both tracks but at 4900 (>450 m past X), draw a blueprint crossover on the walk at 4500 to 4610 after the short shunt so both walks pass an unbuilt single, keeping all asserts. Alternative remove obsolete B/D subcase or change asserts. Approve setup?"

**Mend after the Opus review, 12-30 (track lead, to t8476).** Finding 1 is right, checked in the tree's code: `station_ends_walk` asks whether the *station* is
built, so platforms only planned on a built West end the walk at once and a running line loses its turn before Construct. That breaks R33 ("a built line keeps its
route until they are constructed"). R14 and R121 keep their words. The rule: **on built track a station ends the walk only where its platform for that track is
constructed. A planned platform is to that track what an unbuilt station is: it offers its own turn, is marked, and the walk goes on.**

1. One question per track, taken out of `waits_on_stop` (`net/cycle.rs` 1769), which already asks it: does a stop at station `n`, side, track `t` wait for
   Construct: `!station_built(n) || has_blueprint_platforms(n) && stop_point_as(n, side, t, true).is_none()`. `waits_on_stop` calls it with its `entry_track`,
   `stubturn.rs` `station_ends_walk(p)` with **`key_track`**: `!entry_built(p) || !that`. Don't call `waits_on_stop` itself from the walk: for a track run against its
   way `entry_track` reads the stored turns, which this walk is still making. `at_station`, `stub_end`, the `Passed::Station` mark and `wasm/reach.rs` follow, and it
   agrees with `stops_all_stubs`. `stop_point_as(.., true)` alone is not enough: platforms of a wholly unbuilt station don't carry the blueprint flag.
2. `wasm/links.rs` `turned_past`: a station op also counts where the station is built already and the op lays one of its planned platforms: a platform that is
   `face_blueprint` in the network and, on the same piece and key, no longer is in `d`. Not every op on a station that has planned platforms. Same `Passed::Station(node)`.
3. `wasm/platpic.rs`: platforms can also be added from the station panel (`add_station_platform`, and `move_platform` through `run_station_platform_edit` in
   `onetrack.rs`), and that way never plans the crossover the line will need. Seen on master with a planned West: added by a click, a crossover is planned at 308 to
   366 m and Construct keeps the line; added in the panel, none is planned and Construct breaks the line (`LinePath`). Commit both through `commit_station_relay`
   with the home piece as `touched`, as `stations.rs` 851 does; the charged ones keep their `commit`.

*Test (f), in the same Rust test.* `manual(Some(750.0))`: West built on the other pair, the line running and turning at the drawn crossover at 1100. Then
`set_auto_crossovers(true)` and `auto_turnbacks = true`. Once with the platforms added by `place(&mut a, 750.0, -14.0, "West")` (it joins the built West: same node), once with
`add_station_platform` on the keys of slots 2 and 3:
- planned: `has_blueprint_platforms(west)`, the line is constructed, not broken, `check_line` is ok, and one more crossover is planned, between East and West;
- constructed with `a.construct(&[], &[west])`, not `construct_all`, which builds every crossover anyway and would not test step 2: 0, the same three hold, and that
  crossover is built;
- removed with `remove_station(west)`: 0, and the same three hold.
And once with both switches off, planned only: the line keeps its turn. (Constructed with them off it breaks, as with a whole new station today; don't assert it.)
I ran these positions on master with a wholly planned West, where all of it holds for the click; the case itself needs your build. If the click or the panel plans no
crossover, stop and report. No expected result of the other cases changes.

*Then:* the regression by filter, and the edit count again on the typical save, since each station on a walk is asked one question more; the 1% limit stays.

*Shunts* (finding 2): left alone here, they are T-8487.

**Call made mid-build, 12-30 16:52 (orchestrator, to t8476):** The West refusal is the test's setup, found by the track lead. In `manual()`, replace `a.set_auto_crossovers(false);` with `auto_off(&mut a);` (wasm/tests/util.rs, beside `draw_xo`; import it from there). In Rust tests `set_auto_crossovers(false)` leaves auto turnbacks on, so a fourth crossover was laid beside East at 308 to 366 m and West had to push it aside. In the game the setting turns both off.  Nothing else in the scene, and nothing the test expects, changes. The track lead ran the setup on master's WASM: all placements and Construct succeed with both off.  Then finish: the regression by filter, the plan's remaining checks (notes/T-8476-plan.md), the gates, and report done. The cores are full: one run at a time. `held-saves.mjs` is run at the landing, not by you.

**Answer to the builder, 12-30:** `t8476_turn_beside_another_pair` can't place West because `set_auto_crossovers(false)` leaves `auto_turnbacks` on in Rust tests, so the line lays a fourth crossover at 308 to 366 m, under West's platform. Use `auto_off(&mut a)` in `manual()`. Expectations stay.

Track lead, 2026-12-30, from Anita's Mumbai save. **Second version, 15:30, after `T-8476-check.md`:** all its points are taken in; what changed is listed at the end. Read and replayed on her save; the fix itself is not built or tried. In the next update, no hotfix (hers 12-30: "next update").

## Her words and what happens

"this fairly simple situation where i have a quad track and want to run on a line on the eastern two tracks, it's unable to turn the trains at the last station. i tried building a manual crossover and after that it also didnt work."

Quad laid ABAB, 300 m platforms, the track ends 3 m past them. Kalbadevi (24) is on slots 2 and 3, Khadak (25) on slots 0 and 1, both at 153 m on piece 0. Line 2 ends at Kalbadevi: "can't turn back", with her own crossover built too. With Khadak removed it works.
The other station need not be at the same spot. On a fresh quad (`artifacts/trainworld/scratch/track-lead/mumbai/scratch_quad.mjs`), the line's last stop on the east pair at 153 m:

| West station at | Built after the line's | Built before it |
|---|---|---|
| 153 m, same spot | can't turn back | works |
| 203 m and 303 m | can't turn back | can't turn back |
| 700 m | works | works |

It is in the live game (0.5.2.1 has this code word for word; run on a build of 12-26) and dates from T-5415 (12-03). With the west station at 700 m, 3, 10 and 18 km the line's figures are the same as without it.

## The rule

**A station without a platform on a track is no station at all for that track** (R14: each platform serves the tracks it touches). No exception and no distance cap. R121 keeps its words.

## The change

1. `stubturn.rs` `at_station(p)`: also asks that `stop_point` finds a platform for `p`'s side and track (what `stub_end` works out as `stops`). `starts_anew` and `wasm/reach.rs` read it, so the run rule follows; without that the way out of Kalbadevi is refused at Khadak (`Owes`).
2. `stub_end(p)`: the station branch is entered only where the station serves the track. Any other node, a station on other tracks included, falls through to today's last lines (`let end = self.turn_end(n); (end, !end || self.port_count(n) != 1)`), so a track end there keeps its turn.
3. The walk (`if self.platform_len(n) > 0 { stations.push(..) }`): push `Passed::Station` only for a station that serves the track. An unbuilt station on other tracks marks nothing, so running lines keep their turn (R33).
4. `net/propose.rs` `build_cands`: `bounded(n)` counts a station only if it has a platform on `t1` or `t2` (`slot_has_platform`), so it moves inside the `t2` loop. Today the stretch between two stations at one spot has no length and both ends count, so `room` is 0 and no crossover is proposed. With one end not counted, `corridor_run` gives the room, and `turn_has_spot` still asks for a real spot.
5. `net/paths.rs` `stub_reach` and `stations_between`: a walk now goes past more stations, so the search back must too. A built station counts only if **every** track of the piece it is reached over has a platform there (`slot_has_platform(.., built_only: true)` for each slot): then any walk on that piece ends at it. Else it counts as none. This only ever takes in more. The assert in `derive.rs` (stored turns against compiled ones) is the check that it is enough.
6. The file's header: "the first station (R where the track has a platform)" becomes the first station with a platform on the track; `stub_reach`'s comment likewise.

Left alone: shunts still stop at a station on other tracks (`shunt.rs` 287 and 342, `net/steps.rs` 109, `net/cycle.rs` 1712): T-8487. `far_cand` stops at a node station on any track. Only old saves have node stations (none is built since 12-18), and stopping there only withholds a proposal. `turn_has_spot`, `xo_room` and `anchor_obstacle` already ask which slots a station is on. `turn_point` is right as it is: `platform_turn` asks for the track.

## Tests

One Rust test in `wasm/stubturn_tests.rs`, named on row R121's test column (no other change to that row): a quad laid the game's way, 300 m platforms, the line's last stop 3 m from the track's end.
- (a) West station at the same spot, at +50 m and at +150 m, each built before and after the line's: with automatic crossovers on and none built, a round trip and the same number of planned crossovers as without the west station. If the +150 m case plans none for lack of a spot within `THROAT_MAX_M`, stop and report the metres.
- (b) The same spot, one crossover per pair built first, automatic crossovers off: a round trip.
- (c) West station still a blueprint, the line running: it keeps its turn, before and after Construct.
- (d) Still refused: a station with platforms on the line's own tracks between the crossover and the last stop ends the walk.
- (e) Edits: with two west stations between the crossover and the line's stop, move or delete the stop, then the crossover; `derive.rs`'s assert must hold.

Then in the tree: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, `agent_cargo.py wasm`, and `node trainworld/checks/edit-work.mjs <tree> --saves typical`, then `--saves big` before the report.
Her save, optional: copy `mumbai/khadak.mjs` and `term1229/open.mjs` from `artifacts/trainworld/scratch/track-lead/` into the tree's own scratch folder, fix the import, and run with `WASM=<tree's track WASM folder>`; "removed nothing" must give no issue in all four rows.
`node trainworld/checks/held-saves.mjs --new <tree's track WASM folder>` doesn't start by itself for this file, so it is run by name, once, about 10 minutes: the orchestrator's, at landing. The same command with `--new trainworld/app/src/wasm/track` gives master's result. Only failures master doesn't have count.

## Stop and report

- A running line that loses its way, gets longer or loses trains: the line and the station. (A train that ran against a track's way past a station on other tracks started anew there; now it doesn't.)
- Edit work over 1% more on either save: the count, and how many pieces `stub_reach` returns before and after. Don't add a cap; the answer comes from me.

Changelog: one item (trains turn back at a station on two of four tracks when another station is near it on the other two). No string or wiki.
Astra or Opus. Before T-8371 L1.

## Changed from the first version

The 450 m cap past such a station is dropped: with two stations at one spot over 450 m out, it made the building order decide, and an unbuilt station could take a running line's turn. New: `build_cands`, `stub_reach`, the fall through to `turn_end`, tests (c) to (e), and commands a worker may run.

## Settled after the second check (12-30, orchestrator)
- **First step: count `stub_reach`'s pieces** on the typical and the big save, before and after its change alone. If edit work grows over 1%, keep the reach per track
  (a station still stops the tracks it serves) instead of dropping stations as a bound, and count again. Still over 1%: stop and report.
- Pass the reached piece `p`, not `e`, in the loop branch, and keep the `station_built(m)` guard beside the platform question.
- `khadak.mjs`: set the WASM folder inside your scratch copy of `open.mjs`; no environment prefix.
