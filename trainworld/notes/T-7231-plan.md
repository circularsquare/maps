# T-7231 plan: an unbuilt station on built track leaves it uncut for trains (landing 11b of 12)

**Call made mid-build, 12-20 23:36 (orchestrator, to t7319):** Heads-up: quick reads of your plan raised points it may have missed (notes/T-7319-read-readers.md and T-7319-read-saves.md in the main tree). A planner is checking them now and you will get the settled version in about 15 minutes. Until then build the parts that don't depend on it: the failing tests for the three cases on master, stub_walk and merge_stub_parts, shunt_next and shunt_walk. Leave relay_station_ops, turn_point and far_turn_run until the message comes.

**Call made mid-build, 12-20 23:47 (orchestrator, to t7319):** The plan is settled: read the section "Settled 12-20 after three quick reads (for t7319)" at the top of landing 11b0 in C:\Users\anita\projects\maps\trainworld\notes\T-7231-plan.md (the main tree's copy; your tree's is older). Build relay_station_ops, turn_point and far_turn_run as it says, with its tests. In short: a new lay_ahead lays the blueprint crossover for running lines without writing the line; unneeded_turnbacks is the one owner of whether a crossover is still wanted; turnless and the old-save check ask platform_turn; push_shunt_legs and far_turn_run go by piece and part. Nothing new is stored. You may change the extra functions it names. If the work passes about 120 minutes, first leave out the reroute on load (its point 3) and say so in your report. R33's wording stays exactly as approved.

**Call made mid-build, 12-20 23:55 (orchestrator, to t7319):** Heads-up, nothing to do: t7227 also changes stub_for_walk and the use lines in stubturn.rs. You land first and it rebases onto you, so carry on as planned and leave stub_for_walk to it unless your plan needs it; if it does, say so in your report.

**Call made mid-build, 12-21 01:19 (orchestrator, to t7319):** Two code reads of your diff finished: artifacts/trainworld/review/t7319-helium-readers.md (two findings) and t7319-helium-leftovers.md (none). They are leads, not confirmed. (1) droppable in wasm/turns.rs ignores the waiting crossovers, so a planned line running over a running line's laid-ahead crossover may offer it for removal and drop it. (2) reroute_against_ways in wasm/saves.rs checks unbuilt_turn against net.line_stops(l), where check_route_with uses each run's own stops. Follow each in the code from the player's click. Fix the real ones at the shared rule: one answer to 'who still wants this crossover' that droppable, unneeded_turnbacks, remove_line and apply_removal all read, and one source for a run's stops. For one that isn't real, say in one line what in the code prevents it. No rule or refusal changes. Report which were real, what you changed, and the tests run. The main review comes after your report.

**Call made mid-build, 12-21 02:50 (orchestrator, to t7319):** Good progress: 7 of the 9 new tests pass. Stop rerunning the last two (t7319_lengthen_over_waited_crossover, t7319_no_room_past_blueprint_station) and stop moving their fixtures. End your run now with a report: what each expects, what it gets, the layouts you tried with the result of each, and your read of whether the test or the code is wrong. Leave both tests as they stand, change no expectation, and say which parts of the design are written and which aren't. Fate: left. A diagnosis on another model comes next, then you or a fresh worker finishes.

**Call made mid-build, 12-21 03:36 (orchestrator, to t7319c):** Two Helium reads of your code found five things: artifacts/trainworld/review/t7319-helium2-readers.md (3) and t7319-helium2-leftovers.md (2). Check each against the code and fix the ones that hold up at the shared rule, not case by case: via_slot in wasm/vias.rs, Frozen::capture and rederive_ops in world/impact.rs, and the search limit in quickest_runs (wasm/order_table.rs) should all rank with RouteCost. For rederive_ops: a line on a past turn takes a real turn as soon as one exists, since past ranks after every other route. Then search once more for any cost_s, cycle_cost or cycle_s compared, minimised or used as a limit outside RouteCost, and list in notes/T-7319.md each place you leave alone and why. Add one test for the drawn crossover case (planned line past a blueprint station, crossover drawn by the player, line moves onto it). The leftovers: droppable and droppable_crossovers back to &self, and the old handoff notes in notes/T-7319.md out. Then stop at Code written again, own tests passing and agent_cargo.py check clean: the Opus review comes next, before the full suite and any rebase.

**Call made mid-build, 12-21 04:23 (orchestrator, to t7319c):** Second Opus review: artifacts/trainworld/review/t7319-opus-review2.md. The model holds and nothing from the first version is left; it found two wrong answers to 'who wants this crossover'. Check each finding against the code first. The calls, which win over the design where they differ: (1) ACCEPTED: in relay_broken only a constructed line keeps its path; a planned line moves onto the crossover laid for it at once (Anita 12-20: new and planned lines use automatic crossovers right away). (2) ACCEPTED: asking who uses a crossover looks at the line's scissors in both views, in crossover_users, so a running line's blueprint Terminal leg counts as used by droppable, line_parts and the cleanup when leaving Edit stops. (3) ACCEPTED: constructing a station alone, or a line that stops there, also constructs the crossovers that running lines would wait for (what waits_for names) and its quote includes them, so that Construct never stops a running line. One place decides it, for the quote and for the act. The one rule behind all three: an unbuilt crossover belongs to every line it was laid for; a planned line runs over it now, a running line waits for it, no cleanup deletes it while either holds, and constructing whatever makes a running line need it brings it along. (4) Fix turn_offers, resplit_routed and HopTable::hop so no choice of route goes by seconds alone or by a stored past time under a raised limit. (5) Fold paths_past and rests_on_unbuilt into one function. Add one test each for 1, 2 and 3, in the review's own steps. Then STOP at Code written again, with agent_cargo.py test t7319 and check passing: a short review of only what this adds comes before the rebase and the full suite. Say in the report if any of the three needed more than its one place.

**Call made mid-build, 12-21 04:36 (orchestrator, to t7319c):** Third review (short): artifacts/trainworld/review/t7319-opus-review3.md. Items 1 to 5 are right in their place; two gaps remain. Check each against the code first. (1) ACCEPTED: every planned line resting on an unbuilt station moves onto the crossover already laid, not only the first one: the review's fix at lay_line's force and planned_cycle_ok. (2) ACCEPTED, narrowing the earlier call 2: for a constructed line, the Planned view counts a Terminal leg only where the AsBuilt view finds none, so legs laid for a blueprint station go when it is deleted or moved and are never built or charged for nothing. (3) is not yours: a running line sent onto blueprint track at Construct becomes its own task. Before coding, list every way a line can come to rest on, or leave, an unbuilt crossover (place, move, lengthen, delete the station; add, delete, reroute a line; delete the crossover; undo; construct one, construct all) and say for each, in notes/T-7319.md, which function moves the line and which one decides whether the crossover is still wanted; fix any row with no answer at the same two owners. Tests: two planned lines, then delete the first, then Construct all; Mid placed and deleted at a Terminal with both legs built. Then STOP at Code written with agent_cargo.py test t7319 and check passing. If a row can't be answered without a third owner, stop and say so instead: then the crossover should store the lines it was laid for, which is a design question.

**Call made mid-build, 12-21 04:48 (orchestrator, to t7319c):** Fourth review: artifacts/trainworld/review/t7319-opus-review4.md, PASS WITH FIXES. Your ownership table did its job, thank you; deriving stays, nothing is stored. Do its three fixes, each checked against the code first: (1) waits_for answers per end: a crossover counts only at an end where the line's own turn passes an unbuilt station (test: a running line, a blueprint station near each end, delete one: its crossover goes, the other stays, and constructing the first builds only its own); (2) Construct all brings the waiting crossover too, even with its row switched off, quote and act alike (drop the !all guard; test it); (3) taking Terminal off cleans up waiting legs, as deleting a line does. Finding 4 is not yours, it goes to T-7334. Add the missing rows to the table in notes/T-7319.md. No further review of the whole is planned, so then go straight on to the closing steps: node trainworld/checks/agent-tree.mjs rebase t7319 (master now has T-7192, T-7219, T-7287, T-7294 and T-7331; T-7219 and T-7287 changed world/load.rs, T-7294 removed set_empty_frame and the old frames; keep both intents, and stop if a conflict needs a rule decision), the full suite, wasm, held saves (a changed route is reported, never re-pinned), typecheck and gates. Add the changelog item: track, --fix, 'Placing a blueprint station no longer stops trains that turn back past it.' R33's wording is already approved; list any track rule row you changed, old and new. End with Fate: done.

Written 12-20 against master 394f88bcd by p7231 (Opus, read-only). Nothing built, run or measured. Design: notes/edit-independent-of-save-size-2026-12-14.md section 2.
Paths are under `trainworld/sim/src/track/` unless they say otherwise.

**Revised 12-20 after the plan check** (notes/T-7231-check.md, Neon, PASS WITH FIXES). All its gaps are right and folded in. The old riskiest assumption (no running line turns at an unbuilt station) is false on master, so a new first landing, 11b0, makes it true.

**At the top**
- **A bug players can meet today, found by the check: placing a blueprint station can stop a running line at once, before Construct.** See 11b0. It can be fixed apart from the rest.
- **R33's new wording is approved (Anita, 12-20 ~23:33: "blueprint station should ideally leave running lines alone yes."), so 11b0 (T-7319) can be built.** Before that: one rule's wording changes, R33, so 11b0 waited for her yes. Old and new are under 11b0. T-7311 doesn't depend on it; T-7312 onward does.
- **Five landings:** 11b0 (T-7319, 120 min), 11b1 T-7311 (75), 11b2a T-7312 (75), 11b2b (new id, 85), 11b3 T-7231 (80). No save level, no old-save conversion, no limit on stations per piece, no new refusal.
- **Differs from T-6566-plan.md's sketch**, which made unbuilt stations windows of a piece like blueprint nodes. That needs wider path fields, a save level, converted planned lines and every "does this path pass station S" reader changed. This plan leaves stored paths as they are and changes what trains read.
- No goal gets less true.

## What makes the click slow on master (read, not measured)
1. `recut` (derived.rs) cuts every track of the piece, `derive_with` puts that built piece on `built_moved`, so `trains_read` is true.
2. `anchor_plan` renames the path of every line on the piece (`carry_lines`), one whole `Op::Line` each. `write_line_with_service` sees another path, so each running line is on `built_lines`, and `paths_changed` rebuilds the whole edge-to-line index.
3. Even with 1 and 2 gone, `services_begin` rebuilds every line on a `moved` piece (`lines_touched_with`) and the capacity around it (`cap_dirty` is true for any touched station).
4. `trains_read` also asks `lines_ending_over(anchors_covering_with(moved))`: a running line that ends near a recut piece counts.

T-6559-plan.md has the only figures: on NYC a station on built track took 28 ms to answer plus 19 ms of train work, on blueprint track 19 + 19.

## Simplest model and invariant
**I-11b: an unbuilt station never affects a running line. Only a built station cuts track for trains, and only a built one gives a line a place to turn that it doesn't stop at. Paths are cut at every station, as today; a running line's run is its path with the two parts beside each unbuilt station put back together.**
- **Stored: nothing new.** The cut list (`DerivedEdges::cuts`) gains one bit, "its station is built", read from the station record when the cut is made.
- **Two sets of parts, one owner (`derive_parts`).** Trains' parts lie between built cuts and take their ids exactly as today (the track's own id first, then `owned`), so placing an unbuilt station changes no id, length or time a run or capacity holds. Path parts lie between all cuts.
  - A path part that equals a trains' part *is* that part, with the same id. Only where an unbuilt station lies inside a trains' part do the path parts get extra ids of their own.
  - A whole piece with only unbuilt stations stays "whole" for trains (`d_window`'s third value), so its runs equal an uncut piece's bit for bit.
- **One place joins them: `Network::train_path(path)`** (derived.rs), called by `build_run` for a running line only. Planned lines keep path parts, since they stop at unbuilt stations.
- **Its name in a path entry:** a trains' part with an unbuilt station inside has no path part number, so its entry carries a mark. The mark is a new top bit **inside the part field** (`part_field`, 16 bits to 17; the piece moves up one bit, and the entry has 16 to spare). So everything that copies the field keeps it without a change: `with_field`, `with_piece`, `with_key`, `flip`, `reverse_entry`, `partner_entry`, `shunt_back`, `app_order`. `with_part` and `with_span` name a path part and so clear it, on purpose. It lives only in runs: never stored on a line, searched or saved (`read` in save/decode.rs keeps its bound of 65,536).
- **Which stations:** every unbuilt station inside a piece (an anchor), whatever the piece, switched off or not. A piece built alone under one (R78) needs no flip. Unbuilt stations at a joint make no cut, so they are unchanged.
- **Past 15 stations on one piece: nothing happens.** The 15 limit is the path window's 4-bit field, which this plan never uses for stations. The limit stays today's 256 parts per piece (`entry_part`).
- **Old saves, save level:** paths are saved with the numbering they have now, and the built bit is on the station. Runs aren't saved. No level.
- **Why nothing simpler works:**
  - Only skip the train work and keep one numbering: runs would name parts that are now shorter, so trains would lose the track past the station.
  - Build the run on path parts and merge it afterwards: lengths are summed in another order and differ in the last bits, so `laid_afresh` fails; a shunt's length is measured per part.
  - Windows as for blueprint nodes: see the top. It would also save the renaming in 11b1, at about twice the landings and with saved data changed.

## Landings

**11b0, new task: a blueprint station leaves running lines alone (120 min).** First, on its own; needs nothing below. A fix.

**Settled 12-20 after three quick reads (for t7319):** where this differs from the text below, this wins. Read from master cfd65184c; nothing built.

1. **The blueprint crossover (real; the text below left it out).** `relay_broken` would move the running line onto it, and without that move `finalize_line_crossovers` (on leaving Edit stops and before some saves) would delete it. All in wasm/turns.rs unless named. Nothing new is stored.
   - **Laid at the click, line untouched.** `relay_station_ops`: note `line_constructed(l)` for each candidate before sketching. Sketch `ops` with each new station's `StationData.built` set to true (in the sketch only; `ops` itself is committed as it is). Lines that weren't constructed go through `relay_broken`, unchanged. Constructed ones go through a new `lay_ahead(l, laid)`: `terminal_scissors`, then `lay_input(.., built false, MidRun::UntilClosed, refuse false, ..)`, and **no `write_cycle_runs`**. Keep what it laid if `line_cycle_closes(l)`, else `unlay_to` the mark. Don't lay with `relay_broken` and filter `Op::Line` out afterwards: joining track also writes `Op::Line` to rename paths, and those must stay. At the commit the line stays where it is: only a crossover the player draws can move a valid line (`manual_xo`, world/impact.rs `affected_lines`).
   - **Kept until Construct: one rule, one owner.** New `unneeded_turnbacks(&mut self, xos) -> Vec<u32>`: the blueprint auto crossovers among `xos` that no line runs over (`is_crossover_used`) and that no running line is waiting for. Waiting is worked out when asked, by `waiting_crossovers`: take the constructed rail lines whose stored paths pass an unbuilt station; sketch those stations as built, in one sketch; for each of those lines where `runs_join` is now false, `write_cycle_runs(l, false, Some((&mut laid, &mut None)))` (with `None` it can't be unsketched); the crossovers those lines now use are the ones waited for; `unsketch_laid`. Return early, with no sketch, when every crossover in `xos` is used or none is an auto blueprint one.
   - **Callers.** `sketch_cleanup_turnbacks` drops `unneeded_turnbacks(old_xos)`, asked once before the first drop. `finalize_line_crossovers` (wasm/crossovers.rs) takes its `stale` list from the same function and drops it with `drop_turnback_ops`, so its cleaned count stays right. Its step 2 needs no change: a waited-for crossover is on no line's path, so it isn't built or charged early.
   - **Removed.** Undo of the placing: already right, station and crossover are one batch. Deleting the station: make `run_remove_line_turnbacks` (wasm/crossovers.rs) share its body as `run_and_clean(base_op, old_xos)` (sketch the op, clean up, commit both as one batch, fall back to the op alone). `apply_removal` (wasm/links.rs) calls it in place of `run_answered` with `waiting_crossovers()` read before the edit; `run_remove_line_turnbacks` adds the same list to the line's own crossovers. One undo brings back both. Anything else that ends the wait (the station moved, a second station needing another crossover) is swept by `finalize_line_crossovers`, as unused ones are today.
   - **At Construct** the line is routed again, runs over the crossover, and so it counts as used from then on.
   - **Cost:** no sketch at all unless an unused blueprint auto crossover exists. Then one sketch over the unbuilt stations that running lines pass.
   - **Tests**, on `stub_turned_fixture`, in `t7231_a_blueprint_station_leaves_running_lines_alone` or beside it: (a) after the click the line's path is as before, it runs, there is one new blueprint crossover, the station is still unbuilt and cash hasn't changed; (b) `finalize_line_crossovers(l)` twice, then save and load, and the crossover is still there, unbuilt; (c) deleting the station removes it, one undo brings both back, and undoing the placing removes both; (d) deleting the line removes it; (e) Construct all: the line runs over it; (f) an unused blueprint auto crossover nobody waits for is still cleaned up. In t7002's test look for the crossover among the live blueprint ones, not in `line_crossovers(l)`.

2. **`turnless` flips for a line ending at an unbuilt station on built track (saves 2, real; "Where a train may turn" below is wrong that the end is on the stop's own track).** net/validate.rs: move `turn_point`'s body today into `platform_turn(p)`. `turn_point(p)` = `platform_turn(p)`, except false where `unbuilt_ahead(p)` (the station at `p`'s end is unbuilt and `p`'s track is built) unless `turn_end`. **`turnless` asks `platform_turn`**, so its answer never changes. In `TurnState::reverse` the `platform_len(..) > 0` case also needs `!unbuilt_ahead(p)`. perdir.rs `match_lent`, net/cycle.rs and wasm/reach.rs keep asking `turn_point`. Test: a planned line ending at an unbuilt station on built double track: `turnless` is false before and after its Construct, the line isn't broken, and its round trip is the same.

3. **A saved running line that turns at an unbuilt station it doesn't stop at (saves 1, real but rare): route it again on load.** The held saves don't show it: loaded with the newest pinned build, 32 of the 40 have no running line whose outward run passes an unbuilt station (return runs weren't listed). The 8 not read are united-korea, game-day-324, polska and the five boblovespi New York saves; `held-saves.mjs` covers their routes at the landing. In wasm/saves.rs `reroute_against_ways`, also take a line where a reversal that must fall on a stop (`stop_reversals`, both stored paths) has `platform_turn(p) && !turn_point(p)` at a station that isn't one of its stops. The rest of that repair already does the job: routes it on existing track, joins its runs, `undo_worse`. No save level: no line can be saved like that after this landing. If no route is found it shows as broken, which is honest: it was turning at a platform that isn't there. A stub or shunt reversal at such a node loses a free turnaround and gets the time it has without the station; that is intended. Test: write such a path straight into a net with a one-way single terminus, save, load: the line runs and turns somewhere else. If that scene takes more than two tries to make, stop and report it.

4. **`ran_under_saved_rules` (saves 3, real, one word).** wasm/mend.rs: it describes the old rule, so it asks `platform_turn`, not `turn_point`. Without it an old save's stopped line could be missing from the load notice. No test of its own; `held-saves.mjs` covers the load.

5. **`stub_at`'s `push_shunt_legs` (readers 2, real).** stubturn.rs: `seen` holds `(path_edge, path_part)`, and the next step is checked by the same pair. Otherwise the leg past the cut is missing, `shunt_back` answers None, and the shunt breaks anyway. Test: the shunt scene with one-way double track (facing and trailing), the station inside the shunt.

6. **`far_turn_run`'s distance (readers 3, real).** shunt.rs: past the first leg `start` is where that part begins, not the piece's end: going forward the cut before it (else 0), going back the cut after it (else the piece length). `seen` goes by piece and part. Its callers need no change. Test: `far_turn_run` returns the same with and without an unbuilt station inside its reach, both directions.

7. **Readers 1 is finding 1 above. Undo: nothing missed**, and undo and redo of the click need no code.

- **What happens on master.** All three are read from the code; the first is also what existing tests expect.
  1. **Stub turn.** `stub_walk` (stubturn.rs:348) ends a wrong-way walk at any station, built or not. A line that turns by running against the track's way between a crossover and its end station loses that turn when a blueprint station goes between them. `t7002_no_room_leaves_the_line_broken` (wasm/tram_tests.rs:391, the assert at :402) places an unbuilt station on a constructed line and expects it broken. Where a crossover fits, `relay_station_ops` lays a blueprint one and moves the line onto it; `line_constructed` (net/paths.rs:174) then counts the line as planned.
  2. **Shunt.** `shunt_next` (shunt.rs:296) never goes past a cut. A line that reverses just past a switch is routed another way, or breaks, when a blueprint station stands within its shunt.
  3. **Turning at a platform that isn't there.** `turn_point` (net/validate.rs:755) asks `stop_point` with no built check, so a line whose end can't turn a train may turn at an unbuilt station it doesn't stop at. Placing the station doesn't move the line; its next reroute can. `built_only` wouldn't help: it checks a platform's blueprint mark, which an unbuilt station's platforms don't carry (T-6566).
- **Steps in play, for 1** (the shape of her Leeds line 14, T-7002): build double track with a station at each end and one crossover close to the far one; run a line between them, so trains turn at the first station by running back to that crossover. Place a blueprint station between the first station and the crossover. The trains stop on that click. If a crossover fits, one is added in blueprint and the line waits for Construct; if not, the line shows as broken.
- **Steps for 2:** a two-way single line with a single branch off it, and a line from the branch that reverses just past the switch. Place a blueprint station on the main line within a train length plus 40 m of the switch.
- **The fix, by place:**
  - stubturn.rs `stub_walk`: at an unbuilt station it still offers the walk that ends there (a planned line may stop and turn there) and also walks on through it, onto the next part of the same track or through the joint. Its "already on this piece" guard goes by part. `merge_stub_parts` keeps the longest slow stretch per entry, as it does for `wrong`.
  - shunt.rs `shunt_next`: at an unbuilt station's cut it goes on to the next part. `shunt_walk`'s and `far_turn_run`'s same-piece guards go by part. A shunt already runs over several pieces, so spans and lengths follow.
  - net/validate.rs `turn_point`, and the fresh-departure case in `TurnState::reverse`: an unbuilt station counts only where the entry's track is unbuilt too.
  - wasm/turns.rs `relay_station_ops`: it sketches the new station **as built**, so it still finds the lines that will need a crossover and lays it in blueprint, as today. The running line keeps its route, because nothing it uses changed.
- **At Construct** the station becomes real, the line is routed again, and it takes the crossover laid for it. Construct all builds both at once. Constructing the station alone leaves the line waiting for that crossover, which is what happens at the click today.
- **Rule change, for Anita before building.** R33 today says the opposite of the principle, in wording she approved with T-7002:
  - Old: "A touched line is routed again; a new station or platform lays the crossovers lines then need where they fit, else a line with no route is broken."
  - New (28 words): "A touched line is routed again; a new station or platform lays the crossovers lines then need, but a built line keeps its route until they are constructed."
  - The dropped ending is already in the page's opening ("any other edit that leaves the line with no route applies, and the line shows why it isn't running").
  - No row or goal states the principle today. Nearest: R78 "A station and its track are built and switched on or off separately"; goal Track 3 "Trains run only on the track you can see, and turn back only where that track lets them"; and docs/track-and-service.md, "blueprint drawn on from an end never moves a running line's turn there" (T-3541). No row is added.
- **Existing tests that flip, all three T-7002's** (her yes to R33 covers them; name old and new in the report):
  - `t7002_stop_between_stub_turned_stops_keeps_the_line`: the line also keeps running before Construct, and the blueprint crossover is built by Construct all, since the line's own Construct has nothing to build.
  - `t7002_no_room_leaves_the_line_broken` and `t7002_refused_relay_falls_back_to_station_alone`: not broken at the click; broken once the station is constructed.
- **Test** `t7231_a_blueprint_station_leaves_running_lines_alone`: on `stub_turned_fixture` (wasm/tests or tram_tests.rs) and the `her_r3` branch scene, a blueprint station inside the stub turn, inside the shunt and past the shunt: the line isn't broken, stays running, and its length and round trip are as before. A planned line that ends at the unbuilt station still turns there.
- Done when: that test passes, and no other test's expected result changes.

**11b1, T-7311: placing a station renumbers paths in one step (75 min).** Invisible. Doesn't need 11b0.
- world.rs `Op` gains `Op::Cut` and `Op::Uncut` (the piece, the cut's index, `before`), applied in place to each line's path and kept return by the `TrackRemap` rule that exists (`Cut`, `Uncut`). Each is the other's inverse.
  - `before` counts the blueprint nodes ahead of the station. `TrackRemap::Uncut` has no such field, so the delete path (wasm/links.rs:1332) works it out from the station's `anchor_of` chainage, by the rule `TrackRemap::anchor` uses, while the station is still there. Without it, undoing a delete puts windows on the wrong side of the cut.
- A renumbered line isn't an edited line: not on `touch.lines`, `built_lines` or `paths_changed`. Its flag is still checked, because `derive_with` checks lines on recut pieces.
- `anchor_plan` and the delete path in wasm/links.rs use them instead of `carry_lines`. The op sits after `prior` in the batch, so a line `prior` rewrites is renumbered too.
- Moving a station past another (`end_kept_op`) keeps `carry_lines`, since `trim_terminus` really edits lines there.
- Done when: placing and deleting give the same line paths as `carry_lines` did, and `touch.lines` holds no line that only passes.

**11b2a, T-7312: trains' parts exist beside path parts (75 min).** After 11b0 and 11b1. Invisible: no run uses them yet.
- derived.rs: the built bit in `recut`; both sets of parts in `derive_parts`; `train_path`, which gives each entry its trains' part and joins equal neighbours (so a reversal stays two entries); `d_of`, `d_path_entry`, `d_window`, `at_cut`, `from_cut` read a marked entry. net.rs: the mark.
- `derive_with`'s cfg(test) check gains: with no unbuilt station the two sets are the same ids; with one, the trains' parts equal those of a fresh build without it.
- Done when: that check holds through the whole suite and nothing else changes.

**11b2b, new task: running lines run on trains' parts (85 min).** After 11b2a. Invisible: every edit still owes what it owes today.
- **First 10 minutes, a check that 11b0 holds:** in `build_run` under cfg(test), assert that a running line's path never stops, ends or turns at an unbuilt station, and run the full suite. If it fires, stop and report the scene.
- service/build.rs `build_run`: a running line's path goes through `train_path`.
- **Where a marked entry meets something keyed by path parts, one helper gives its first or last path part** (derived.rs, `path_end`):
  - stubturn.rs, since after 11b0 a wrong-way leg can have an unbuilt station inside it: `entry_track`, `stub_move_ok`, `stub_shunt_in_ok`, `stub_shunt_out_ok`, `stub_shunt_in`, `stub_shunt_out`, `stub_w`, `stub_from`, `stub_turns_into`. `wrong_slow` joins the stretches of all its path parts (they touch). `stub_leg_d` compares trains' parts, since throat.rs:49 asks it with a run's id.
  - Entries out of the node tables are path parts: compile.rs `move_ok`, `turn_ok`, `cut_from`, `turns_into`; shunt.rs `shunt_span`, `steps_on_at`, `shunt_next`.
- throat.rs `to_first_stop` counts built cuts only (it sizes a running throat).
- wasm/related.rs names a run's track by piece and part, and compares running with planned lines: name it by the trains' part for both.
- Done when: its test passes, no held save's route moves, and no existing test's expected result changes.

**11b3, T-7231, title kept: an unbuilt station on built track leaves it uncut (80 min).** After 11b2b.
- net/derive.rs `derive_with`: a recut piece whose built cuts are unchanged goes on a new `Derived::plan_cut`, not on `built_moved` or `moved`. The stations it adds to `nodes` only because of such a piece go on `Derived::plan_nodes`. `merge_derived` (world/reroute.rs) carries both; a piece or node that either half really touched leaves them.
- **One owner for what the train work reads:** `Derived::train_edges()`, `train_rails()` and `train_nodes()` give `edges`, `rails` and `nodes` without `plan_cut` and `plan_nodes`. world/history.rs uses them everywhere it hands a derive to services:
  - `lines_touched_with`: `back_watch` and `back_over` take `train_edges()`. With `der.edges` they bring back every running line whose return runs over the piece. It adds the lines on `plan_cut` pieces that aren't running, and no others.
  - `services_begin`: `update_scoped` gets `train_edges()`, `train_rails()` and nodes from `train_nodes()` plus `t.built_nodes`.
  - `services_weekend`: `mirror_weekend` gets the same three.
  - `cap_dirty` asks `t.built_nodes` where it asks `t.stations`. Not `station_built(n)`: a deleted built station reads as unbuilt by then, while `set_station` has put it on `built_nodes`.
  - `back_watch` still returns lines that stop beside a one-way platform (`line_beside`) after any edit, as on empty track.
- `trains_read` needs no new case: 1, 2 and 4 above go away with their lists.
- Undo and redo of the click go through `step_local` by themselves, since `Rates::local` is now true.
- Construct sets the built bit, `recut` sees a changed built cut, and the trains are worked out then, as today.
- Done when: its test passes and the bench pair below holds.

## Readers, from a search (owner)
**The cut list** (owner `recut`):
- `cuts_of`: derived.rs:123, :141, :214, :306, :317, :326, :337, :347, :354; shunt.rs:215, :246; wasm/gap.rs:844; wasm/polylines.rs:205, :212, :1137; wasm/stations.rs:25, :1347. All read paths or places: every cut, unchanged. **throat.rs:77** is the one that sizes trains' track: built cuts.
- `stops_cut_on`: legacy.rs:397; net/derive.rs:156, :159; net/move_plan.rs:71; net/paths.rs:143; net/spread/readers.rs:75; net/stations.rs:507, :1526, :1558; wasm/gap.rs:591; wasm/kept.rs:241, :246; wasm/move_plan.rs:84, :330, :499; wasm/route_search.rs:375; ways.rs:185; world/ops.rs:1193; world/remap.rs:26; world/reroute.rs:325. They ask which stations stand on a piece: unchanged. ways.rs:185 can turn an automatic single's way; that is a real change and lands on `d.ways` as today.
- `cut_at`: net/cycle.rs:663, :1514; net/validate.rs:765; wasm/links.rs:1332; wasm/order_table.rs:40; wasm/stations.rs:1375. Searches and edits, on path parts: unchanged.
- `enter_part`, `part_nodes`, `at_cut`, `from_cut`: compile.rs:546, :1278, :1297, :1313, :1332, :1454; net/cycle.rs:661; net/propose.rs:243; net/store.rs:1044, :1046; net/validate.rs:767; perdir.rs:212, :221; shunt.rs:290, :296; stubturn.rs:218; wasm/order_table.rs:45; wasm/polylines.rs:221. Those a run reaches (compile, store, perdir, shunt) take a marked entry through derived.rs.
- `anchor_of` (about 110 places): the station's piece and chainage, from its record. Not a cut, unchanged.

**A run's parts** (owner `derive_parts`; ids stay valid, so readers by id need nothing). All of these are 11b2b's:
- Built from a path: service/build.rs:88-91 (`build_run`). Also wasm/polylines.rs:370 (a line with no run): stays on path parts.
- Back to a path entry (`d_path_entry`, `piece_path`), checked against a marked entry: derived.rs:531, :562, :567, :575; capacity.rs:1236; service/build.rs:578; wasm/crossovers.rs:1294; wasm/demand.rs:201; wasm/kept.rs:351; wasm/lines.rs:889, :1787; wasm/platpic.rs:528; wasm/polylines.rs:280, :320, :1082, :1214; wasm/related.rs:40; wasm/runrows.rs:172, :184, :220; wasm/snapshot.rs:458.
- `d_of_piece` (capacity.rs:1769): follows trains' parts only.
- `run.nodes` no longer names an unbuilt station a running train passes: capacity.rs:674, :1077; overtake.rs:146-258; service/eras.rs:44, :100-112; wasm/demand.rs:190; wasm/kept.rs:347; wasm/platpic.rs:505; wasm/related.rs:15, :100, :107; wasm/service.rs:315, :650-671; wasm/snapshot.rs:502. The worker checks platpic.rs:505 and service.rs:671 first: if either lists a passing line at an unbuilt station, it reads the line's path instead, so the player sees what she sees today.

**Where a train may turn** (11b0): `turn_point`: net/cycle.rs:982, net/validate.rs `reverse`, `turnless`. `stub_walk`: stubturn.rs `stub_at`, `stub_walks_at`. `shunt_next`: shunt.rs `far_turn_run`, `shunt_walk`, `shunt_span`, stubturn.rs `stub_at`. `relay_station_ops`: wasm/stations.rs:834. `turnless` keeps its answer because it asks `platform_turn` (11b0, settled point 2). Also `turn_point`: net/cycle.rs:959, perdir.rs:288, wasm/reach.rs:36; wasm/mend.rs:79 asks `platform_turn`.

**What is touched:** `recut_only`: net/derive.rs:214, :272, :374; service/build.rs:1057; world/history.rs:1662; world/reroute.rs:655-663. `built_moved`: net/derive.rs:248, :258, :303; world/history.rs:1094; world/reroute.rs:669. `TrackRemap::anchor`/`Uncut` producers: wasm/stations.rs:1043, :1379-1380; wasm/links.rs:1334.

## What this shares with other work
- **T-7227 (blueprint crossovers): nothing to wait for and nothing structural to reuse.** Its `cut_at` in wasm/draw.rs cuts a host at blueprint nodes; ours is a different cut. Reused: the `line_and_blueprint` fixture and its test pattern (owes nothing, then Construct equals the twin). Blueprint nodes keep their windows inside path parts, and `Op::Cut` keeps `before` for them. Both add tests to answer_tests.rs.
- **Trees yet to land** (files in common, and the functions where they meet). 11b1 starts after T-7286 lands, 11b3 after T-7219, T-4484 and T-4485. 11b0 shares net/validate.rs and wasm/tram_tests.rs with T-4484 and T-4485. T-7237's landings (T-7313 to T-7317) work in world/history.rs and capacity after 11b3's functions; whichever lands second rebases. The rest is a rebase at most:

| Tree | Shared files | Same function |
|---|---|---|
| t7286 | net.rs, net/store.rs, wasm/links.rs | `post_split_removal_ops` (11b1) |
| t7219 (carries t7286) | the same, and net/derive.rs | `post_split_removal_ops`, `derive_with` (11b1, 11b3) |
| t4484, t4485 | net/derive.rs, net.rs, net/edit.rs, net/validate.rs, world/history.rs, world/ops.rs, wasm/tram_tests.rs | `derive_with` (11b3) |
| t7288 | wasm/stations.rs, wasm/links.rs, net.rs, net/store.rs, net/edit.rs | none found |
| t7192 | service/build.rs | none (`update_from`, ours is `build_run`) |
| t7287 | net.rs | not checked by function |
| t7294 | wasm/related.rs, net/store.rs, answer_tests.rs | not checked by function |

  Most also edit docs/track-and-service.md or docs/track-rules.md. derived.rs, compile.rs, shunt.rs, stubturn.rs, throat.rs, wasm/turns.rs and world/remap.rs are in none of them.

## Deletes
- 11b0: none. 11b1: `anchor_plan`'s and the delete path's `carry_lines` calls. 11b2a, 11b2b: none; there is no old model beside the new one, since trains' parts take over the ids runs already use. 11b3: the "recut pieces are built changes" line in `derive_with`.

## What the player will see
- **11b0:** placing a blueprint station no longer stops or reroutes a running line. If the line will need a new crossover once the station is built, it still appears in blueprint at the click, and the trains keep their old turn until Construct. A line that will have nowhere to turn breaks at Construct, not before. Changelog (area track, fix): "Placing a blueprint station no longer stops trains that turn back past it."
- 11b1, 11b2a, 11b2b: nothing.
- 11b3: a blueprint station placed on a running line's track shows up about as fast as on empty track. The trains on that track carry on untouched, and later clicks no longer wait behind their rework. Deleting it, undo and redo are the same. At Construct the trains are worked out, as today. Price, look and what can be placed don't change.
- No new player text. Changelog (area track): "Placing a blueprint station on a running line no longer redoes the trains on that line."
- Still as today: a station that turns an automatic single track's way, and an old save's station that slides built track. Each really changes built track. One placed just past a running line's shunt keeps the same trains but owes their work once, because the stored path changes shape.

## Not asked for
- When you construct a station that takes away a line's turnback, should its Construct also build the blueprint crossover the line then needs, with the price in the quote? Without it the line waits until that crossover is constructed too. Not in the build until she says yes.
- Should a blueprint station say at the click that a line will have nowhere to turn once it is built? Today the line breaks at the click, which tells the player; after 11b0 they find out at Construct.

## Edit time, derived state, rules, goals
- **Edit time:** no whole-save scan is added. 11b1 takes out the edge-to-line index rebuild and the per-line copies; one pass over lines to find those on the piece stays, as on empty track. 11b3 takes out the train work.
- **What stays tied to the trunk:** renumbering each path on the piece (a few entries each) and checking those lines' flags. The bench decides if that matters.
- **Derived state:** the second set of parts, written only by `derive_parts` with the first and proved against a fresh build in every sim test (`laid_afresh` for runs, and the check in `derive_with`). Storing it instead would put a second copy of each station's place on the piece, which every move, split and join would have to rewrite.
- **11b0's edit time:** one more step per unbuilt station in a walk that is already bounded by the throat; `relay_station_ops` sketches once, as today.
- **Track rules:** rows added 0, removed 0, reworded 1 (R33, under 11b0, for Anita). Check column only: R56 gains 11b0's and 11b2b's tests, R32 gains 11b1's, R78 gains 11b3's (each stays at 5 or under).
- **Goals:** Performance 1 gets truer, "The wait after an edit grows with what the edit touches, not with the size of the save." Still untrue after this, held by T-7227 to T-7229, T-7236 to T-7238. Track 9: no refusal added.

## Production files
- **11b0:**
  - trainworld/sim/src/track/stubturn.rs#stub_walk#merge_stub_parts#stub_at
  - trainworld/sim/src/track/shunt.rs#shunt_next#shunt_walk#far_turn_run
  - trainworld/sim/src/track/net/validate.rs#turn_point#reverse#turnless#platform_turn#unbuilt_ahead
  - trainworld/sim/src/track/wasm/turns.rs#relay_station_ops#lay_ahead#waiting_crossovers#unneeded_turnbacks#sketch_cleanup_turnbacks
  - trainworld/sim/src/track/wasm/crossovers.rs#finalize_line_crossovers#run_remove_line_turnbacks#run_and_clean
  - trainworld/sim/src/track/wasm/links.rs#apply_removal
  - trainworld/sim/src/track/wasm/saves.rs#reroute_against_ways
  - trainworld/sim/src/track/wasm/mend.rs#ran_under_saved_rules
  - trainworld/sim/src/track/wasm/tram_tests.rs, trainworld/docs/track-rules.md (R33, R56), trainworld/docs/track-and-service.md ("Reversing partway")
- **11b1 (T-7311):**
  - trainworld/sim/src/track/world.rs#Op
  - trainworld/sim/src/track/world/ops.rs#apply_raw
  - trainworld/sim/src/track/world/remap.rs#TrackRemap
  - trainworld/sim/src/track/net/edit.rs#renumber_paths (new)
  - trainworld/sim/src/track/wasm/stations.rs#anchor_plan
  - trainworld/sim/src/track/wasm/links.rs#post_split_removal_ops
  - trainworld/sim/src/track/wasm/tests/answer_tests.rs, trainworld/docs/track-rules.md
- **11b2a (T-7312):**
  - trainworld/sim/src/track/derived.rs#DerivedEdges#Part#recut#derive_parts#train_path#d_of#d_path_entry#d_window#at_cut#from_cut#d_of_piece
  - trainworld/sim/src/track/net.rs#PathEntry#MAX_PARTS#entry_field#path_edge#part_field#path_part#path_span
  - trainworld/sim/src/track/net/store.rs#path_nodes
  - trainworld/sim/src/track/save/decode.rs (the part bound at :324, unchanged in value)
- **11b2b:**
  - trainworld/sim/src/track/derived.rs#path_end
  - trainworld/sim/src/track/service/build.rs#build_run
  - trainworld/sim/src/track/stubturn.rs#entry_track#stub_move_ok#stub_shunt_in_ok#stub_shunt_out_ok#stub_shunt_in#stub_shunt_out#stub_w#stub_from#stub_turns_into#wrong_slow#stub_leg_d
  - trainworld/sim/src/track/compile.rs#move_ok#turn_ok#cut_from#turns_into
  - trainworld/sim/src/track/shunt.rs#shunt_span#steps_on_at#shunt_next
  - trainworld/sim/src/track/throat.rs#to_first_stop
  - trainworld/sim/src/track/wasm/related.rs#*
  - trainworld/sim/src/track/wasm/tests/answer_tests.rs, trainworld/docs/track-rules.md
- **11b3 (T-7231):**
  - trainworld/sim/src/track/net.rs#Derived
  - trainworld/sim/src/track/net/derive.rs#derive_with
  - trainworld/sim/src/track/world/history.rs#lines_touched_with#services_begin#services_weekend
  - trainworld/sim/src/track/world/reroute.rs#merge_derived
  - trainworld/sim/src/track/wasm/tests/answer_tests.rs, trainworld/docs/track-rules.md, trainworld/docs/architecture.md (the "applied from what they touch" paragraph), trainworld/docs/track-and-service.md (the anchor paragraph near "written in parts at the new cut")

## Tests
Fixture: `line_and_blueprint()` (wasm/tests/answer_tests.rs), a built double under a running line. If it doesn't reproduce in 2 runs, stop and report the shape needed.
- **11b1, `t7231_a_station_renumbers_paths_in_place`:** two lines pass, one of them with a kept return and one with a waypoint. Placing a station gives each the path `carry_lines` gives; no passing line is in `touch.lines`; undo, redo, delete and undo of the delete give back equal `save()` bytes, also with a blueprint branch on the same piece on either side of the station (`before`) (settle owed work before each save, as T-6566's test does).
- **11b2b, `t7231_trains_run_whole_past_an_unbuilt_station`:**
  1. With an unbuilt station on the trunk, the running line's runs, times and capacity equal those of the same game without it.
  2. A planned line stopping there has the stops and times it has on master (its twin: the same save on unbuilt track).
  3. A built station and an unbuilt one on the same piece, in both orders along it.
  4. A terminus on the same piece, so the turn at its end is compared too.
  5. An unbuilt station inside a running line's stub turn and inside its shunt (11b0's scenes): runs equal those without it.
  6. 20 unbuilt stations on one piece, past the 15 of blueprint nodes: placed, saved, loaded, and a planned line through them all routes.
- **11b3, `t7231_station_on_running_track_owes_no_trains`:**
  1. After placing, `owes_trains()` is false and settling rebuilds no running line (`scans` count `svc.rebuilt`).
  2. The same for delete, undo and redo; a line that ends on that piece, and one whose kept return alone runs over it, don't change this. The weekend copy rebuilds none either. Deleting a **built** station there still owes the work.
  3. Hover price equals click price (R36). After `construct_all` and `settle_owed`, routes, runs, cash and fleet equal a twin whose station was placed on the whole path (`set_answer_first(false)`).
- **Existing tests in 11b3:** a test that places a station on running track and expects owed train work, or a passing line's runs to move, would flip. A search of every `owes()` and `owes_trains()` in the tests found none that plainly does; bus_tests.rs:581 and invariants_tests.rs:490 are the two to read first. **The worker lists any that flips, old and new, and asks before changing it.** Proposed fix: owe the work by constructing the station instead.

## Done command and budget
- Each landing, in order: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, `node trainworld/checks/held-saves.mjs`, `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change refactor` (11b0: `fix`; 11b3: `feature`).
- 11b3 also: one game run on its own Vite, a station placed on a running trunk, one screenshot.
- Orchestrator: `node trainworld/checks/boot-smoke.mjs --city nyc` at each landing.
- **Bench, after 11b3 (orchestrator's builder):** her North America save, a station click on a trunk against one on open ground, tree and master in the same session. Stop rule: the trunk click owes no train work, and its gap to open ground is smaller than master's in that session. If a gap a player would notice is left, it is the renumbering, and that is a new task.
- Budget row: "Trip figures, sim", plus that one bench. Figures on every save should be identical.

## Estimate and builder
Gemini Neon. Scaled from T-6710 (94 min, +412/-127, the same part machinery), T-6702 (80 min, +557/-466) and T-6566 (about 95 min, +129/-58): 11b0 120 (90 before the quick reads), 11b1 75, 11b2a 75, 11b2b 85, 11b3 80. 11b2 was one 90-minute landing before the check; the stub turn lookups took it over, so it is two.

## Riskiest assumption
That after 11b0 the stub turn and shunt tables answer the same for a running line with and without an unbuilt station inside the turn. 11b0's test compares them directly, and 11b2b's assertion repeats it over the whole suite. If `stub_walk` can't offer both walks without changing a price elsewhere, stop and report: the fallback is to keep two walks' tables apart, about 40 minutes more.

VERDICT: simplest
edit time ok
derived state: a second set of track parts beside the first, both written by `derive_parts` alone
visible: 11b0 only, running lines keep running when a blueprint station is placed; R33's new wording goes to Anita first
