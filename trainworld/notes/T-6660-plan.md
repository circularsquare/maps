# T-6660 plan: nothing is refused for being near the end of a piece of track

**Call made mid-build, 12-30 15:34 (orchestrator, to t6660):** Opus's review, three findings, all to be mended: C:\Users\anita\projects\maps\artifacts\trainworld\review\t6660-T-6660-code-written-20261230150902849334-opus.md. Check each against the code first. 1: the orchestrator says yes, point_near measures from the clicked spot, not from where the cut falls, as R122 says, so square and click agree; add the Point row the review names, and note the change to the plan's text in your report. 2: place both crossover ends first, then run the station guards once on the placed ends; a start on a station node gives CrossoverOnPlatform; one row for each drawing direction. 3: both ends on the same node with picks on different tracks gives NoRoomForCrossover; one row, clicks 3 m either side of a joint. Your failing row, edit_table_tests.rs:101: the orchestrator's call is that a dead tie proves nothing. Move that click to 1 m nearer y = 0 and expect y = 0, and add the mirrored click 1 m nearer y = -9 expecting y = -9, in the same row group; no tie rule in the code; list both, old and new, in the report. The tree is rebased onto 6634b9ee9 and its gates pass: don't rebase. Then: the edit table and other filters of the modules you changed, the Rust compile check, WASM, typecheck, gates, and one game look at Add point near a junction (the square and the point it lays). Claim cores with --min 2, T-8466 goes first. No full suite, the landing runs it. Report ready to land, with Fate.

**Call made mid-build, 12-30 16:54 (orchestrator, to t6660):** Opus's short second look at your mends: C:\Users\anita\projects\maps\artifacts\trainworld\review\t6660-T-6660-final-20261230165152222571-opus.md (FIX 1, 2). Check each in the code first, then mend both. 1, a regression: a single track, or no picked track, drawn from a station's own node along its double track past a joint is now refused as a crossover on a platform, while master lays it. For a start on a station node carry the picked tracks to the far end and refuse with CrossoverOnPlatform only where they differ; otherwise return None as master does. Add the test the review names (single from an end station past a joint on a curved double, still laid; it must fail without the fix). 2, both ends on one node: answer CrossoverOnPlatform when the node is a station or a platform on the picked tracks covers it, else NoRoomForCrossover; add the two click pairs it names as rows. If one rule covers both and lets starts_on_station go, prefer that. The tree is rebased onto today's master and its gates pass: don't rebase. Then the filters you ran for the first mends, the Rust compile check, WASM, gates. No new game look unless the drawing changes. No full suite and no edit-work, the landing runs both. Claim cores with --min 2. Report ready to land, with Fate: done.

Read, not run. Code read at origin/claude/t-8370 (09e258e02), which lands first; the Rust files changed here are the same on master but for 3 lines of `edits.rs`. Paths are under `trainworld/sim/src/track/`. Goals: Track 9 ("A station you place is refused only in these cases": 5 m isn't one) and Track 4 (the same kind of list for drawn track).

## What a player sees now
Much of what Anita met on 12-15 is gone: stations stopped cutting track in T-5787 (12-08; `notes/T-6661-check.md` says they are still refused, the code says no), and drawn ends slide since T-7411 (12-22). "Too close to the end of the track. A ... needs 5 m of track on each side." is left for:
1. **Add point** within 5 m of a point, junction or track end.
2. **Crossover** ending on a stretch under about 10.2 m between two junctions. A branch there is laid.
3. **Branch** with both ends on one piece, under 5 m apart.
4. **Branch or crossover on track whose move waits for Construct**: the end slides 5.1 m in on the planned shape, but is stored in proportion on the built one (`wasm/move_draw.rs#carried`), which can be under 5 m if that is shorter.
At zoom 18 and out the pointer already takes a junction within 12 px, over 5 m, so 1 to 3 are met zoomed in or on very short pieces.

## The rule
**A click too near a point to cut the track goes on that point, or to the nearest spot with room. It is never refused for the 5 m.** `split_room` (`wasm/draw.rs`) does this for branches and merges; crossovers and points get it too.
Not "always use the point": T-3690 and T-7411 both chose the slide at junctions. Using the junction makes a four-way junction, changes a built one, and moves a 4.9 m click by 4.9 m where the slide moves it 0.2 m. That stays.

| The point nearby | Branch, merge (all as today) | Crossover | Add point |
|---|---|---|---|
| Plain joint | on it | on it (today 5.1 m in) | it is the point already: the click picks the piece, lays nothing, no undo step |
| Junction, planned or built | 5.1 m along; on it if no spot | same (today refused if no spot) | as a joint |
| Loose end | carries on from it, or 5.1 m in when heading back | 5.1 m in, as it must join track past its end; no spot: "No room for a crossover here." | as a joint |
| Joint where the track count changes / where both tracks leave the same way | on it / 5.1 m in | 5.1 m in | as a joint |
| Station's end | past the platform | "A crossover can't sit on a platform." (today) | as a joint; dragging it moves the station |
| Level change (ramp) | "Can't place a branch on a ramp." | same for a crossover (today) | the point if within 5 m, else the ramp text |

Tunnel mouths and bridge ends aren't points (they follow from the levels), so only the ramp row applies. **Stations, stops, waypoints and one way** cut nothing: no change, stops and waypoints alike. A platform that reaches a junction keeps its own text (R42), and near a loose end it becomes an end station (E14). **Deleting a part** never refuses for room (`removal_bounds` moves its cuts). **Undo** replays the stored edit.

## The places
Why 5 m exists: a cut right beside a corner leaves no room for its curve (`cut_line`, `keep_curve`), and tiny pieces are hard to drag or curve. T-3690 tried 1 m and only the tests of the refusal failed. So the game keeps the distance by itself and never refuses for it.
| Place | Verdict |
|---|---|
| `wasm/edits.rs#add_point`, `wasm/move_plan.rs#add_point_move_plan` | **Refusal goes.** Both first ask a new `Network::point_near(e, s)`: an end or planned junction within 5 m of where the cut falls. Found: `noop()`. It is `cut_spot`'s own lookup, moved out and shared |
| `wasm/route.rs#drawn_crossover` | **Refusal goes.** Both ends pass `split_room` first, replacing `cut_spot(..).unwrap_or(s)`. An end that can neither be used nor slide returns `NoRoomForCrossover`; `None` would lay an ordinary branch |
| `wasm/manual_crossover.rs#plan_manual_crossover`, two checks | **First goes** (`split_joint` has it). Second stays for `lay_join`'s search, as `NoRoomForCrossover` |
| `wasm/draw.rs#cut_at`, `#resolve` | **Goes.** Only the stroke's own first end can be that near: `EdgeLoop`, "Track cannot start and end at the same place." |
| `wasm/move_draw.rs#laid_ops` | **Fixed:** a carried cut or planned junction keeps `CUT_ROOM` from its neighbours where there is room, as `joints_follow` does. Its two other `SplitPoint`s have nothing to do with distance |
| `net/paths.rs#joint` | **Stays**, last guard on what is stored |
| `net/paths.rs#cut_spot`, `wasm/draw.rs#split_room`, `wasm/stroke.rs#locate_or_stop` | **Stay**: they are the rule |
| `net/xo_room.rs#join_room#split_point_ok`, `throat.rs#node_clear#turn_run_out`, `wasm/crossovers.rs` (three clamps), `wasm/move_plan.rs#joints_follow` | **Stay**: the game's own crossovers look for another spot, offers are found again, joints stay on reshaped track. `split_point_ok` returns `NoRoomForCrossover` |
| `loops.rs#CUT_ROOM_M` (7 m) and its readers in `addtrack.rs`, `wasm/links.rs`, `wasm/stations.rs` | **Stay**: they run on to the end instead of refusing |

`SplitPoint` becomes `CutRoom` without `what`; should a leftover ever show, the app says "That cannot be placed here." (`issues.fallback`). **Short pieces in saves** load and run as before; a click on one under 10.2 m uses its nearer end, now for points and crossovers too.

## Rule row, strings, docs
- **One new row, R122, needs Anita's yes.** Old: none. New: "A branch, crossover or point clicked too close to a junction or track end goes on that junction or end, or to the nearest spot with room." Check: `wasm/edit_table_tests.rs` `branch_off_a_station`. 111 rows on master, 113 with this and T-8370's R121 (limit 120).
- **Ask Anita:** If you click within about 5 m of a junction or the end of a track, the game would stop refusing. A branch or crossover starts there or a few metres along, and Add point picks the point that's already there. OK to add this as a track rule: "A branch, crossover or point clicked too close to a junction or track end goes on that junction or end, or to the nearest spot with room."?
- **Strings:** `issues.splitPoint` removed in every language. None added or changed; `noRoomForCrossover`, `edgeLoop`, `fallback` reused. The Add point square sits on the existing point within 5 m of it, so it shows what a click does (the 5 m comes from the sim through `app_tables.rs`).
- **Docs:** `track-and-service.md` ("A split needs 5 m", "Adding a point", "Drawn crossovers"), `ui-building.md` "Adding a point"; the wiki says nothing of it. Changelog, `--fix`: "adding a point or crossover close to a junction or the end of a track is no longer refused".

## Tests, proof, edit time, order
- **Results that change** (both in `near_a_junction`): "point 3 m from an end", `SplitPoint:Point` -> accepted, save unchanged. "Crossover between built junctions 9 m apart", `SplitPoint:Crossover` -> laid, ending on one of them; `corridor_step` allows it by reading, and if not it is `NoRoomForCrossover` and the builder says so.
- **New rows there:** point 3 m from a joint and from a planned junction; crossover 3 m from a joint; branch with both ends 3 m apart; branch near the end of track with a waiting move that makes it longer.
- **Proof:** those rows (hover equals click, undo and redo exact, placed rails still), `agent_cargo.py test --full`, typecheck, one zoomed-in game run with a point and a crossover near a joint, one screenshot. **Edit time:** about none (one lookup on the clicked piece per end); one `edit-work.mjs` count, typical then big.
- **One landing**, as the text can go only with the last refusal. After T-8370, then T-8183 part 2 (tree t8183b: other functions of `wasm/move_plan.rs`, `net/paths.rs`, `wasm/links.rs`; its cloud branch also `route.rs`, `draw.rs`, `edits.rs`). T-4248 adds a line to `add_point` and changes one in `split_joint_with`: the second to land rebases. T-8203 (`net.rs#LineData`, `paths.rs#edit_from`) shares files, no function. T-7193 shares only the docs.

## From the check (12-30, notes/T-6660-check.md)
- **Built alone, without merge 1 of T-6334-merges.md.** That merge would slide a new station when clicked near a junction, which Anita refused on 12-08 (a-2026-12-08-1).
- T-8370 and T-8183 part 2 are on master: build from master, whatever the lines above say about a branch.
- `wasm/manual_crossover.rs`: with the first check gone, `split_joint` still answers `CutRoom`; map it to `NoRoomForCrossover`.
- `toolPoint.ts`: the hover snaps to the piece's planned junctions partway along it too, as the click does.
- One more test row: a crossover at a loose end on under 10.2 m of track gives `NoRoomForCrossover`.
- `changelog.py add` takes `--area track`. If the zoomed in game run doesn't reproduce the refusal in two tries, stop trying and report it.
- T-8417's tree changes `net/move_plan.rs`, `wasm/crossovers.rs` and `wasm/links.rs`: leave those alone.
- The computer is full: write everything first, then compile with `--min 2`. An Opus review follows; the full Rust suite is the landing's.

## Production files
- `trainworld/sim/src/track/net/paths.rs#joint#cut_spot#point_near#stretch_plan`
- `trainworld/sim/src/track/net.rs#Issue`
- `trainworld/sim/src/track/net/xo_room.rs#split_point_ok`
- `trainworld/sim/src/track/wasm.rs#issue_kind`
- `trainworld/sim/src/track/wasm/edits.rs#add_point`
- `trainworld/sim/src/track/wasm/move_plan.rs#add_point_move_plan`
- `trainworld/sim/src/track/wasm/move_draw.rs#laid_ops`
- `trainworld/sim/src/track/wasm/draw.rs#cut_at#resolve`
- `trainworld/sim/src/track/wasm/route.rs#drawn_crossover`
- `trainworld/sim/src/track/wasm/manual_crossover.rs#plan_manual_crossover#join_crossover`
- `trainworld/sim/src/track/wasm/edit_table_tests.rs#near_a_junction`
- `trainworld/sim/src/app_tables.rs`
- `trainworld/app/src/game/trackSpecs.ts`
- `trainworld/app/src/map/toolPoint.ts#pointHover`
- `trainworld/app/src/game/issues.ts`
- `trainworld/app/src/i18n/context.json#issues.splitPoint`
- `trainworld/app/src/i18n/messages/en.json#issues.splitPoint`
- `trainworld/app/src/i18n/messages/ar.json#issues.splitPoint`
- `trainworld/app/src/i18n/messages/ca.json#issues.splitPoint`
- `trainworld/app/src/i18n/messages/de.json#issues.splitPoint`
- `trainworld/app/src/i18n/messages/es.json#issues.splitPoint`
- `trainworld/app/src/i18n/messages/fr.json#issues.splitPoint`
- `trainworld/app/src/i18n/messages/id.json#issues.splitPoint`
- `trainworld/app/src/i18n/messages/it.json#issues.splitPoint`
- `trainworld/app/src/i18n/messages/ja.json#issues.splitPoint`
- `trainworld/app/src/i18n/messages/ko.json#issues.splitPoint`
- `trainworld/app/src/i18n/messages/pl.json#issues.splitPoint`
- `trainworld/app/src/i18n/messages/pt.json#issues.splitPoint`
- `trainworld/app/src/i18n/messages/ru.json#issues.splitPoint`
- `trainworld/app/src/i18n/messages/tr.json#issues.splitPoint`
- `trainworld/app/src/i18n/messages/zh-Hans.json#issues.splitPoint`
- `trainworld/app/src/i18n/messages/zh-TW.json#issues.splitPoint`
- `trainworld/app/src/i18n/sources/ar.json#issues.splitPoint`
- `trainworld/app/src/i18n/sources/ca.json#issues.splitPoint`
- `trainworld/app/src/i18n/sources/de.json#issues.splitPoint`
- `trainworld/app/src/i18n/sources/es.json#issues.splitPoint`
- `trainworld/app/src/i18n/sources/fr.json#issues.splitPoint`
- `trainworld/app/src/i18n/sources/id.json#issues.splitPoint`
- `trainworld/app/src/i18n/sources/it.json#issues.splitPoint`
- `trainworld/app/src/i18n/sources/ja.json#issues.splitPoint`
- `trainworld/app/src/i18n/sources/ko.json#issues.splitPoint`
- `trainworld/app/src/i18n/sources/pl.json#issues.splitPoint`
- `trainworld/app/src/i18n/sources/pt.json#issues.splitPoint`
- `trainworld/app/src/i18n/sources/ru.json#issues.splitPoint`
- `trainworld/app/src/i18n/sources/tr.json#issues.splitPoint`
- `trainworld/app/src/i18n/sources/zh-Hans.json#issues.splitPoint`
- `trainworld/app/src/i18n/sources/zh-TW.json#issues.splitPoint`
- `trainworld/docs/track-rules.md`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/ui-building.md`
- `trainworld/changelog/next.json`
