# T-7727 plan: the same edit builds the same crossovers everywhere

**Call made mid-build, 12-26 17:58 (orchestrator, to t7727):** Two things, then the checks. (1) The failing test t7727_a_waypoint_takes_a_place_it_can_build at vias_tests.rs:75: find out from the code why the line is broken where the test expects it to run. The rule: a waypoint that has a place trains can reach (another platform, a crossover it can lay, the other run) takes that place and the line runs; only when none can be reached does it go in unreached and break the line. If try_places gives up a reachable place, or keeps the unreached outcome of an earlier try over a later one that works, fix the code. If you think the test's scene is wrong, stop and ask, with what it expected and got. (2) Neon's finding, taken: a waypoint on track the line's kind may never use is refused as today, the same as a stop (R26): Issue::TramTrack for a train line on tram track, and the existing LinePath refusal for a rail or tram line on a busway, at the top of put_line_via. Use the same test a stop uses (edge_barred), not a second copy. Add both cases to an existing waypoint test. Then agent_cargo.py test on the modules you changed (all of them, not one filter), typecheck, gates, and one game run: place a waypoint that can't be reached, see the line shown as broken, undo it. Report the strings again if any changed.

**Call made mid-build, 12-26 18:31 (orchestrator, answering t7727's question 1):** Right: report now, no rebase and no counts in your tree. It is a behavior change, and the landing runs the edit-work count on the rebased tree. Say in the report what the failing test's cause was and how R26's refusal is shared with stops. Question: "T-7727 landing 2 passes the full Rust tests, compile, WASM, typecheck, gates and game. The plan names edit-work counts at each landing, but the resumed brief lists only the checks just run and the trip figures budget adds counts for a speedup. Master advanced in sim and app, so edit-work requires a rebase and agent-tree rebase would commit my uncommitted work. I recommend leaving counts to landing and reporting now since this is a behavior change. Is that right or do you want to rebase the tree for those counts?"

**Call made mid-build, 12-26 18:38 (orchestrator, to t7727):** Neon passed your landing, thank you; one gap is left before it goes in, found by the readers check (artifacts/trainworld/review/t7727-T-7727-20261226175313190041-helium-readers.md): with Shift over a track where the waypoint can't be reached, the tag says only 'Add waypoint', while a stop or platform that would break the line warns with stopMarkers.breaksLine (stopMarkers.ts:1223, leavesNoRoute). Stops and waypoints work the same way, so give the waypoint hover the same warning through the same function: both Shift+track branches in stopMarkers.ts, and the tag refreshed when hoverVia's answer lands (it takes no landed callback today; use the one stops use, not a second way). Reuse the string, no new text. Where the click is refused (four waypoints already, tram track, one-way), the tag shouldn't promise a waypoint that breaks the line: keep what stops do there. Then typecheck, gates and one game run with a picture of the tag over an unreachable track; no Rust reruns, since no Rust changes.

**Call made mid-build, 12-26 18:44 (orchestrator, to t7727):** The warning works and the picture is clear, thank you. One wording fix, my mistake for saying no new text: over a waypoint it says 'Unreachable stop.' Add stopMarkers.breaksLineVia in en.json and context.json: 'Unreachable waypoint. The line will not run if this waypoint is added.' (the stop's sentence with that one word changed), and pass it for the waypoint case in routeWarning. The other languages get it the usual way for a new string: follow what docs/text-style.md or the i18n gate asks, no more. Typecheck and gates only, no game run. List it as a new string in the report.

Rewritten 12-25 evening, after Anita: "crossover cost is small. i dont really care about communicating it strictly. consistency is a higher priority". Checked against master 58cff5688 by reading; nothing was run. Check: `T-7727-check4.md` (Neon), pass with two fixes, both taken in; the parts of landing 1 item 3 on `Bound::Check` and `plan_click` were added while it ran.
Paths are under `sim/src/track/` unless they start with `app/`, `docs/` or `checks/`. G = billion WASM instructions, about 8 a second on a free core. The older three-landing plan is in git (`git show 58cff5688:trainworld/notes/T-7727-plan.md`).

**Her answers used**: "waypoints should act almost exactly as normal stops"; a waypoint out of reach goes in and the line shows as broken (12-24); with Auto-build off nothing is built, a stop takes existing track first and a slow way there brings the usual offer (12-24 "yeah of course", 12-25 "yeah we should do whats consistent").

## 1. What differs today: this table is the task

| | Stop added, moved, removed | Waypoint added, moved, removed | A line's end turned | Accepted offer | After |
|---|---|---|---|---|---|
| Crossover in the middle of a line that saves over 20 s (Auto-build on) | built | only if needed | only if needed | only if needed | built for all (landing 1) |
| Auto-build off, one place needs a crossover, another doesn't | asks for the crossover | takes the one that doesn't | existing track only | - | takes the one that doesn't (1) |
| Planned crossover paid when the edit is made outside Edit stops | yes | added, removed: yes; **moved: no** | yes | yes | yes for all (1). Also switching a loop between one way and both, which doesn't pay today |
| No train can get there | goes in, line broken | refused | - | - | goes in, line broken (2) |
| The chosen place can't be built | tries the next | gives up or asks | - | - | tries the next (2) |

Panel and Edit stops already build the same: the worker isn't told which it is, only the moment of paying differs. So the gate goes unbuilt, and so do the price notice and `crossovers_to_build`.

**Rule (D1, unchanged): "The game lays new crossovers only where the line has no round trip without them, or one saves more than 20 s."** It holds for every edit of a line. No edit names which crossovers it may lay. Loading and repairs after a track edit
keep `MidRun` (they keep the way a line runs). Rule rows: 0 added, 0 removed.

## 2. Landing 1: one rule for all edits of a line (about 80 min)

1. **`mid` leaves the edit path**: `commit_order`, `run_line_turnbacks_kind`, `run_line_turnbacks_core`, `lay_edit`. Inside, it is always `MidRun::Lay`. The callers that pass `UntilClosed` today are `put_line_via` and `drop_line_via` (vias.rs:87, 126), `turn_end` through `keep_kind`
   (platforms.rs:1296) and `apply_offer_inner` (crossovers.rs:1538). `MidRun::UntilClosed` stays for `relay_broken` and `mend.rs`; its comment changes.
2. **A waypoint follows the cuts a laying makes.** `lay_input` reads the waypoints once, so after a crossover cuts the waypoint's own piece it looks for it on the wrong half. Rare for stops, common once a waypoint's own edit lays crossovers. One helper carries a
   waypoint through the `Op::Split`s in `Laid::ops` added since it was read: past the cut it goes to `new_edge`, less the cut's distance. `lay_input` uses it each round. Don't add `split_planned`'s halves to `Laid::edges` (loads join and release by it).
3. **Auto-build off, existing track first, for stops**: started, untested, in tree t7727 (also `artifacts/trainworld/scratch/t7727/step1-pricing-loop.patch`). One comparison, `Price::ahead`, decides it wherever two trips are compared, and the patch already uses it in all three:
   the places (`price_slots`), the stop orders (`quickest_runs`), and the direction a one-way stop keeps (`one_way_stop_in`). With Auto-build off the pick depends on the order the places are tried in, so the unbounded run of `Bound::Check` takes the same order and the same 2 minutes.
   **Still to add**: a clicked platform (`plan_click`, platforms.rs:1650) first tries only the place the stop would take. With Auto-build off it takes that answer only if it runs on existing track, else it prices all places together, as its next lines do. That is more searching only where the game asks for a crossover today.
   Where no place works on existing track the game asks for the crossover, as today.
   Known edge, accepted: a way on existing track more than 2 minutes slower at another place isn't found, and the game asks.
4. **`app/src/workers/editTraits.ts`**: `moveVia: LINE_STOPS`, `lineOneWay: { ...LINE_ROWS, lineStops: true }`. Read what `lineStops` does at clock.worker.ts:790 and 829 for the second before adding it.
5. **Docs**: "Crossover offers" and "Waypoints" in `docs/track-and-service.md`: every edit of a line builds by D1. `wiki/tracks.md` only if it says otherwise. Changelog, one item: "Adding a waypoint or turning a line around builds a crossover where it saves time, as adding a stop does".

**What is not exact, on purpose**: a waypoint's place among its line's hops is still picked by the trip on existing track, and the crossover is laid after, for that place. Another hop that would win only with a new crossover isn't found. The clicked track and position never change, and no trip gets slower than master's.
Pricing both together needs the one search of the old B1. **That is left to T-7782**, which rewrites how a waypoint is stored and listed; building it now means writing it twice.

**The offer "1.5 times shorter but saves 20 s or less"**: nothing to build. By reading, `check_detour_offer` asks `propose_cycle`, which already charges 20 s for each crossover, so once the edit has laid what pays, no offer is left with Auto-build on. The builder says if a test shows one.

**What the player sees** (Auto-build on): Shift and a click on a track adds the waypoint, and a crossover that saves over 20 s appears with it, already in the hover. Turning a line's end does the same. It is paid on leaving Edit stops, with today's "Built 1 crossover for $X".
Auto-build off: a stop goes in on existing track where it can. No string is added or changed.

## Production files (landing 2; landing 1 is on master)

- trainworld/sim/src/track/wasm/vias.rs#add_line_via#add_line_via_at#put_line_via#via_slot#ViaSlot#ViaAsk
- trainworld/sim/src/track/wasm/stop_places.rs#add_stop_with
- trainworld/sim/src/track/wasm/copy.rs#named
- trainworld/sim/src/track/net.rs#Issue
- trainworld/sim/src/track/wasm/vias_tests.rs#t6910_via_path_is_the_click#t6022_unreachable_waypoint_breaks_line#one_way_bypass_routes_matching_direction_only_and_never_loops#t7618_a_waypoint_click_builds_what_its_hover_showed
- trainworld/sim/src/track/wasm/turns_tests.rs#t7447_a_waypoint_counts_only_where_trains_reach_it
- trainworld/app/src/workers/clockEdits.ts#applyInner#viaWhy
- trainworld/app/src/workers/protocolEdits.ts#EditOp
- trainworld/app/src/game/issues.ts#TEXT
- trainworld/app/src/map/lineTool.ts#viaRefused
- trainworld/app/src/i18n/context.json, trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/messages/ar.json, trainworld/app/src/i18n/messages/ca.json, trainworld/app/src/i18n/messages/de.json, trainworld/app/src/i18n/messages/es.json, trainworld/app/src/i18n/messages/fr.json, trainworld/app/src/i18n/messages/id.json, trainworld/app/src/i18n/messages/it.json, trainworld/app/src/i18n/messages/ja.json, trainworld/app/src/i18n/messages/ko.json, trainworld/app/src/i18n/messages/pl.json, trainworld/app/src/i18n/messages/pt.json, trainworld/app/src/i18n/messages/ru.json, trainworld/app/src/i18n/messages/tr.json, trainworld/app/src/i18n/messages/zh-Hans.json, trainworld/app/src/i18n/messages/zh-TW.json, trainworld/app/src/i18n/sources/ar.json, trainworld/app/src/i18n/sources/ca.json, trainworld/app/src/i18n/sources/de.json, trainworld/app/src/i18n/sources/es.json, trainworld/app/src/i18n/sources/fr.json, trainworld/app/src/i18n/sources/id.json, trainworld/app/src/i18n/sources/it.json, trainworld/app/src/i18n/sources/ja.json, trainworld/app/src/i18n/sources/ko.json, trainworld/app/src/i18n/sources/pl.json, trainworld/app/src/i18n/sources/pt.json, trainworld/app/src/i18n/sources/ru.json, trainworld/app/src/i18n/sources/tr.json, trainworld/app/src/i18n/sources/zh-Hans.json, trainworld/app/src/i18n/sources/zh-TW.json
- trainworld/docs/track-and-service.md, trainworld/docs/track-rules.md, trainworld/changelog/next.json

## 3. Landing 2: a waypoint that can't be reached goes in (about 60 min, after landing 1)

Files: the block above, read on master 12-25. `platforms.rs` and `wasm.rs` need no change: `commit_unrouted` is called as it is, and a refusal's name comes from `Issue` itself.

1. **No way at all**: the waypoint goes in on the hop with the least `via_hop_added_m`, through `commit_unrouted`, and the line shows as broken with a stop's words. The hover draws no route.
   Still refused, each with its own `Issue`: every hop it could go in holds 4 already (`ViaFull`); it was added from a row of one direction and the track only runs the other way (`OneWayReach`). `LinePath` no longer comes from a waypoint, so `viaRoute`, `ViaRoute` and `viaWhy` go (the string from every language file).
   What still answers `LinePath` is a click that no longer fits the line (a hop or waypoint gone since), as for a stop. `viaRefused` in `lineTool.ts` falls back to `tools.stopFailed`, as stops do there.
   New string for `ViaFull`: "There can be at most 4 waypoints between two stops." `OneWayReach` has its words.
2. **The chosen place can't be built**: `add_stop_with`'s loop over the next places becomes one function that takes candidate lines, used by both.
   Where none of the places can be built, for want of room for a crossover too, the waypoint goes in at the first and the line shows as broken, as a stop does (`finish_line_edit`).
3. Auto-build off and the waypoint needs a crossover: the game asks, as today.
4. Known edge: 10 to 60 m from a dead end's end one track finds no way (T-7447). Refused today, it will go in and stop the line. Undo or moving it mends that.

## 4. Edit time: counted first

Big save now, waypoint on the line's own track, hover / click in G: line 35 8.0 / 7.5; 227 2.9 / 2.7; 89 4.8 / 4.2; 226 5.6 / 5.3; loops 272 and 28 0.93 and 0.88 (hover). Typical save's longest loop 0.42 / 0.48.
From the code: the choice of a place is master's, unchanged. After a trip closes, the one search for more crossovers now also considers the middle of the line. Each crossover laid adds a round over the whole trip, as a stop's click pays today.

**Step 1, before anything else**: items 1 and 2 of landing 1 alone, and count those waypoint hovers and clicks against master (copies of `artifacts/trainworld/scratch/t7777/hover2.mjs`, tree path hard-coded, and `t7744/loop-hover.mjs`). Never run line 35 on piece 4075.
- **Limit**: hover plus click together do no more than master's where no crossover is laid, and a hover at most 1.65 times master's (what Auto-build adds to a stop's hover).
- **Over it**: first give `lay_input`'s search the closed trip as its limit (`propose_cycle_under`). Still over: the click takes its hover's trip, by `StopMemo.pick` with a waypoint in its key. Still over: stop and report the counts.
- Where a crossover is laid, report hover and click beside a stop click that lays one on the same line. That is information, with no limit.

**Item 3**: stop hovers with Auto-build off (`artifacts/trainworld/scratch/t7727/many.mjs`): big 15:117, 226:2232, 35:4244, 28:621; connor 52:12481, 245:4961. Any dearer than master: leave item 3 out, land the rest, and send me the counts.

**At the end of each landing**: `node trainworld/checks/edit-work.mjs <tree> --saves typical`, then `--saves big`: no stop step does more work than master in the same run. No timed runs. Derived state: none, unless the pick is needed.

## 5. Tests

- `t7618_a_waypoint_click_builds_what_its_hover_showed` (R53): the long way around without a crossover -> the crossover is laid, hover and click agree. Expected result changes, approved. Add to it: removing the waypoint, and turning the line's end, lay by the same rule.
- `t7447_a_waypoint_near_a_dead_end_asks_for_a_crossover`: add a crossover that cuts the waypoint's own piece; the line still passes the waypoint, at the same spot on the ground to 0.1 m. If the shape doesn't come in 2 runs, stop and report the shape you need.
- `t7618_a_bound_drops_no_winner`: item 3, Auto-build off, existing track wins and `Bound::Check` agrees.
- Stop tests with Auto-build off that go from "asks" to "goes in on existing track": list each with old and new. Any other changed result: stop and ask.
- Landing 2, approved: `t6910_via_path_is_the_click` and `t6022_unreachable_waypoint_breaks_line` (refused -> goes in, line broken), `one_way_bypass_routes_matching_direction_only_and_never_loops` (still refused, `LinePath` -> `OneWayReach`), `t7447_a_waypoint_counts_only_where_trains_reach_it` (only its `LinePath`
  scene goes in). One new test, copied from `t7618_a_click_takes_a_place_it_can_build`: a waypoint takes its next place. Name it and `t7618_a_waypoint_click_builds_what_its_hover_showed` under R53 (3 of 5 now; D4 is full).

**Done**: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, `node trainworld/checks/track-rules.mjs`, `agent_cargo.py wasm`, the typecheck, the counts above, and one game run. Landing 1: a waypoint added on the other track of a double line shows a crossover in the hover, builds it, and leaving
Edit stops charges it; moving a waypoint outside Edit stops charges too. Landing 2: Shift and a click on track joined to nothing leaves the dot, the line shows as broken, undo mends it.

Builder: Claude Opus, in the tree t7727 rebased on master, reverting nothing of item 3. T-7781, T-7782, T-7783 and T-7811 come after landing 2.
