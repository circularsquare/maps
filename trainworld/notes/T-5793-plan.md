# T-5793 plan: a station lands where clicked or not at all (read-only, 2026-12-08)

Master bcd1678e1 (T-5787, T-5789, T-5773 landed). Her calls a-2026-12-08-1 (stop sliding, refuse with a reason) and
a-2026-12-08-2 (built|blueprint joint only if simple). Nothing built or run. Lines are master's; sim paths under
sim/src/track/, app paths under app/src/. Advisor not called.

## 1. The rule after this landing, and the simplest model
**Invariant: a station click lands at the clicked point of a track under the pointer, or is refused with its reason.**
Nothing moves a refused click along the track. The sim already keeps this since T-5787 (`anchor_plan` places at the
projected click, `check_anchor` refuses with the real issue); the only slide left is the app's: `roomNear` and
`levelNear` (map/stationSnap.ts), reached through `roomSnap` (map/stationTool.ts) as the `roomOf` retry inside
`firstAccepted` (the click and the ghost's worker check) and `likelyFirst` (the ghost's first frame).
**Simplest model: delete the retry.** `firstAccepted`/`likelyFirst` keep their one job, picking among the tracks under
the pointer (`tk.alts`, `orderOverlapping`), and lose the `roomOf` parameter, so no caller can slide again (the type
says so). Nothing is stored or repaired; the ghost, the click and the sim then agree by construction (R36), because the
ghost shows the worker's answer for the same spot the click sends.
One owner after: the sim's `check_anchor` for whether a spot fits; `tk.alts` (trackSnap.ts) for which spots a click
tries, all under the pointer.

## 2. Built|blueprint joint: stays refused (not a simple rule change)
What allowing it takes, from the code:
- `anchor_continues_across` (net/stations.rs:1415) refuses it twice: piece state at :1435-1436
  (`edge_built[peer] != edge_built[cur]`) and per track at :1445 (`peer_rec.planned != cur rec.planned`, a blueprint
  track on built track, T-4520). Dropping only :1436 gives an inconsistent rule: on single track the station tool lays
  its passing loop (`with_loops`), the loop track on the built side is `planned` and on the blueprint side is not, so
  a one-platform station would cross the joint and the default two-platform one would be refused. Both have to go, and
  R41 loses "and building state".
- Then a station loop stands half on built and half on blueprint track. The loop rules read building state per piece:
  `loop_joint(.., built = true)` counts built tracks only (loops.rs:157-170), `loop_run` (:120) and the node-station
  branch at loops.rs:110 filter by `edge_built`. That half-and-half loop is priced and kept by code no test covers:
  a new case in pricing, the thing her call excludes.
- Pricing of the platform itself would be fine (`pushes_price`, net/spread.rs:1740, splits built and blueprint per
  piece), Construct has no station/track coupling (links.rs:279-402), and saves store nothing new. The loop part is
  what fails "simple".
So: refused, with the joint reason (section 5). Tests asserting the refusal stay as they are:
wasm/station_sweep_tests.rs:257 `a_station_by_a_joint_of_unlike_pieces_does_not_jump_onto_it`,
wasm/tests/platform_tests.rs:343 `t5789_platform_continues_matches_r41_and_r42` (its built|blueprint case).

## 3. Census by search (rg on master: slide, snap, nudge of a station click)
| file:line | what it does | after |
|---|---|---|
| map/stationSnap.ts:197-231 `roomNear` | refused for room on one side: slide up to half platform + 2 m from a joint, junction or station; a joint node as a candidate; a loose end within reach -> end node (end station) | delete |
| map/stationSnap.ts:235-258 `MAX_SLIDE`, `levelNear` | platform on a ramp: slide to a ramp's foot, up to 400 m | delete |
| map/stationSnap.ts:189 `ROOM_SPARE`; :307-312 `ROOM_ISSUES`, `onlyRoomIssues` | margins and gate for the slide | delete |
| map/stationSnap.ts:83-98 `firstAccepted`, :102-114 `likelyFirst` | try spots in order, retry each room refusal at `roomOf` | keep, drop the `roomOf` parameter and the retry |
| map/stationTool.ts:1042-1057 `roomSnap` | the tool's wrapper of `roomNear` (none with Ctrl) | delete |
| map/stationTool.ts:225-230 (click), :904-905, :910-911 (ghost guess), :942, :964 (ghost check) | pass `roomSnap` as `roomOf` | drop the argument and `roomOf` from `ghostReads` |
| map/stationTool.ts:1035-1038 `slid`; map/toolMarks.ts:313-314 | tag row "Ctrl+click to place without snapping" where the ghost was slid | delete both (the key stays: bus stops use it) |
| map/tools.ts:363-364 | `noSnap` doc names `roomSnap` | reword: for stations Ctrl now only turns off the off-end snap (`danglingEndSnap`) |
| map/trackSnap.ts:214 `tk.alts` "the rest by distance" | may hold a hit clamped past its piece's end (`pastEnd > 0`): the piece end at a joint, up to the snap radius from the click (a slide by another name when the clicked piece is refused, e.g. a flat crossing just inside the clicked spot's reach but outside the joint's) | filter `pastEnd === 0` there too, as `close` at :210 already does |
| map/trackSnap.ts:49 | comment names `roomSnap` | reword |
| map/trackSnap.ts:221 `danglingEndSnap` (T-5296) | pointer up to 30 m past a dead end (no track under it) -> end station on that end | keep: E14 below (a click off the track, not a move along it) |
| wasm/stations.rs:1075 `bare_end_at` (:715), `anchor_clear_of` (:893, bare-end branch :900-906) | click within 5 m of a loose end -> end station on it (T-3412, T-5127) | keep: E14 |
| wasm/stations.rs:1147 `anchor_joined`, :1163 `beside_level` (:614, :644, :417 `planned_mid`) | click within 12% of platform length of a station on that piece or beside it: added to that station at its middle (T-3963, T-5034, T-5067) | keep: E15 (joining a station, not room) |
| wasm/stations.rs:907-914 `anchor_clear_of` 2-port branch | node click on a track-count joint -> anchor half + 3 m onto the bigger piece | keep, untouched: no station-tool click reaches it once `roomNear` (the only source of joint-node candidates) is gone; its one caller left is the inspector's twin station on a node station (ui/inspector/PlatformPicture.tsx:141), which T-5481 deletes with node stations |
| wasm/stations.rs:973 `anchor_plan` | rounds the click to 1 mm, clamps to the piece | keep (not a move) |
| wasm/draw.rs:79 `end_station_shift`, :133 `clear_station_ops`; wasm/crossings.rs, wasm/oneway.rs `clear_on` | move stations during track drawing and edits | out of scope (no station click) |
| wasm/links.rs:279-402 Construct | moves anchors only for the move plan (E2, the player's move) | no slide; unchanged |
Search used: rg `roomNear|roomSnap|levelNear|slid\(|noSnap|onlyRoomIssues|firstAccepted|likelyFirst` in app/src and checks;
rg `bare_end_at|anchor_clear_of|beside_level|anchor_joined|pair_beside|split_plan|SPLIT_ROOM` in sim/src/track.

## 4. Rows (docs/track-rules.md, "Stations and platforms")
New, Part B shape:
- R43 | A station click places the station at the clicked point of a track under the pointer, or is refused with its reason. | rule | `app/src/map/stationTool.ts` click (`firstAccepted` over `tk.alts`), `wasm/stations.rs` `anchor_plan` | `her_cases_tests.rs` `her_p1_station_stays_where_clicked_near_a_joint`, `wasm/station_sweep_tests.rs` `t5787_station_stays_where_clicked_near_a_joint`; `checks/t671-station-snap-check.mjs`
- E14 | A click within 5 m of a loose track end, or up to 30 m past it, places an end station on that end. | exception to R43 | `wasm/stations.rs` `bare_end_at`, `anchor_clear_of`; `app/src/map/trackSnap.ts` `danglingEndSnap` | `wasm/tests/reach_tests.rs` `a_station_near_a_bare_end_goes_on_the_end_and_a_junction_still_refuses`
- E15 | A click over another station's platform adds platforms to that station at its middle. | exception to R43 | `wasm/stations.rs` `anchor_joined`, `beside_level` | `wasm/station_join_tests.rs` `t5067_merge_only_within_twelve_percent_and_snap_pick_to_station`
Unchanged and enforced: R14, R36 (ghost = click), R41 (keeps "building state"), R42 (the refusal).

## 5. Files, minutes, strings, money, tests
- Production files (from trainworld/): app/src/map/stationSnap.ts, app/src/map/stationTool.ts, app/src/map/toolMarks.ts, app/src/map/tools.ts, app/src/map/trackSnap.ts, app/src/game/issues.ts, app/src/i18n/messages/en.json, app/src/i18n/context.json, docs/track-rules.md, docs/ui-building.md, docs/track-and-service.md
- Test and check files: sim/src/track/her_cases_tests.rs (switch on, rewritten), checks/t671-station-snap-check.mjs.
- Docs: docs/ui-building.md:804-821 "Room along the track" becomes a short "Where it lands" item (R43, E14, E15; refused
  spots say why; Ctrl only turns off the off-end snap); :813-816's Ctrl text for stations goes. docs/track-and-service.md
  :94-95 quotes the old refusal ("the end of a piece of track"): reword to the new string. Wiki: nothing names the slide.
- Minutes: about 45, one landing ("App logic" median 18 over 147 runs; this adds a Rust test, a check rewrite, four
  strings and three docs). Net lines about -150. No sim production change, no WASM rebuild needed.
- Routes and figures: none move (placement only). Saves: nothing stored changes.
- Money: a refused click charges nothing. Each try is the real edit (`attempt_with`, wasm/stations.rs:315 ->
  `run_answered`); a refusal applies nothing; the ghost's quote is the dry trial of the same ops (R36). The slide made
  extra tries; now there are fewer, no price path touched.
- Strings (old -> new, as shown; train text first, tram after a slash). Only one room reason shows at a time
  (`describeIssues`, game/issues.ts:178-185, order station, junction, joint, track end, spread):
  1. issues.platformJoint: "The platform would reach the end of a piece of track. Move it or shorten the platform." /
     "The stop would reach the end of a piece of track. Move it or make it shorter." -> "The track changes partway
     along the platform. Move it or shorten the platform." / "The track changes partway along the stop. Move it or
     make it shorter." (Joints are not drawn; the change a player sees is blueprint against built, a different track
     count, a sideways shift or another track kind.)
  2. issues.platformTooLong: "The track here is too short for this platform." / "The track here is too short for this
     stop." -> "The platform would run past the end of the track." / "The stop would run past the end of the track."
  3. New issues.platformStation (PlatformStation, today "There is already a station here."): "The platform would
     overlap another station." / "The stop would overlap another station." StationPorts keeps issues.stationHere.
  4. New issues.platformJunction (PlatformJunction, today "A station cannot be on a junction."): "The platform would
     reach a junction." / "The stop would reach a junction." StationJunction keeps issues.stationOnJunction.
  Reused unchanged: issues.platformNotLevel "The platform would be on a ramp.", issues.noRoomToSpread "No room to
  spread out tracks here.", issues.platformCrossing. Removed from the station tag: stopMarkers.addExact "Ctrl+click to
  place without snapping" (still shown for bus stops; its context.json note drops the station part).
  Changelog (raw, area track): "A station that doesn't fit where you click is refused with the reason; it no longer
  moves along the track to a spot with room."
- Tests:
  - her_cases_tests.rs:148 `her_p1_station_stays_where_clicked_near_a_joint` on `eased_joint` (docs/test-scenes.md),
    switched on. Premise first: `a.w.net.platform_continues_across(s.wide_piece, end at s.taper)` is None (the 12 m to
    4 m jog stops the walk, R42). Then Far (1000, 0) lands within 0.5 m (as now); Near (taper.x + 1) returns non-zero,
    `issue_kinds() == "PlatformJoint"`, and the station count is unchanged (placed nowhere).
  - checks/t671-station-snap-check.mjs: delete the `roomNear`/`levelNear`/`onlyRoomIssues` blocks (:53-59, :115-117's
    room callbacks, :119-165, the "moved for room" compare at :188). New: premise
    `layoutIssues(on(40, 0.2), 200)` is ['PlatformTooLong'], then `likelyFirst([on(40, 0.2)], issuesOf)` gives
    {spot: null, issues: ['PlatformTooLong']} ("60 m from a dead end: refused, not moved"), and the ramp spot
    `on(60, 0.45)` gives {spot: null, issues: ['PlatformNotLevel']}. `rampSpans`, `pointAlong` and ranking checks stay.
  - Must pass unchanged: station_sweep_tests.rs (:257, t5787_*), platform_tests.rs t5789, reach_tests.rs:259,
    station_join_tests.rs, template_tests.rs.
  - Game run ("App logic": typecheck + 1 run, `checks/play.mjs`), new game in one city, track by the player's path:
    built double, then a blueprint double drawn on from its end. (a) Hover 1 m on the built side of the boundary: ghost
    red at the cursor with string 1; click: nothing placed, cash unchanged. (b) Mid-double: lands under the cursor.
    (c) 20 m short of the blueprint's loose end: red with string 2, nothing placed. One screenshot of (a).
  - Proof: `npm run check --prefix app`, `agent_cargo.py test her_cases`, `node trainworld/checks/t671-station-snap-check.mjs`,
    `node trainworld/checks/i18n.mjs`, gates `--change feature`.

## 6. Overlap with open work
- t5670 (wasm/vias.rs, crossovers.rs, world/impact.rs, net/validate.rs, passing.rs, links.rs, turns.rs,
  docs/track-and-service.md): shares only docs/track-and-service.md; its hunk is at :2282-2286, this one :94-95. Text
  rebase only. **Can run beside it.**
- t5665 (net/paths.rs, runs.rs, platgoal.rs, net/stations.rs, service/build.rs, track/vias.rs, world/load.rs,
  service.rs): no shared file (this plan changes no sim production file). **Can run beside it.**
- t5682 (wasm/route_search.rs, lines.rs, platforms.rs, docs/track-rules.md; its tree also stopMarkers.ts:1292 comment):
  shares docs/track-rules.md (it edits R36 at :129; this adds rows after R42 at :86). Text rebase only. **Can run
  beside it.**
- Generated json in the trees (registry.json, market-rows.json, local-splits.json) is not touched here.

## Question for the orchestrator (not Anita's)
- Keep the two end-station snaps (5 m before a loose end in the sim, 30 m past it in the app) as exception E14? My
  pick: yes; a click there points at the end. Tell her after: a click 6-60 m short of a dead end, which used to become an
  end station, is now refused ("The platform would run past the end of the track."); click at the end or just past it.

## Deletes
symbols: roomNear, levelNear, roomSnap, slid, onlyRoomIssues, ROOM_ISSUES, ROOM_SPARE, MAX_SLIDE
net lines: <= -120

## Brief decisions
1. Delete the app's room retry (`roomNear`, `levelNear`, `roomSnap`, `slid`, `onlyRoomIssues`) and the `roomOf`
   parameter of `firstAccepted`/`likelyFirst`; the tracks under the pointer (`tk.alts`) stay the only alternatives, with
   past-the-end hits kept only when nearest.
2. Built|blueprint joints stay refused: R41 and `anchor_continues_across` unchanged (two conditions plus untested
   half-built station loops in loops.rs is not simple).
3. Keep the end-station snaps (E14) and joining a station by clicking over it (E15) as named exceptions to new R43.
4. Strings: rewrite issues.platformJoint and issues.platformTooLong; add issues.platformStation and
   issues.platformJunction (with the tram select) for the platform refusals; list them old -> new for her.
5. Existing tests are the spec; switch on her_p1 rewritten as section 5 says, premise first. No sim production edit.
