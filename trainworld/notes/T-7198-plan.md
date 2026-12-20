# T-7198 plan: line edits keep the line broken instead of refusing

**Call made mid-build, 12-20 13:57 (orchestrator, to t7198):** Diagnosis: trainworld/notes/T-7198-diagnosis.md (Neon). The failing test is your own new one, t7198_short_room_lengthens_and_breaks_the_line: lengthening a built station is final on master (no undo entry), so assert that instead (returns 0, platform 380 m, line broken with an empty path, undo() == 1), dropping the undo-to-340 part. That is your own test, so no ask. Then rerun the Rust tests in full, the one game check, typecheck and gates, and report.

**Call made mid-build, 12-20 14:10 (orchestrator, answering t7198's question 1):** Yes, isolate, in the same game, with one extra run at most: after the setup alone (before your edit), after the edit, after the undo, read the banners each time. If the I5 or phase-table banner shows after setup alone, it is not yours: don't fix it, report the exact setup steps and banner text so it is filed separately, and report Fate: done for T-7198. If it appears only after your edit or undo, it is yours: fix it if it's in your change, else report Fate: left with what you saw. Question: "T-7198 full Rust green. NYC play.mjs edits two across lines, then setStops adding an isolated station and undo, confirmed running [3,4,5] -> broken [3,4,5,14] -> running [3,4,5]. Harness failed I5 parted rails found later, two T-3896 phase tables 54 vs 108 read whole. Budget one game check. May I isolate setup vs edit vs undo in the same game and address a regression if in scope, or stop and report left? I recommend isolating first because the edit result is correct but the banner may reflect a separate existing issue."

**Call made mid-build, 12-20 14:12 (orchestrator, answering t7198's question 2):** I5: not yours, it shows after setup alone; report its setup steps and banner text for a separate task. The phase-table console error is different: it shows only after your edit, and on master that edit (stops with no route) was refused, so a broken line with stops reaching the phase tables is a new state your change creates. Treat it as yours: find why the tables read 54 vs 108 for that line. If the fix is in or next to your change, make it and rerun once; if it needs files well outside your plan, report Fate: left with the cause and the place. Question: "T-7198 mixed result from the authorized isolation. Setup alone has red I5 parted rails found later (4 examples, line 0 piece 6 to 6 pair 2 m); same count and worst after setStops and undo. No other banner. Separate T-3896 console.error only after setStops and undo each, phase tables 54 vs 108 read whole, in stateRowsPhases.ts. Both edits ok and statuses correct. Does your Fate done for setup I5 apply, filing the phase cache console fallback separately too, or Fate left for console error? I favor separate follow-up because the phase cache and fallback are outside the settled files, and will inc"

Written 12-20 against master 368f66eb0 (T-7162, T-7165, T-7190, T-7210 landed). Paths are under
`trainworld/sim/src/track/` unless they start with `app/` or `docs/`. Nothing here was run.

**Where this differs from the task as filed (9c):**
- **Waypoint add and move are split out** into a follow-up task (end of this plan). With no route there is no hop to put
  the waypoint in, and a waypoint has no picked direction to call "wrong way". Both need their own call.
- **The One way / Both ways toggle keeps its refusals.** `NoLapBack` is one-way track the wrong way, which her rule keeps.
  `had_ret_via` is a return waypoint the single lap can't hold, so the setting can't exist at all.
- **Open loop, end at, drop stop and drop crossover already never refuse.** Removal falls back to `commit_unrouted`. The
  diagnosis listed open loop, but master can't refuse it for no route.
- **The one-way test looks at the hops an edit adds, for every edit, stop clicks too.** Today a stop click tests every hop
  touching the clicked station, so a line already blocked on an old hop is refused. It won't be any more.
- **No goal gets less true (9b).** Track 9 lists no refusal for a lengthening that leaves a line with no route, so it gets
  truer. Track 6 does too: the player's stop order is kept.

## Simplest model and invariant
- **Invariant:** a line edit stores what the player asked for, and the route is worked out from it. An edit is refused
  only when the line can't hold what was asked: not a station, a ferry port, tram track for a train, the same platform twice
  on an exact line, money, a hop the edit adds that runs against one-way track, or a one-way waypoint passed backwards
  (R52). Every other edit applies; if no route closes, the line is stored broken with no path (T-7190).
- **One owner for "no route":** T-7162's `finish_stop_click` becomes `finish_line_edit`, and every line edit that can fail to
  route ends in it. Still refusing today: `commit_stop_edit` (`set_stops`, `set_line_with_trains`), `turn_end`,
  `set_stop_pick`, and lengthening (`lengthen_op` through `relay_broken(refuse)`).
- **Why nothing simpler works:** the fallback can't sit inside `commit_line` / `commit_order`: three callers need its `Err`.
  `commit_line_in` tries R77's reordered candidate first and must still try the player's order; `toggle_stops` turns a
  failure into a split replay; `set_line_one_way` falls through to its own `Op::Line`. So each caller runs the one step.
- **Track rules: 0 rows added, 0 removed, 2 rewritten shorter.** Each loses a condition (Track 8).
  - **E32 (18 words):** "With automatic crossovers on, lengthening removes the crossovers its platform reaches and
    re-lays the lines that used them." "And is refused where one then has no route" goes: R33 already breaks such a line.
  - **R52 (19 words):** "When a reorder reverses stops around a one-way waypoint, it moves to the run passing it the
    right way." Its "else the reorder is refused" goes: it is the only sane reading of the one-way rule at the top.
  - **Top paragraph (not a row):** "a stop click is refused only for one-way track the wrong way; any other click..." becomes
    "a line edit is refused only for one-way track the wrong way; any other edit...".

## Changes
- **wasm/platforms.rs**
  - `finish_stop_click` becomes `finish_line_edit(id, d, allow_dup, keep_kind, kind, res)`; `station` goes. Its first arms
    keep their refusals (offer, money, the issue list plus `PlatformTwice`, `Err(Tram | OneWay)`). The fallback arm, in
    order: `settle_edit(keep_kind)` false refuses `OneWayReach` (R52; today ignored); a duplicate platform refuses
    `PlatformTwice`, not `LinePath`; `added_hop_refusal` (replacing `train_kept_off(line_stops, station)` and
    `one_way_blocked`) refuses `TramTrack` or `OneWayReach`; otherwise `commit_unrouted`.
  - `commit_unrouted` gains `kind`: Priced commits with `commit(op, EditMode::free(false))`, others with `run_answered`.
    `commit_order`'s one-station branch builds the same op today and calls it instead. `platform_stop`,
    `add_exact_stop_after`: renamed call.
- **wasm/lines.rs**
  - `added_hop_refusal(&self, id: u32, d: &LineData)` (new): the hops of each run of `d.runs`, as node pairs, that line
    `id`'s stored run lacks (all of them for a new line, `line_ok(id)` false, as `new_dup_refused` does), each through
    `hop_refusal`.
  - `hop_refusal(a, b, tram)` (new): a train line joined only by tram track gives `TramTrack`; `first_blocked(&[a, b])`
    `Some(true)` gives `OneWayReach`. `no_route` keeps its one two-stop caller (`refuse_no_insert`) and reads it too.
  - `commit_stop_edit`: the `no_route` arm goes; the whole result goes to `finish_line_edit` (Priced for a new line).
  - `turn_end`: its result goes to `finish_line_edit` with `keep_kind` true; "no loop offered here" still refuses.
  - `stop_passed`, `add_stop`, `one_way_stop` (three calls), `refuse_no_insert`, `add_stop_with`: the rename only.
- **wasm/stopchip.rs `set_stop_pick`:** the whole result goes to `finish_line_edit`; the early heading refusal stays.
- **wasm/crossovers.rs `run_line_turnbacks_core`:** the duplicate refusal is `PlatformTwice`.
- **wasm/stations.rs `lengthen_op`** re-lays lines without refusing; its map keeps only `built`, the `runs_join` read goes.
  **wasm/turns.rs `relay_broken`** loses `refuse`, `fallback_node` and its `Err` branch (a line that doesn't rejoin is
  taken back out, as now); update the call in `relay_station_ops`.
- **net.rs `Issue`:** new `PlatformTwice { line }`, also listed in copy.rs `named` and world/history.rs `recheck_issues`.
- **App:** issues.ts `TEXT` maps `PlatformTwice` to `issues.platformTwice`; en.json "This line already stops at this
  platform."; context.json "Refusal when adding a stop to an exact line: it already stops at that platform.";
  protocolEdits.ts `EditOp`, turnEnd comment: "Refused with LinePath" becomes "refused only for one-way track the wrong way".
- **Docs:** track-rules.md, the three rewrites (E32's Check names the renamed test). track-and-service.md, lengthening:
  "If a running line has nowhere left to turn back, the game refuses ... on either side." becomes "A running line left
  with nowhere to turn back is broken (R33)."; platform clicks: T-7162's leftover "neither reaching it, refused
  (`LinePath`...)" becomes "neither reaching it, the stop is added and the line is broken".

## Readers, from a search (owner in bold)
- `finish_stop_click` -> **platforms.rs `finish_line_edit`**: lines.rs:237, :421, :461, :506, :550, :1200, :1234;
  platforms.rs:445, :510. New callers: lines.rs:1241-1243, :921-922; stopchip.rs:76-79.
- `commit_unrouted` (**platforms.rs**): platforms.rs:1123, :1198; plats_tests.rs:86, :110 (gain the kind); replaces the copy
  at platforms.rs:1209-1214.
- `one_way_blocked` (lines.rs:1209): its only reader, platforms.rs:1119, moves to **lines.rs `added_hop_refusal`**.
- `train_kept_off` (**lines.rs:1472**): lines.rs:545, :1194 and platforms.rs:1421 stay; platforms.rs:1113 is replaced.
- `no_route` (**lines.rs:1250**): lines.rs:1203 stays, :1243 goes. `first_blocked` (lines.rs:1275): :1216, :1258, :1263.
- `new_dup_refused` (**runs.rs:398**): crossovers.rs:1169 (refusal at :1177); platforms.rs:623, :970, :1089, :1116
  (refusal at :1117).
- `relay_broken` (**turns.rs:720**): stations.rs:1480, turns.rs:772.
- `lengthen_op` (**stations.rs:1435**): stations.rs:1196, :1785.
- `Issue` (**net.rs:957**): copy.rs:96; world/history.rs:499-508; wasm.rs:615 and lines.rs:1061 (no edit); issues.ts:52.
- App entry points (none relabels these refusals, so no edit): clockEdits.ts:370, :445, :507, :591.

## Deletes
- `one_way_blocked`; `no_route`'s own tram test; `commit_stop_edit`'s `no_route` arm.
- The no-route refusals in `turn_end` and `set_stop_pick`.
- `relay_broken`'s `refuse`, `fallback_node` and refusal branch; `lengthen_op`'s `joined` bookkeeping.
- `commit_order`'s copy of `commit_unrouted`; the two `LinePath`s used for a duplicate platform.
- **Kept:** `VIA_REFUSED`, `viaWhy`, `issues.viaRoute` (the follow-up decides); `issues.insertStop` (lineTool.ts:383, a
  refusal with no issue, T-7162's area).

## What the player will see
These edits now apply even when the line then has no route: reordering stops in the stop list, closing or opening a loop,
looping back at an end, and picking which station a stop uses. Before, they were refused with "No track joins these
stations in this order." Now the line shows it isn't running, and undo brings it back. Lengthening a platform so that a
line has nowhere left to turn back now goes ahead and leaves that line broken, instead of refusing with a "no room for
crossovers" message. An edit that would run a line the wrong way along one-way track is still refused. Stopping twice at
one platform is refused with "This line already stops at this platform."

Changelog (one raw item, `--fix`, area lines): "Stop list edits, loop changes, stop picks and platform lengthening no
longer refuse when the line can't find a route; the line keeps your change and shows it isn't running."
New string for review: `issues.platformTwice` "This line already stops at this platform."

## Not asked for
- When an edit leaves a line broken, should the bottom notice say so ("Line 3 isn't running now")? Today the line's own
  state is the only sign. I lean to wait for T-7199's named place and add it there.
- T-6911 (P4, a line may stay incomplete while edited) is mostly done by T-7162 and this. Close it after the follow-up?

## Follow-up task (the split)
"Waypoint edits keep the line broken instead of refusing" {L:track-rework}: about 45-60 min, Neon, after T-7198. When
`put_line_via`'s `via_slot` finds nothing, the waypoint goes in with no route, in the given hop (`add_line_via_at`), the old
one (`move_line_via`), else the run-0 hop with the shortest straight-line detour (`via_xy`). Its planner decides whether
`VIA_REFUSED`, `viaWhy` and "No route passes this track." go, and whether a one-way waypoint pinned to a run stays refused
(vias_tests.rs:294).

## Edit time and derived state
- **Edit time ok.** The new work runs only after a route search has failed: one `hop_way` per added hop, usually 1-2, about
  2 per moved stop for a full reorder. No whole-world scan in a loop over lines or stops, no cache skipped, nothing per
  preview: a hover is still the same dry run (R36). Lengthening does less work than now.
- **Derived state: none.** A broken line stores its stops and settings with no path (T-7190). The route is worked out on
  load and on each edit, as now.

## Production files
- trainworld/sim/src/track/wasm/platforms.rs#finish_stop_click#commit_unrouted#commit_order#platform_stop#add_exact_stop_after
- trainworld/sim/src/track/wasm/lines.rs#stop_passed#add_stop#one_way_stop#refuse_no_insert#one_way_blocked#add_stop_with#commit_stop_edit#no_route#turn_end
- trainworld/sim/src/track/wasm/stopchip.rs#set_stop_pick trainworld/sim/src/track/wasm/crossovers.rs#run_line_turnbacks_core
- trainworld/sim/src/track/wasm/stations.rs#lengthen_op trainworld/sim/src/track/wasm/turns.rs#relay_broken#relay_station_ops
- trainworld/sim/src/track/net.rs#Issue trainworld/sim/src/track/wasm/copy.rs#named trainworld/sim/src/track/world/history.rs#recheck_issues
- trainworld/app/src/game/issues.ts#TEXT trainworld/app/src/workers/protocolEdits.ts#EditOp trainworld/app/src/i18n/messages/en.json trainworld/app/src/i18n/context.json
- Tests: trainworld/sim/src/track/wasm/stop_edit_tests.rs#t7198_list_edits_keep_the_line_broken#t6972_refused_click_after_hover_reuses_its_answer trainworld/sim/src/track/wasm/exact_tests.rs#t7198_duplicate_platform_names_its_reason trainworld/sim/src/track/wasm/tests/reach_tests.rs#t6340_short_room_squishes_then_names_the_station trainworld/sim/src/track/wasm/vias_tests.rs#t6022_unreachable_waypoint_breaks_line trainworld/sim/src/track/wasm/plats_tests.rs#broken_line_adds_beside_interior_pick#ring_compares_against_arrival
- Docs: trainworld/docs/track-rules.md trainworld/docs/track-and-service.md
- **Overlap:** T-7199's plan works in gap.rs and the map's marks, untouched here. Both may edit track-rules.md, other rows.

## Tests, done command, fixture
- **`t7198_list_edits_keep_the_line_broken`** (new, stop_edit_tests.rs), on T-7162's fixture: the isolated double beside
  `scenes::double_line()`, IsoA and IsoB placed by `add_station_as` (exact_tests.rs `t7162_stop_clicks_commit_unrouted_and_refuse_wrong_way`).
  It shows: `set_stops` adding IsoA returns 0, keeps the given order and leaves the line broken with an empty path, and undo
  restores it running; `set_stops` whose added hop runs against one-way track (`set_edges_oneway`) is refused `OneWayReach`,
  stops unchanged.
- **`t7198_duplicate_platform_names_its_reason`** (new, exact_tests.rs): an exact line pinning one platform at two interior
  visits, sent straight to `finish_line_edit` (as plats_tests calls `commit_unrouted`), refuses `PlatformTwice`.
- **Expected results this plan changes; the builder flips them without asking:**
  - reach_tests.rs `t6340_short_room_squishes_then_names_the_station`, renamed `t7198_short_room_lengthens_and_breaks_the_line`:
    lengthening to 380 returns 0, the platform is 380 m, line `l` is broken with an empty path; undo restores all three.
  - vias_tests.rs `t6022_unreachable_waypoint_breaks_line` (:419): `set_stops` returns 0, the line stays broken with its
    waypoint and the given stops; then `undo()`, so the rest runs as before.
  - stop_edit_tests.rs `t6972_refused_click_after_hover_reuses_its_answer`, part 2 only (:193-220; found by the plan check).
    It moves `l_spur`'s stop at B to B's other eastbound platform while the line's old return hop B to C already runs
    against the one-way spur. The move adds no hop, so under the invariant it applies and the line stays broken. Its
    refusal came from `one_way_blocked`'s "any hop touching the station" test, which this plan replaces on purpose (the
    difference at the top). New expectations: `can_platform_stop` gives `PlatReach::Ok`; `stop_memo.outcome` still holds
    `Refused` (`commit_order` caches its own `Err` before `finish_line_edit` commits unrouted); `platform_stop` returns 0
    with 0 search states (the memo is still reused), then `undo()`; after the B3 edit `platform_stop` returns 0 and
    searches again (> 0). The `OneWayReach` asserts go and the comment at :193-196 is rewritten. If the 0-search assert
    fails (the unrouted commit searching), stop and report. Parts 1 and 3 stay as they are.
- **Must pass unchanged:** `t7162_stop_clicks_commit_unrouted_and_refuse_wrong_way`, t6972 parts 1 and 3,
  vias_tests.rs:668 (R52), loop_way_tests.rs:94 and balloon_tests.rs:511 (`NoLapBack`), tram_tests.rs:90 (`TramTrack`, new
  line), stop_edit_tests.rs:226 (money), turn_tests.rs:113 (no offer). Any other changed expectation: stop and report.
- **Done:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`; `npm run check --prefix trainworld/app`;
  `node trainworld/checks/i18n.mjs`; `node trainworld/checks/gates.mjs --change feature`.
- **Budget:** "Trip figures, sim" without `--full`. No running line's route moves and the load path is untouched, so no NYC
  figure diff, game run, WASM build or held-saves run.

## Estimate
T-7162 (+187/-166, the same step for stop clicks) took about 4 h wall, mostly 12 fixture reruns; T-7190 (+83/-43) about
2 h 50 with review; T-7210 (+13/-7) about 1 h (landings.jsonl:1265-1276). This is about 120 lines over 9 files, fixture
already built: **about 75-90 min, Gemini Neon.** The waypoint follow-up: about 45-60 min more.

VERDICT: simplest
