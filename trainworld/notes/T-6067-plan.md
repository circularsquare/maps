# T-6067 plan: a refused station says what is in the way and how far to move it

**Orchestrator 18, 12-10 (t6067's question):** at a single | double joint, a click on the single side lays the station's passing loop up to the joint, so double meets double out of line: the refusal is Shift there, and Count only for a click on the double side (a_joint_that_cannot_be_merged_says_so and t5418 expect that). The draw.rs part is dropped (T-6099 deleted it). `short` goes from the issue if only tests read it.

**Her wording, 12-10 ~18:35 (overrides the strings below and the fold-in line):** "i kinda disagree that a platform needs straight track along its length, stations definitely go on curves all the time. i think maybe we should reword this to like "track spacing changes along the platform." and liek "only room for a platform of up to length x here"". So `platformShift` = "The track spacing changes along the platform." and `platformFit` = "Only room for a platform up to {length} here." (tram: "Only room for a stop up to {length} here."). Her words, so no further string review on these two.

**Folded at launch (orchestrator 16, from notes/T-6067-check.md, PASS WITH FIXES):** (1) `roomKind` stays in stationSnap.ts (or a pure helper with no imports), never in issues.ts: t671-station-snap-check.mjs runs stationSnap.ts in Node. (2) The first-frame guess has no anchor station's node id: pass no node (u32::MAX) for anchor hits, so the dot never sits on the piece end. (3) stationTool.ts `checkGhost` and `refreshGuess` compare `mark` as well as `why`; the held-refusal branch keeps `was.mark`; `LAYOUT_ISSUES` matches by the colon prefix there too; `describeIssue` takes an optional `station` flag passed from `describeIssues`. Strings (her 12-10: "i dont really like when we tell the player what to do ... just giving information is good enough", text-style.md correction 28; Neon pass artifacts/trainworld/review/t6067-strings-pass2-2026-12-10.md): refusals state what is in the way, never what to do. `platformShift` "The track shifts sideways partway along the platform."; NO `platformMove` string and no distance sentence (the red dot shows where); `platformFit` becomes "Room for a platform up to {length} here." (tram: "Room for a stop up to {length} here."); `platformNoRoom` "No room for a platform here." (tram: "No room for a stop here."); `stationCurveTight` stays unchanged (no added sentence). Trams get the "stop" form on every platform string. This overrides the plan's string list below, and its "how-to sentence" part goes. Launch after T-6099 lands (it deletes with_clear and the clear_* refusals this plan's draw.rs part touches); re-read draw.rs then and drop that part if nothing is left of it.

Written 12-10 against master 3b23969cd. Paths are under `trainworld/` unless they start otherwise. Nothing here was run.
Her case (artifacts/trainworld/review/her-8800-2026-12-10/track-changes-partway-alert.png): a station on a curve over a
joint, refused "The track changes partway along the platform." She can't tell what changes or where to put it.

## Simplest model and invariant
- **Why the text is vague today:** `anchor_continues_across` (net/stations.rs) knows exactly why a platform can't run on
  across a joint (a track that doesn't continue one to one, another track type, built against blueprint, a sideways
  jog, a turnout), but returns a bare `None` for all of them. `check_anchor` then guesses the reason again from the
  node's port count (2 ports = "PlatformJoint"), `check_station` does the same guess a second time, and the page's
  `roomIssue` (app/src/map/stationSnap.ts) a third. The metres the platform is short by are never kept either.
- **Store once:** the walk records, at the moment it stops, what stopped it. `anchor_continues_across` returns
  `Result<.., Meets>` instead of `Option`; `PlatformStop` keeps that `meets`. One sim function, `Network::room_issue`,
  turns the walk's stops into one refusal with the metres; one app function, `platformRoom` in issues.ts, turns that
  refusal into words, and the station tool draws a dot at the node it names.
- **Invariant:** every platform room refusal is one `Issue::PlatformRoom { node, meets, at, short, room }` built by
  `room_issue` from the walk's own stop record (what, at which node, how many metres short, how long a platform fits
  when moving can't help). Nothing turns a port count into a reason except where there is no walk (the page's
  first-frame guess, legacy node stations), and those say `Joint` (unnamed) rather than guess a change.
- **`Meets`:** End (loose end, or a loop of track shorter than the platform), Station, Junction (3+ ports, turnout,
  tracks splitting onto two pieces, a crossing move), Count, Kind, Built (built against blueprint, piece or per-track
  `planned`), Shift (`in_line` fails), Joint (unnamed). At a 2-port joint whose two pieces have different track counts
  the reason is Count whatever check failed first (a double's outer track running on into a single also fails `in_line`,
  and "the number of tracks changes" is what she sees).
- **Why nothing simpler works:** rewording the one string can't name the change, because the reason is thrown away
  before any text is made. Re-checking the joint inside `check_anchor` after the walk would be a second copy of R41,
  the drift `roomIssue` already shows. A new variant per change would grow the four-way branch that the readers
  below already treat as one (each of them matches all four variants together).

## Which refusals share the problem
- **Folded (no "where", no "how far" today):** PlatformTooLong, PlatformStation (walk stop, and overlap with another
  anchor on the same piece), PlatformJunction, PlatformJoint. All become `PlatformRoom`.
- **Reworded only:** StationCurveTight (her "curve"): names what, not how. A how sentence, no distance (the tight curve
  is the imported piece's, so there is nothing to measure).
- **Left:** PlatformCrossing already says what to do. PlatformNotLevel: the ramp is drawn, and a distance needs its
  extent (not a walk stop); fold later only if a player asks. NoRoomToSpread is room beside the track. The rest
  (StationPorts, StationJunction, IslandHere, PlatformsThere, SplitPoint, OneTrackHere, busway, water) already say
  what to do or have no "move it" answer.

## Changes
- **net.rs `Issue`:** PlatformTooLong, PlatformStation, PlatformJunction, PlatformJoint go; `PlatformRoom { node, meets:
  Meets, at: u32 (the node the walk stopped at, u32::MAX when none), short: f32 (m the platform must move away), room:
  f32 (longest platform that fits between the two stops, m; -1 when moving by `short` fits it) }`. `Meets` is a small
  `Copy` enum beside it.
- **net/stations.rs**
  - `anchor_continues_across` returns `Result<(next_e, end, keys), Meets>`, each early return naming its reason, with
    the Count rule above applied once at the end of the failure path.
  - `platform_walk_from`: a seen piece stops with End; `PlatformStop` gains `meets`.
  - `platform_continues_across` keeps `Option` (`.ok()`), and a new `platform_stop_reason(e, which) -> Option<Meets>`
    (or the Result itself) serves the her-cases test.
  - New `room_issue(n, piece, mid, keys, sides, clear)`: per stopped side, short = clear + that station's reach -
    covered. None if no side is short. Else the side with the larger short is reported (`at` = its stop node). Room:
    if the other side stopped too, room = the two sides' covered minus their station reaches and 1 m each; if that
    side is free, walk it once more with reach `clear + short`, and if it now stops, room as before; room -1 when it
    stays free or room >= the platform.
  - `check_anchor`: the per-side port classification goes; it calls `room_issue` once. Its two overlap pushes
    (PlatformIndex and `platforms_on` branches) become `PlatformRoom` Station with `at` the other station and short the
    smaller overlap, room -1. The no-platform case at its top becomes End with no numbers.
  - `check_station` (legacy node and bare-end stations, no walk): meets from the far node (station, End, Junction by
    ports) and at a 2-port node from `anchor_continues_across(e, far end, all keys)`'s Err, else Joint (the speed
    limit or ramp difference only `alike_across` sees). A node station can't slide, so room is always set: a terminal's
    `len - 1 - other reach`, a through station's twice the smaller side.
- **wasm.rs `issue_kind`:** an arm `PlatformRoom:<meets>:<at>:<short>:<room>` (one decimal), as AddTrack has.
- **wasm/draw.rs** `clear_station_ops`, `clear_on`, `clear_lines`, `with_clear`: their fallback PlatformJoint becomes
  `PlatformRoom` Joint with no numbers (a constructor on `Issue` keeps it one line each).
- **wasm/stations.rs `station_ops_with`, wasm/copy.rs `named`, wasm/rebuild.rs `culprits`, world/history.rs
  `recheck_issues`:** four arms become one.
- **app/src/game/issues.ts**
  - New `platformRoom(kind, station)`: the what sentence from meets (End, Station, Junction reuse today's strings;
    Count, Kind, Built, Shift new; Joint today's "changes partway"). With `station` (a station trial, the flag
    `describeIssues` already takes) it adds the how sentence: room < 0 gives Move with `short` rounded up to 5 m;
    room >= the kind's minimum platform gives Fit with room floored to the platform step (20 m, rail and tram); less
    gives No room. Without `station` (track edits under a platform) only the what sentence: "move it" would be wrong
    there.
  - New `roomMark(kinds)`: the `at` node of the room kind `describeIssues` picks, so the dot and the text always come
    from the same kind. `describeIssue` sends `PlatformRoom:` kinds to `platformRoom`; the four TEXT entries go; ROOM
    becomes PlatformRoom, NoRoomToSpread, matched by the part before the first colon.
  - New `roomKind(meets, node)`: the one TS writer of the kind shape, for the page guess.
- **app/src/map/stationSnap.ts `roomIssue`, `joinThrough`, `layoutIssues`:** the guess emits `roomKind` with End,
  Station, Junction from the node, Joint where platNext stops at a 2-port node, and the node the walk stopped at. No
  numbers: the page can't name the change, so it doesn't pretend to.
- **app/src/map/toolParts.ts:** `LAYOUT_ISSUES` matched on the part before the first colon; `Verdict` gains `mark?:
  [lx, ly]`.
- **app/src/map/stationTool.ts `guessFor`, `checkGhost`:** each Verdict gets `mark` from `roomMark` (node position
  from `world.peek().nodes`, `toLocal`). In `guessFor`, while sliding near a shown room refusal (`nearShown`), the
  guess keeps the shown `why` and `mark` until the worker answers, as the held ok-guess does: the page's
  unnamed guess never replaces a named answer, so the text doesn't flicker on every move.
- **app/src/map/toolMarks.ts** (the station refusal branch): shows `tk.ring` as `snap-ring branch` (the red dot the
  track tool already uses) at `v.mark`; hidden otherwise, as now.
- **i18n:** en.json and context.json only; missing keys show English until the l10n batch after she acknowledges.

## What the player will see
Hovering a station where it doesn't fit, the red tag names what is in the way and how far to move, and a red dot marks
the joint, track end, junction or station it runs into. Her case would read "The tracks shift sideways partway along
the platform. Move it at least 25 m away." (if her joint is a taper; built against blueprint would say so instead).
Where no spot on that stretch fits, it says how long a platform fits. Track edits refused under an existing platform
say only the what sentence. Strings (tram forms say "stop" for "platform"):
- `issues.platformJoint` (kept for unnamed joints, reused): The track changes partway along the platform.
- new `issues.platformCount`: The number of tracks changes partway along the platform.
- new `issues.platformKind`: The track type changes partway along the platform.
- new `issues.platformBuilt`: Built and blueprint track meet partway along the platform.
- new `issues.platformShift`: The tracks shift sideways partway along the platform.
- new `issues.platformMove`: Move it at least {distance} away.
- new `issues.platformFit`: Make the platform {length} or shorter.
- new `issues.platformNoRoom`: There's no room for a platform here.
- `issues.stationCurveTight`: The track curves too tightly here for a station. -> The track curves too tightly here for a
  station. Place it on a straighter stretch.
- Reused, unchanged: `issues.platformTooLong`, `issues.platformStation`, `issues.platformJunction`.
- Changelog: one item (build, `--fix`): a refused station says what is in the way, how far to move it, and marks the spot.

## Readers, from a search (owner: `Network::room_issue` for the issue, `platformRoom` for its words)
- **The four variants:** net.rs:965-972; built at net/stations.rs:1120-1126, :1158, :1193-1199, :1216, :1226;
  wasm/draw.rs:134, :155, :190, :212, :231, :241; matched at wasm/copy.rs:90, wasm/rebuild.rs:968-971,
  world/history.rs:378-381, wasm/stations.rs:858, wasm/lanes_tests.rs:1188; worded by wasm.rs:571 (default arm).
- **Their kind strings:** app issues.ts:38, :45, :47, :48, :178; toolParts.ts:55 (read at stationTool.ts:962);
  stationSnap.ts:170-175, :206, :214; checks/t671-station-snap-check.mjs:59, :67, :81, :83, :85, :90, :96, :100;
  Rust: her_cases_tests.rs:188; lanes_tests.rs:958, :961, :1423, :1476, :1601; offset_tests.rs:2184, :2406;
  station_sweep_tests.rs:165, :263, :265, :321, :351; tests/platform_tests.rs:228, :332, :339; tests/reach_tests.rs:16,
  :19, :27, :232, :288; tests/station_tests.rs:131; tests/stroke_tests.rs:517.
- **`anchor_continues_across`:** net/stations.rs:1299 (walk), :1557 (`platform_continues_across`).
- **`platform_continues_across`:** wasm/snapshot.rs:450-451, her_cases_tests.rs:175. platNext and its readers
  (stateRowsParts.ts:438-506, stationSnap.ts:208) are unchanged.
- **`PlatformStop`:** built net/stations.rs:1307; read :1189, :1397, wasm/polylines.rs:799, :828 (new field ignored).
- **Verdict.why:** stationTool.ts:926, :930, :937, :971-975, :985; toolMarks.ts:310.
- **Docs:** docs/track-and-service.md:95, docs/ui-building.md:807, docs/track-rules.md R42.

## Deletes
- Issue variants PlatformTooLong, PlatformStation, PlatformJunction, PlatformJoint (one `PlatformRoom`).
- The port-count reason in `check_anchor` and in `check_station` (two copies; `room_issue` and the walk's record).
- issues.ts TEXT entries for the four kinds; the four names in `ROOM` and `LAYOUT_ISSUES`.
- The four-arm matches in copy.rs, rebuild.rs, history.rs, wasm/stations.rs (one arm each).

## Edit time and derived state
- **Station preview (every pointer move, worker `checkStation`):** the walk already runs; carrying the reason is an
  enum in a Result. Only on a refusal: one more walk of the free side, a few hops at most, and one formatted string.
  Nothing scans the world, loops over stops, pairs or lines, or skips a cache.
- **Page guess (every pointer move):** builds the same strings it builds now; the dot is one map lookup and one
  `toLocal`. No new walk on the page.
- **Every edit (`validate` through `PlatformIndex`):** unchanged unless a station is refused; then the one extra walk.
- **Derived state: none.** The reason lives in the walk's stop, made fresh on each walk; nothing is stored or synced.

## Done command, tests, fixture, budget
- Commands: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`; `npm run check --prefix trainworld/app`;
  `node trainworld/checks/t671-station-snap-check.mjs` (no URL); `node trainworld/checks/i18n.mjs`;
  `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then one `checks/play.mjs` run; `node
  trainworld/checks/gates.mjs --change fix`.
- Tests (each shows one claim):
  - `tests/platform_tests.rs a_joint_that_cannot_be_merged_says_so`: the two built/blueprint cases give Built, the two
    single/double cases Count, and a near click's short is half the platform + 1 m minus its distance to the joint
    (within 1 m), room -1.
  - `her_cases_tests.rs her_p1_station_stays_where_clicked_near_a_joint` (`scenes::eased_joint()`): the taper's
    reason is Shift, and Near (1 m past it) is refused as Shift with short about 60 m.
  - `wasm/lanes_tests.rs t5418_unjoinable_inline_node`: the high-speed piece gives Kind.
  - `tests/reach_tests.rs platform_room_refusals_name_what_is_reached`: End, Junction, Station, with `at` the node reached.
  - New, from `scenes::straight(2, 3000, &[])`: split at 1400 and 1550 with `add_point`, construct the two outer
    pieces, a 200 m station at 1475 is refused Built with room about 148 m (Fit text: 140 m).
  - t671-station-snap-check.mjs: the guess kinds carry End, Junction, Station, Joint and the stop node; the T-5446 block
    compares kinds with the node field left out (an anchor station has no node on the page).
  - Other sites that compared "PlatformJoint" exactly compare the meets they set up; `contains` sites use `PlatformRoom:`.
- **Stop rule:** if any of the first three tests gives Joint (unnamed) for its case, stop and report the case, the
  kind, and which check in `anchor_continues_across` failed.
- **Game run:** new game, a double drawn in two strokes, the first constructed; hover a station across the joint;
  one screenshot of the tag and the dot (artifacts/trainworld/review/t6067-dot.png).
- **Budget:** App logic: typecheck + 1 game run; Rust tests without `--full` (no route or capacity change). No benchmark.

## Production files
- Code: `trainworld/sim/src/track/net.rs#Issue#Meets`;
  `trainworld/sim/src/track/net/stations.rs#check_station#check_anchor#room_issue#platform_walk_from#platform_continues_across#anchor_continues_across#PlatformStop`;
  `trainworld/sim/src/track/wasm.rs#issue_kind`;
  `trainworld/sim/src/track/wasm/draw.rs#clear_station_ops#clear_on#clear_lines#with_clear`;
  `trainworld/sim/src/track/wasm/stations.rs#station_ops_with`; `trainworld/sim/src/track/wasm/copy.rs#named`;
  `trainworld/sim/src/track/wasm/rebuild.rs#culprits`; `trainworld/sim/src/track/world/history.rs#recheck_issues`;
  `trainworld/app/src/game/issues.ts#TEXT#ROOM#describeIssue#describeIssues#platformRoom#roomMark#roomKind`;
  `trainworld/app/src/map/stationSnap.ts#roomIssue#joinThrough#layoutIssues`;
  `trainworld/app/src/map/toolParts.ts#LAYOUT_ISSUES#Verdict`; `trainworld/app/src/map/stationTool.ts#guessFor#checkGhost`;
  `trainworld/app/src/map/toolMarks.ts#placeMarks`.
- Tests: the files in the readers list under "kind strings", plus `trainworld/checks/t671-station-snap-check.mjs`.
- Locale: trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json.
- Docs: docs/track-and-service.md (the refusal sentence), docs/ui-building.md (the kind name), docs/track-rules.md R42
  (Code: `room_issue`; Test: the four tests above).
- Overlap: T-6062 (running) changes station code; launch after it lands if its files include net/stations.rs,
  wasm/stations.rs or world/history.rs.

## Estimate and builder
- Similar: T-5789 (the same walk and stationSnap, sim + app, +65/-48) 46 min launch to landing; T-5787 (sim refusal
  fix, +43/-25) 70 min (launches.jsonl, landings.jsonl).
- This: about +230/-120 with tests and strings: **about 90 min, Claude Opus** (sim and app logic).
- If it runs long, the dot (toolParts `mark`, stationTool, toolMarks, about 20 lines) is the part to leave as `--left`:
  the text alone answers her question.

VERDICT: simplest
