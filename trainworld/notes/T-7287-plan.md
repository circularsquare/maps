# T-7287 plan: delete unpinned node-station paths from before T-3961

**Call made mid-build, 12-20 15:57 (orchestrator, to t7287):** Review findings: artifacts/trainworld/claude-reviews/t7287.md (Opus FAIL, two PLAN CHANGE). A design round settled both: read '## Design round 12-20 (orch 14 helper)' at the top of notes/T-7287-plan.md on master; it wins over the older plan text. Do its step one (the probe) first and stop and report if it finds, on a held save, a junction station with no lone piece or a lone piece with fewer tracks than the node's most-tracked piece. Otherwise restore what it says, change home_pick as it says, make the named tests pass unchanged, add its replacement test, then run held-saves.mjs --landing --new trainworld/app/src/wasm/track (after agent_cargo.py wasm), the full Rust suite and the gates, and report. Pin nothing; ask before any expected result, a loosened check or a rule changes.

**Call made mid-build, 12-20 16:30 (orchestrator, to t7287):** Stop rerunning t7287_junction_old_station_homes_and_keeps_line: three runs without a pass. Don't change the code again. Write in notes/T-7287.md what it asserts, what it got on each run, what you changed between runs, and your read of whether the test or the code is wrong; then report with Fate: left. A diagnosis on another model comes next.

**Call made mid-build, 12-20 16:41 (orchestrator, to t7287):** Diagnosis (Opus, notes/T-7287-diagnosis.md in your tree): the game already refuses a node station at 3+ ports (Issue::StationJunction, since T-1870), which is why your probe found none on 41 saves. Orchestrator's call, replacing the design round's Finding 2: drop the 3+ arm of home_pick (keep master's 1-2 port rule) and delete t7287_junction_old_station_homes_and_keeps_line. An old junction station, if one ever loads, stays by axis and is already flagged. The plan's invariant reads: by axis only where no rail piece reaches the node, or at an old junction station. Keep everything else. Then agent_cargo.py wasm, the named passing tests unchanged, the full Rust suite, held-saves.mjs --landing --new trainworld/app/src/wasm/track, npm run check and gates.mjs --change delete, and report. Stop and report on any failure; don't rerun a failing test more than twice.

Written 12-20 against master 3bf06d38f. Paths are under `trainworld/sim/src/track/` unless they start with `app/` or `docs/`. Nothing here was run.

## Design round 12-20 (orch 14 helper)
Answers the code review (artifacts/trainworld/claude-reviews/t7287.md). Where this section and the plan below disagree, this section wins.

**Step one, before any more code: the probe** (one-off in the scratchpad, deleted before the report; figures in notes/T-7287.md). For each save in artifacts/trainworld/held-saves/saves, on master and on the tree:
- save level; for level 47 or lower: stations merged, stations kept as nodes, whether master rolled the whole merge back;
- rail stations by axis with track, split by ports at the node: 1-2, 3+ with a piece alone on its side, 3+ with none (2+2, all on one side);
- for the "alone" kind: how many have a lone piece with fewer tracks than the node's most-tracked piece;
- home-piece node stations carrying a saved passing bit, and what `lay_old_passing` returns for each on master and on the tree;
- on the tree: rail stations still by axis with track.
Stop and report (goes to Anita) if any held save has a 3+ station with no lone piece, or a lone piece with fewer tracks.

**Finding 1 (passing at home-piece node stations): restore, reading stored platforms.**
- Restore `station_joint_pieces`, `station_reach`'s `None` arm and `legacy_windows`' non-anchor branch as on master. They serve home-piece node stations, which are not by-axis.
- One change in `station_joint_pieces`: `have` = how many different tracks (piece, key) the station's `node_platforms` name, no blueprint filter; compare against `node_tracks(n).min(2)` as now. No call to `axis_platform_slots`.
- A station with no home piece gets `PassingHere` there (only 3+ port stations are left unhomed, and `station_joint` already needs exactly 2 ports).
- `station_segment`'s `None` sides arm and `station_stretch`'s non-anchor branch stay.
- Must pass unchanged: overtake/tests.rs `t4796_four_track_aabb_joint_station_becomes_six_tracks`, wasm/oneleg_tests.rs :393-412 (the "node" case), overtake/tests.rs :530 and :551 (`lay_old_passing`).

**Finding 2 (junction home piece): home on the piece alone on its side, only if every track mates.**
- `home_pick` at 1-2 ports: unchanged.
- At 3+ ports: the only candidate is the piece alone on its side of the node (`ports.side`). Through moves always cross sides, so every line through the node uses that piece, and every other piece's track meets it across the node.
- Take it only if `home_track` would give a key for every track ending at the node (check with the candidate as home before laying). Otherwise, and where no piece is alone on its side, return None, as master does for every junction today.
- A station left unhomed is served like a port: `stop_point_as`'s by-axis path (`along.or(against)`) is unchanged above 2 ports, since `beside` only ever applied at 2 ports. So its lines stop as on master.
- For such a station `slot_has_platform` answers "a platform on every track" when `station_one` (built for `built_only`) is 0, else false. That is master's answer for a two-way station (turnbacks at a Terminal station read it).
- Known gap, named for deletion: an unhomed junction station shows an empty platform picture. The follow-up below (junction and terminus node stations become anchors, her call) deletes this case. The invariant line becomes: "by axis only where no rail piece reaches the node, or at an old junction station with no piece alone on its side, until the follow-up".
- Test (replaces `t7287_junction_old_station_homes_and_keeps_line`'s easy case): the lone piece is the one master's order would not pick (single track, highest id); the other side has a double-track main piece and a branch; a two-way line lone piece <-> branch stops in both directions after `home_saved`, and a line lone piece <-> main too.

**Unchanged from the plan:** the per-line rollback in `merge_old_stations` (review: pass), the other deletes, held-saves.mjs on all saves with no route or rail change, the full Rust suite.
**For Anita now:** nothing. Only the probe's stop case above goes to her.

**Differs from the task's goal (her 12-19 rule):** the goal says old saves convert "into anchor stations". Through stations do (more of them than today). A station at a track end or where three or more pieces meet cannot become an anchor without moving its platform, so it converts to a home-piece station (pinned to its tracks), the form T-5861 gave every other old station. Deleting home-piece node stations too is a separate, bigger landing (Follow-up).

## Are these her kept 0.4 stations? No
- Her kept 0.4 stations are **unfaced anchors** with the opt-in upgrade: `is_unfaced_station` requires `anchor_of(m).is_some()` (net/spread/upgrade.rs:19-38); review item 1, "Deletion task: none".
- This task's stations are **by-axis node stations on track** (`PlatformPlace::Axis` at a node with rail pieces): pre-11-29 saves before load conversion. T-5861 and T-6062 already pin every one with 1-2 pieces on load (`home_saved`, world/remap.rs:433). The docs already say "Only a station with no track goes by its node's axis" (docs/track-and-service.md:1220).
- Nothing in DECISIONS.md, notes/rule-history.md, ARCHIVE.md or docs/track-rules.md keeps them for a player reason. T-7062 kept StationJunction/StationFamily "for old saves": those are home-piece node stations, untouched here.
- Converting more old stations into anchors feeds her kept 0.4 flow: merged anchors are unfaced and `mark_legacy_stations` offers the upgrade (level 47 < `LEGACY_LEVEL` 93).

## Simplest model and invariant
- **Invariant: a platform stands by its node's axis only where no rail piece reaches the node** (ports, BRT stations, a station whose last track was deleted). Every station on track stores its tracks once: an anchor, or a home piece.
- Stored, not derived: today the by-axis platform's track is worked out on every read from the node's axis (`axis_platform_slots`, `axis_slot`'s `axis_swap` fallback, `stop_point_as`'s `beside`, `flip_one`). Once the load converts every one, those reads have no station to serve and go.
- Two gaps keep the invariant from holding today:
  1. `home_pick` refuses a node with more than two pieces (net/stations.rs:409), so an old station at a junction stays by axis forever (`home_ops` retries it on every edit there and fails again).
  2. `merge_old_stations` undoes **every** merge if any line that ran breaks (world/load.rs:458-467); those stations stay home-piece node stations, not anchors.
- Why nothing simpler: deleting the by-axis readers without closing gap 1 leaves junction stations silently unserved; keeping the whole-save rollback leaves the goal's "those that roll back today" unmet. Removing `PlatformPlace::Axis` itself is wrong: ports and BRT need it.
- **Track rules:** 0 rows added, 0 removed. The invariant is already the docs' rule (track-and-service.md:1220); this makes the code match.

## Changes
1. **world/load.rs `merge_old_stations`: roll back by line, not by save.**
   - Each applied merge records its station and the rail lines on its two pieces (`lines_on_edge` of `keep` and `gone`) before it is applied.
   - After the rounds, if a line that ran is broken: undo every merge (as now), add to a `kept` set the stations whose recorded lines include a broken one, and run the rounds again with `kept` joined into `pins` (`station_merge_within` already refuses a pinned station as `Unmerged::Lines`).
   - Repeat while a pass breaks a line and blames a station not yet kept. A pass that breaks a line but blames no new station undoes everything, as today (the probe reports it).
   - Rates go back as now. Return value unchanged (`realsave.rs:528` reads it).
2. **net/stations.rs `home_pick`:** accept any port count above 0 (same pick: built first, most tracks, lowest id). This homes old junction stations in `home_saved` on load and in `home_ops` after an edit there.
3. **Deletes** (below).
4. **docs/track-and-service.md** merge paragraph (:1264-1270): a line the merge would break keeps only the stations on it as nodes; a node stays a node at a track end or junction "on its home piece". net.rs `Platform`/`PlatformPlace` doc comments (:508-519): drop "unpinned legacy node stations"; say "where no track reaches its node".

## Deletes
- passing.rs `legacy_windows`: the non-anchor branch (:62-67); a non-anchor station is refused (`PassingHere`), so its old passing bit goes and it is listed as lost, as home-piece node stations already are today. `rail_lines_at`'s node arm (:370), read only for stations `passing_ops` then takes.
- addtrack.rs `station_joint_pieces` (:353-360), whole; `station_reach`'s `None` arm (:369-372) becomes `Err(PassingHere)` (home-piece stations already get that: `have` is 0 for them).
- net/stations.rs `axis_platform_slots` (:763-798), whole; `flip_one` (:265-282), whole; `axis_slot`'s `axis_swap` fallback (:662) becomes `None`.
- world/load.rs `flip_right_hand`: the `flip_one` loop (:858-863).
- net/xo_room.rs `slot_has_platform`: the by-axis `one != 0` branch (:71-75); a station whose platforms name no track has no platform on any piece.
- stops.rs `stop_point_as`: the `beside` choice (:70-77); by axis there is never a second port, so `along.or(against)`.
- wasm/platpic.rs `node_place` (:399-404), whole; `station_place` reads `slot_place` only; `station_rows`'s by-axis arm (:456-457).
- **Stays:** `PlatformPlace::Axis`, `axis_platform_ids` (stops.rs:69, ports and BRT), `set_station`'s by-axis writer (decode before `home_saved`; a station whose last piece is deleted), `axis_swap` (load conversion, remap.rs:126), app/src/map/movePlan.ts:339-349 (its non-anchor branch draws home-piece node stations and ports, which stay; the review counted it in error).
- About -110 lines, +45.

## Readers, from a search (one owner each)
- `merge_old_stations` (owner world/load.rs): load.rs:139 `reload_with`; bin/realsave.rs:528.
- `home_pick` (owner net/stations.rs): stations.rs:436 `home_at`; world/remap.rs:114 `TrackRemap::home`; tests.rs:138 `unhome`.
- `legacy_windows` (owner passing.rs): passing.rs:82 `passing_ops` (free only: `lay_old_passing` :331, :352). Live passing (`free` false): wasm/upgrades.rs:147, :297.
- `station_joint_pieces`: addtrack.rs:370. `station_reach`: addtrack.rs:378 `station_segment`.
- `axis_platform_slots`: addtrack.rs:354, xo_room.rs:73.
- `flip_one`: load.rs:861. `axis_slot`: stops.rs:66, xo_room.rs:74, stations.rs:784, :794.
- `axis_platform_ids`: stops.rs:69, platpic.rs:457. `station_place`/`node_place`: platpic.rs:107, :396, :451.
- `PlatformPlace::Axis` (owner net.rs:521): stations.rs:145, :194-195, :271-279, :779-780, :997; net/copy.rs:340; save/encode.rs:292.
- Tests building a by-axis station on track then editing it (setup change: load it as a save loads, `reload_with(false, true)`, as `test_util::old_node_station` does): nudge/tests.rs:131, wasm/addtrack_tests.rs:361, wasm/balloon_tests.rs:411. trackplat_tests.rs:78 passes a home piece already: no change. remap_tests.rs:10, :57, :87 test the conversion itself: keep.
- `lay_old_passing` tests overtake/tests.rs:530, :551 must still pass unchanged (both stations are home-piece, already refused).

## Tests
- **New, remap_tests.rs:** an old station (`old_station`) at a node where three pieces meet, through `home_saved`: it has a home piece (`home_end` Some), and a line through two of its pieces that ran before still runs and stops there. Fixture: the joint scene at remap_tests.rs:79-91 plus a third `add_route` from the joint.
- No unit test for the rollback: no fixture breaks a line on merge, and her 12-14 rule puts old saves on the held-saves check.
- **Probe (one-off, deleted before the report; figures in notes/T-7287.md):** for each save in artifacts/trainworld/held-saves/saves, on master and on the tree: save level; for level 47 or lower, stations merged, stations kept as nodes, whether master rolled the whole merge back; on the tree, rail stations still by axis with track at their node.
- **Stop rules:**
  - The probe finds a rail station still by axis with track on any held save: stop, report save, node and why `home_at` refused.
  - held-saves.mjs (all saves, not `--landing`) shows a route or rail change: stop and report it with the save and line; never re-pin the baseline.
  - A test's expected result changes (likely only where `tests::station` sits on a 3-piece node): stop and report it, per CLAUDE.md.

## What the player will see
Loading a save from before 2026-11-29 in which one line would break today: the stations not on that line now become stations on the track (same place, same lines) instead of all staying where pieces meet, and like other converted stations they get the 0.4 upgrade offer. In any old save, a station where three or more pieces meet now sits on one of those pieces; its lines keep stopping there. Nothing else changes; saves made since 11-29 are not touched. No new text, no changelog item (a player would not notice).

## Not asked for
- None.

## Follow-up (to file, needs her view first)
- "Delete home-piece node stations": termini and junction stations from old saves (and the 11-29..12-19 builds) become anchors near the piece end, deleting StationJunction/StationFamily and the node-station half of movePlan.ts. That moves platforms by half a length, so it is her call (Goal Track 1).

## Edit time and derived state
- Edit time: no new per-edit work. `home_pick` accepting junctions adds nothing to `home_ops`' cost (same nodes). The rollback retry is load-only, old saves only: one more full merge pass per blamed round (usually at most one).
- Derived state: none added; three derived readings removed.

## Goals
- Track 1 holds: merges join pieces within 1 mm, as today. Track 6 holds: `TrackRemap::Home` renames picks at a junction station, as at any homed station. No new refusal or rollback a player meets.

## Production files
- trainworld/sim/src/track/world/load.rs#merge_old_stations#flip_right_hand
- trainworld/sim/src/track/net/stations.rs#home_pick#axis_platform_slots#flip_one#axis_slot
- trainworld/sim/src/track/passing.rs#legacy_windows#rail_lines_at
- trainworld/sim/src/track/addtrack.rs#station_joint_pieces#station_reach
- trainworld/sim/src/track/net/xo_room.rs#slot_has_platform
- trainworld/sim/src/track/stops.rs#stop_point_as
- trainworld/sim/src/track/wasm/platpic.rs#station_place#node_place#station_rows
- trainworld/sim/src/track/net.rs#Platform#PlatformPlace
- trainworld/sim/src/track/world/remap_tests.rs#*
- trainworld/sim/src/track/nudge/tests.rs#a_master_save_with_held_rows_opens_here
- trainworld/sim/src/track/wasm/addtrack_tests.rs#t5591_split_turning_station_round_keeps_its_platforms
- trainworld/sim/src/track/wasm/balloon_tests.rs (the test at :411)
- trainworld/docs/track-and-service.md

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (moves load routes on old saves)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/held-saves.mjs --new <tree WASM dir>` (all saves)
- `npm run check --prefix trainworld/app` (no app edit expected; confirms)
- `node trainworld/checks/gates.mjs --change delete`
- Budget row: "Trip figures, sim". The probe includes `T-007-real-nyc.save`: if its merge rolled back on master or it has a junction station by axis, the orchestrator's NYC figure run applies at landing; otherwise nothing on it moves and the run is skipped (not checked here: T-3961 merged that save, so it may be level 47 or lower).

## Estimate and builder
- Similar: T-6062 (old-save station conversion, +243/-228) 75 min; T-7062 (node station builder delete, +46/-169) 33 min (launches.jsonl:676, :1697; landings.jsonl:485, :1204).
- About +45/-110 plus four test setups and the probe: **60-75 min**, Gemini Neon (track work).

VERDICT: simplest

## Plan check gaps (orch 14, 12-20)
- Keep `rail_lines_at`'s `None` arm (passing.rs:370): ports and BRT stations still reach it.
- `axis_heading` in platpic.rs is dead once the by-axis readers go: delete it in this landing.
