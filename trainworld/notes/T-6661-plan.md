# T-6661 plan: stations allowed where the track changes along the platform

**Call made mid-build, 12-16 09:31 (orchestrator, answering t6661's question 1):** Agreed. Measure the gap as the absolute difference of track_laid_at on the same piece (the laid ground gap, tapers included, before any station push), not track_pos_at: that avoids counting the pushes being replaced and avoids spread_all's whole-world scan on a cache miss. Assert the final drawn track_pos_at in the test. For spread_delta use the same measurement with the previous faces over their own previous cover, and check pinned shifts against the new gaps. Note the departure from the plan's track_pos_at, and why, in your report. Question: "L1a plan names track_pos_at for the minimum. In drawn.rs that includes active station pushes being replaced, so solving absolute shifts again on the same island could erase the pushes. It also calls spread_all which scans all stations on cache miss. Use abs difference of track_laid_at on the same piece instead (identical ground gap including tapers before station pushes), and verify final drawn track_pos_at in the test? I recommend that over literally including old pushes. For spread_delta I would use the same measurement with previous faces over their own previous cover and validate pinned sh"

**Call made mid-build, 12-16 09:32 (orchestrator, answering t6661's question 2):** Okay: add the variant that draws narrow first, then wide, with the taper on the piece the platform covers, laid with the player's tools. Leave the existing eased_joint scene and its tests unchanged. Question: "The eased_joint fixture draws wide first. offset_tests.rs:1162 says only the second piece tapers, branch_tests.rs:756 samples the ease on narrow_piece. I propose a fixture variant drawing narrow first then wide from taper toward x=0, leaving existing scene unchanged, same placement and assertions as L1a. Okay?"

**Call made mid-build, 12-16 09:47 (orchestrator, to t6661):** Review findings: artifacts/trainworld/gemini/t6661-review.md (no PLAN CHANGE). Fix finding 1: spread_delta's lane_corridors call starts from 0.0 instead of ls.rel, so before.plats on inline-joined pieces can drop and shifts can be added twice. Add a test that shows it (an island over an inline joint, then an edit that changes the spread). Then the full Rust suite (agent_cargo.py test --full) and check, and report. Ask with question.py before changing any existing test's expected result.

**Call made mid-build, 12-16 10:00 (orchestrator, to t6661):** t5787_station_stays_where_clicked_near_a_joint: don't change its expectation. That station must still be refused for the count change at the joint, and the refusal must name the count change (R42: 'naming what changes at the joint'), not report PlatformRoom/NoRoomToSpread. Your L1a gap measurement now reaches across the count-change joint and fails first. Make the joint check come before the room check, or keep L1a's measurement to pieces the platform may run across, so the reported reason is Count again. L3 removes that refusal later. Then rerun that test by name and the full suite, and report.

Revised 12-16 after Neon's check (notes/T-6661-check.md, item 5) and Fable's review (notes/T-6661-fable.md). Written
against master 17ea52724, from the code only (nothing built or run). Paths are under `trainworld/sim/src/track/` unless
they start with `app/`, `docs/` or `checks/`. Her 12-15: the four "changes partway along the platform" refusals "should
all nott block stations ideally". GOALS T9 keeps "where tram track meets rail" as a refusal; a family check keeps it.

## Simplest model and invariant
**Invariant: whatever follows a platform along its tracks (its reach, its cover, the room its spread measures, its
spread's lanes) steps track by track (`track_on`) and reads the whole platform, never one piece of it; the piece a track
is stored in (its type within a family, its track count, its spacing, where it is cut) is never read.** This is R1 applied
to platforms.
- Nothing new is stored. Coverage is already a pure function of the records (`platform_walk_from`). The four refusals are
  comparisons in its joint test `continues_across` (net/stations.rs), joins end stations still try (`unjoin_near*` in
  wasm/stations.rs), and the spread's own-span walk (`walk_inline`, by whole pieces).
- **Fable's catch, now landing L1a:** the spacing comparison was the only guard on platform room across a spacing
  change. The spread measures each gap once, at the station's middle (spread/lanes.rs `deficit`), so an island clicked on
  the wide side of a wide|narrow joint gets no push and lies over the rails at the narrow end. The same hole exists today
  inside one piece where a taper ease lies under a platform. L1a measures each gap's shortfall at its narrowest point along
  the whole cover, before L1 drops the spacing comparison.
- **Why nothing simpler:** joining pieces can't join different type, count or spacing; re-storing track so no joint lies
  under a platform moves what the player sees and needs repair after every edit; dropping only the walk's comparisons
  leaves islands over rails (L1a), end stations refused (L2) and count changes refused by the spread (L3).
- **The check:** the same rails stored two ways (with and without the joint, or as pieces side by side) give the same
  verdict, cover and pushes. Within a family every station field is equal (params.rs `TRACK_SPECS`), so a station's kind
  stays its home piece's (`node_kind`, edit.rs) at no price change.

## Track rules (docs/track-rules.md, 107 rows today)
- **R41 removed** (L1): "A platform may run across a joint where all its tracks carry straight on into one piece of the
  same kind, whether each is built or planned." A joint is storage (R1).
- **R42 changed** (L1): "A station is refused where its platform would reach a track end, a junction, another station,
  tram track meeting train track, or a change in the number of tracks." **L3:** "A station is refused where its platform
  would reach a track end, a junction, another station, or tram track meeting train track." Until T-6492, "junction"
  still covers a double parting into two singles.
- **R16 changed** (L1a): "Choosing island, side or one-side platforms shifts the station's own tracks to make room along
  the whole platform." (adds the last four words; code column adds `net/spread/lanes.rs` `narrowest_gaps`).
- R1 code column adds `continues_across`, check column the L1 equivalence test; E31 code column adds `end_kept_op` (L2).
- **Counts:** added 0, changed 2 (R42, R16), removed 1 (R41): 107 to 106.

## Landings (builder Astra for all; sim/src/track and app track code)
### L1a (new task, first): the spread makes room along the whole platform. About 60 min.
- **net/spread/lanes.rs:** new `narrowest_gaps`: for each pair of neighbouring lanes, the least gap between their drawn
  rails (`drawn.rs` `track_pos_at`) at the cover's ends and every 5 m (`CLEAR_STEP_M`) on each piece both lanes' corridors
  (`lane_corridor`) share; `deficit` and `solve_shifts` (via `lane_shifts`) use it in place of the middle sample. Pairs on
  different pieces keep the middle sample. Pushes stay one value per lane, so the wide end gets wider than needed.
- **Tests** (wasm/spread_tests.rs, `eased_joint`): an island on the wide piece whose platform covers the taper's ease
  short of the joint keeps pitch plus platform strip between its tracks at every 5 m of its cover. Any existing spread
  test whose pushes change: stop and report (it may be this fix).
- **Production files:** trainworld/sim/src/track/net/spread/lanes.rs#lane_shifts#deficit#solve_shifts#narrowest_gaps

### L1 (T-6661, after L1a): a platform runs across type and spacing changes. About 85 min.
- **net/stations.rs `continues_across`:** the `edge_kind` comparison becomes a family comparison, refused
  `Meets::Family`; the spacing comparison (`track_own`, 0.05 m) goes. A platform track with no single partner is
  `Junction` whenever it has any move at the node (a merge or branch, `conns.rs` partners), and `End` only where it has
  none (loose); the impossible states are `End`. Named from moves, so L1 adds no port-count read. `anchor_continues_across`
  keeps its Count mapping until L3.
- **net.rs `Meets`:** `Kind` becomes `Family`; `Shift` goes; `Joint` stays (L2, T-6485).
- **wasm/snapshot.rs `platform_continues_from`:** sends the stop's reason where no peer: -1 End or Station (the page reads
  `n.platform`), -2 Junction, -3 Family, -4 Count; peer ids >= 0. The row filter becomes "either end is not -1" (today
  `a >= 0 || b >= 0` would drop every new code). `platform_continues_across` returns `Result<u32, Meets>`.
- **app/src/map/stationSnap.ts `roomIssue`, `joinThrough`, `roomKind`:** name a stop from that code, never from ports;
  "Joint" leaves `roomKind`'s type. **app/src/game/issues.ts `MEETS`:** `Kind`, `Shift` go; `Family` reads
  `issues.stationFamily` (reused). Comments on `platNext` in app/src/game/types.ts and app/src/workers/protocolState.ts.
- **Strings removed** (en, context.json, every messages/ and sources/ file): `issues.platformKind`, `issues.platformShift`.
  None added. Changelog (track): "Stations can be placed where the track type or track spacing changes along the
  platform", `--note "fixes T-6497's ask; supersedes its trains-stay-refused part"`.
- **Docs:** R41, R42; docs/track-and-service.md 6.1 joint paragraph (:90-96); docs/ui-building.md :828; DECISIONS.md
  Stations: "12-15: a platform crosses type and spacing changes; a station's kind is its home piece's; only tram meeting
  train track stops it (reverses 12-14's T-6497 'trains stay')".
- **Left:** count changes (L3); end-station joins (L2); the station box is drawn from the home piece's slot offsets
  (`stationSpans`) and may not sit on the far tracks across a spacing change: screenshot in the game run; a follow-up
  (app only) if off.
- **Tests** (wasm/tests/platform_tests.rs unless named):
  - New `t6661_a_joint_changes_no_answer`: `straight(2, 3000, &[])`, `add_point` at 1500; side then island stations every
    20 m from 1300 to 1700, plain and with high-speed east of 1500: same verdict and `platform_cover` length at each x.
  - her_cases_tests.rs `her_p1_station_stays_where_clicked_near_a_joint` (`eased_joint`): Near is placed within 0.5 m of
    the click; `platform_continues_across(wide_piece, which)` is the narrow piece. Plus Fable's: an island clicked on each
    side of the taper, its cover crossing it: pitch plus platform strip between its tracks at every 5 m of the cover.
  - wasm/tram_tests.rs: a stop across street tram | tram accepted at the all-tram price; rail | tram refused
    `PlatformRoom:Family`.
  - A merge: a double whose two tracks both join one single track at a 2-port node, the platform reaching it: `Junction`.
  - `a_joint_that_cannot_be_merged_says_so` becomes `t6661_type_and_spacing_joints_never_refuse`: both type cases
    `never`; single|double x < 1000 accepted (if `End` remains: stop and report, the loop's track is not joined to the
    double's); x > 1000 `Count` until L3. `a_platform_with_no_spot_that_fits_says_how_long_one_fits`: its two stops made by
    branches at 1400 and 1550. `a_room_refusal_kind_has_the_shape_the_app_reads`: `Meets::Family`.
    `t5789_platform_continues_matches_r41_and_r42` (:377-451) reads the codes: :420 (station node) and :450 (3-port) kept.
  - Expected to change, allowed here only: wasm/lanes_tests.rs :953, :956, :1470; wasm/offset_tests.rs :939 and
    `t5578_loop_lengthened_on_a_curve_off_a_double_meets_at_every_end` (:2526-2527, more than one lengthened);
    wasm/station_sweep_tests.rs :266-268; wasm/tests/stroke_tests.rs :494-517; wasm/clicked_tests.rs :348. Each to accepted
    or the walk's new name. Any other failure: stop and report.
  - checks/t671-station-snap-check.mjs: the codes name End, Junction and Family.
- **Production files**
  - trainworld/sim/src/track/net/stations.rs#continues_across#anchor_continues_across#platform_continues_across#platform_stop_reason
  - trainworld/sim/src/track/net.rs#Meets
  - trainworld/sim/src/track/wasm/snapshot.rs#platform_continues_from
  - trainworld/app/src/map/stationSnap.ts#roomKind#roomIssue#joinThrough
  - trainworld/app/src/game/issues.ts#MEETS#platformRoom
  - plus app/src/game/types.ts, app/src/workers/protocolState.ts (comments), app/src/i18n/, docs as above.

### L2 (new task, after L1): end stations move along their track across joints. About 50 min.
- **wasm/stations.rs `end_kept_op`:** where the kept end moves the middle off the home piece, walk (`platform_walk_from`)
  toward the move and put the middle on the hop's piece (keys index-aligned from `hop.keys`, faces swapped where
  `hop.flip`), as `anchor_clear_of` does; a walk stopping short refuses with its own `stop.meets`. The `unjoin_near_after`
  try, its sketch and the ports-to-`Meets` match (:1436-1441, which held a `Joint`) go.
- **wasm/stations.rs `anchor_clear_of`:** the `unjoin_near` first try goes, so the walk places every multi-track dead-end
  station. Its two-track condition **stays**: a station clicked on a single track's loose-end node stays a node station
  (Fable: that is T-6485's subject; the orchestrator adds it to T-6485 with Neon's note that the change must set
  `may_loop` in `station_ops_with`'s `anchor_clear_of` branch, or two-way single-track end stations lose their loop).
- **Left:** node stations (single-track loose-end clicks, joint clicks, old saves) still pre-join in `resize_op` and
  placement, and `check_station`'s node path still names a joint it can't cross `Joint`; so `Meets::Joint` and
  `issues.platformJoint` go when T-6485 lands, not here.
- **Tests** (wasm/tests/reach_tests.rs): an end station on a double against a loose end, lengthened so its middle crosses
  a regular | high-speed joint, then a plain joint: accepted, end kept within 0.5 m, home is the far piece, piece count
  unchanged. `t6315_end_station_keeps_its_end_when_lengthened_or_shortened` unchanged. Tests asserting a join on lengthen
  may change in piece counts only; anything else: stop and report.
- **Production files:** trainworld/sim/src/track/wasm/stations.rs#end_kept_op#anchor_clear_of
- Changelog (track): "End stations can be lengthened across joints in the track", `--note "with c<L1 item>"`.

### L3 (new task, after L2 and T-6610): stations across a change in track count. About 90 min.
- **net/stations.rs:** `anchor_continues_across` and its Count mapping go (callers use `continues_across`);
  `Meets::Count` goes.
- **net/corridor.rs `lane_corridor`:** each lane steps on by `track_on` (agrees with `inline_other` + `joint_slot` on inline
  joints, T-5169). New `track_span(piece, slot, s, half)`: `corridor_span` per track. **net/spread.rs `spread_group`:** a
  moved lane's `whole` from `track_span` on its slot. `lanes_around_in` keeps `corridor_span`.
- **Two paths, one verdict (Fable):** which tracks are the station's still comes from the home piece (R92). Clicked on the
  triple side, the track that ends at the joint is one of its lanes, refused by the span check if it must move; in the
  side-by-side form it is a track beside, refused by `spread_clear`. The test compares verdicts, not paths.
- **Wide-side end of the track (Fable):** a station on the triple whose platform takes the track that ends there is refused
  "The platform would run past the end of the track", with no end station offered (`loose_end_reached`, stations.rs:62,
  wants a one-port node). T9 allows it.
- **Merges stay refused:** a 2-track platform reaching a double-to-single merge is refused `Junction` (L1's naming), not
  accepted: both tracks join one. Only platforms whose own tracks all carry on are let through.
- `issues.platformCount` (every language) and `MEETS.Count` go; R42 final wording. Changelog: "...or where the number of
  tracks changes", `--note "with c<L1 item>"`.
- **Left:** a passing-loop station lengthened onto track it can't double (`extend_loop_op`, T-6362 landing 3) refuses for
  the junction at the loop's end. Tracks parting into two pieces stay a junction (T-6492).
- **Tests:**
  - wasm/spread_tests.rs `t6661_count_joint_matches_track_beside`: a double with a third track starting loose at x 1500
    (north), against a double plus a single drawn beside from 1500; island and side stations every 20 m from 1300 to 1700,
    each side: same verdict both ways; where accepted, the same pushes on the double's tracks within 0.01 m.
  - `eased_joint`'s `single_joint`: a one-track station on the single reaching into the 4 m double is accepted.
  - platform_tests single|double x > 1000 and wasm/station_sweep_tests.rs :314-326 (2-track stations into 1 track):
    `Junction`, or `End` where the scene's track ends loose (Neon: not accepted).
  - reach_tests `t6437_her_niigata_save_lengthens` (her save, `--save
    artifacts/trainworld/scratch/orchestrator/fetched/niigata-day-26.save`): none of its 8 `Count` rows (stations 28, 149,
    163, 170, 194, 264, 307, 387) still says Count; report what each became; accepted may only rise from 65.
  - No existing spread test's pushes change: if one does, stop and report.
- **Production files**
  - trainworld/sim/src/track/net/stations.rs#continues_across#anchor_continues_across#platform_continues_across
  - trainworld/sim/src/track/net/corridor.rs#lane_corridor#track_span#corridor_span
  - trainworld/sim/src/track/net/spread.rs#spread_group
  - trainworld/sim/src/track/net.rs#Meets
  - trainworld/sim/src/track/wasm/snapshot.rs#platform_continues_from
  - trainworld/app/src/game/issues.ts#MEETS
- Estimates from launches.jsonl/landings.jsonl: T-6067 (walk names its stop, +311/-121) 104 min; T-5789 (page reads the
  sim's joint answer) 46; T-6315 (end station keeps its end, +303/-76) 136 over two runs; T-6437 61.

## Readers, from a search (owner first)
- `continues_across` / `anchor_continues_across` (owner net/stations.rs:1605, :1613): stations.rs:1115 (node station),
  :1262 (`platform_walk_side`), :1590 (`platform_continues_across`), :1598 (test only).
- Through `platform_walk_from` (owner stations.rs:1242): stations.rs:59, :1173, :1297, :1313, :1331, :1369, :1443,
  :1465, :1490; wasm/draw.rs:1139; wasm/polylines.rs:555, :739; wasm/stations.rs:867, :984, :1476. `platform_cover`:
  net/spread.rs:905; spread/upgrade.rs:113, :136; net/store.rs:763; wasm/crossovers.rs:214, :452, :1750; wasm/kept.rs:631;
  wasm/links.rs:266; wasm/platpic.rs:351. `anchor_stretch`: addtrack.rs:287; loops.rs:191, :229; passing.rs:49 (own joint
  filters, unchanged). `platforms_on` / `platforms_in`: 31 callers (ends.rs:278 through wasm/wedge.rs:580), all reading
  `PlatformOn.keys` index-aligned with `own`, which the walk keeps.
- `Meets` (owner net.rs:872): stations.rs:62, :1107-1115, :1148, :1181, :1270, :1305; wasm/stations.rs:989, :1436-1449,
  :1480; wasm.rs:618-619; app issues.ts:150-165; stationSnap.ts:177, :191; checks/t671 :10, :94-100.
- `platform_continues_across` (owner stations.rs:1585): wasm/snapshot.rs:952-954; app stateRowsParts.ts:430-431,
  :524-527, :546; clockSnapshot.ts:212; types.ts:161; protocolState.ts:220; stationSnap.ts:226; test platform_tests.rs:377.
- The four strings (owner app/src/i18n/messages/en.json:1243-1246): issues.ts:154-156, :165.
- `deficit` / `solve_shifts` (owner spread/lanes.rs:50, :57): `lane_shifts` :26 only. `lane_corridor` (owner
  corridor.rs:269): lanes.rs:21. `corridor_span` (owner corridor.rs:240): spread.rs:444, :456, :1266 (L3: `track_span`).
- `end_kept_op` (owner wasm/stations.rs:1411): `resize_op` :1583. `unjoin_near_after` stays for wasm/stations.rs:762,
  :1604, :1809, links.rs:787, turns.rs:781; L2 removes :973 and :1416.
- Stored `Station::spread` (owner `set_station_spread`, world/ops.rs `apply_spread_updates`): unchanged owners; L1a can
  give a new spread larger pushes, L3 pushes on the piece past a count joint, carried by `TrackRemap` like any push.

## Deletes
- L1a: the middle-sample gap in `deficit`.
- L1: `Meets::Kind` (now `Family`), `Meets::Shift`; the kind and spacing comparisons in `continues_across`;
  `issues.platformKind`, `issues.platformShift` everywhere; `MEETS.Kind`, `MEETS.Shift`; "Joint" in `roomKind` and the
  port-count guess in `roomIssue`; `platform_stop_reason` if no test needs it; R41.
- L2: the join tries in `end_kept_op` and `anchor_clear_of`, their sketches, the ports-to-`Meets` match.
- L3: `anchor_continues_across`; `Meets::Count`; `issues.platformCount`, `MEETS.Count`.
- With T-6485: `Meets::Joint`, `issues.platformJoint`, the `MEETS` fallback.
- Tasks: T-6497 closes at L1 (her 12-15 drops the type refusal for trains too; stops cost the same either side).

## What the player will see
After L1a, an island whose platform lies over a narrowing of the tracks pushes them apart enough at the narrow end, so
the platform no longer lies over the rails; it is wider at the other end. After L1, a station clicked where regular meets
high-speed track, street tram meets tram track, or a double's spacing changes (her 12-07 taper) is placed where clicked,
and ghost and hover agree. This reverses her 12-14 "leave trains as are" for regular | high-speed. "The track type
changes partway along the platform" and "The track spacing changes along the platform" are gone; a platform reaching
tram track from train track says "A station can't be where tram track and train track meet." A platform reaching a
merge says "The platform would reach a junction." The station's box may not follow the far tracks across a spacing
change. Add a track at a station still stops at a type change, which can now be partway along the platform, so the new
track ends under it. After L2, lengthening a station that ends at a loose track end carries it across joints. After L3,
a station can stand where a track starts or ends beside its platform, refused only when that track is in the way ("No
room to spread out tracks here"), as a track drawn beside would be; one taking the track that ends is refused "The
platform would run past the end of the track"; "The number of tracks changes partway along the platform" is gone.

## Not asked for (out of the build; one question each)
- Add a track at a station (R97) still stops where the type or count changes, which can now be partway along a platform:
  lay it on to the platform's end instead?
- An island across a spacing change gets one push for its whole length, so it is wider at the wide end: should placing a
  station straighten the tracks under its platform instead?

## Edit time
L1a samples each neighbouring lane pair every 5 m over the cover (at most about 80 points a pair) on station edits and
hover previews (`spread_shifts_with_nodes`): microseconds. L1 removes comparisons; the walk stays bounded by the
platform's reach. L2 replaces a join sketch per lengthen with one walk. L3's per-track step costs what the inline step
did. No whole-world scan, no skipped cache, no whole-save work per edit or preview.

## Derived state
None new. Coverage and room are derived on each read. Stored: the anchor (L2 rewrites it in the station's own edit,
R99's owner) and `Station::spread` (same owners).

## Done command, per landing
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`; `npm run check --prefix trainworld/app`;
`node trainworld/checks/gates.mjs --change feature` (L1a `fix`). L1 also `node trainworld/checks/t671-station-snap-check.mjs`,
`agent_cargo.py wasm` and one game run (play.mjs): a station across a regular | high-speed joint and an island across a
spacing change, ghost then click, a screenshot of the box. L3 also the Niigata test. Budget: L1 "App logic"; L1a, L2,
L3 "Trip figures, sim" without `--full`. Fixtures: `straight`, `eased_joint` (docs/test-scenes.md), `joint_scan`
(platform_tests.rs), her Niigata day 26.

## Overlap and order
- **T-6564 9a1** (in flight) edits `continues_across` (`PortIx`, stations.rs:1647-1656): L1 after it (text rebase).
- **T-6702 (9b)**, after 9a2 (T-6710), moves port-count reads to one accessor. L1 and L2 go **before** it: L1 adds no
  port read (stops named from moves) and L2 deletes one (wasm/stations.rs:1436); 9b's worker re-greps at launch.
  L3 adds none and may go either side.
- **T-6610** edits spread.rs `spread_groups`, `SpreadAsk` and `spread_delta` (in spread/lanes.rs, beside L1a's
  functions): L1a either side with a text rebase; L3 after it.
- **T-6617, T-6603** (load path): no shared function expected.
- **T-6485** takes the single-track loose-end node station (with `may_loop`) and then deletes `Meets::Joint`.
  **T-6492** (tracks parting into two pieces) after L3.
- Order: 9a1, L1a, L1, L2, T-6702, T-6610, L3, T-6492.

VERDICT: simplest
