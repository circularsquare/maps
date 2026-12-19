# T-7114 plan: a station too close to where track branches is refused

**Call made mid-build, 12-19 10:32 (orchestrator, to t7114):** Orchestrator: t7114_a_station_too_near_a_branch_is_refused has failed 3 runs in a row while you reshape its track. Stop trying shapes by rerunning. Read preview_station_pick and the spread-curve check on the code path your fixture takes, and work out on paper why it returns 1.0 there. Then either fix the code if the refusal is missing, or build the fixture the way the game lays a branch (copy a scene from the library or an existing t6570 test helper) and run it once more. If that run still doesn't show the refusal, stop and report the shape you need and what the preview returns. Do not change the test's expected result.

**Call made mid-build, 12-19 10:45 (orchestrator, to t7114):** Review findings: artifacts/trainworld/claude-reviews/t7114-code.md; fix them, run your full tests (agent_cargo.py test --full) and report. Mid-build call on its PLAN CHANGE (finding 1), as the only sane reading of R104 ('with less room, the station is refused'): cap the floor at the full S, least = min_radius_s_len(..).min(full), so a track already slower than its kind's minimum curve is never refused with room to spare; add a test with a station on such a track that builds. Finding 2: carry split: true when the cap came from a branch-clamped track, so the player sees the branch message, if that stays small; otherwise note it. Ask before changing any other test's expected result. held-saves.mjs runs at landing.

**Call made mid-build, 12-19 10:57 (orchestrator, answering t7114's question 1):** Option A: shorten quad_end to bare_quad(1035.0) so the setup still holds the end open, keep every assert as it is, one floor. Say in your report that the two tests' setup moved and why. Question: "Stop rule hit in full test run (1100 passed, 2 failed): t6414_a_double_off_a_quad_carries_straight_on and t6433_a_later_station_keeps_the_hold_through_it. Both use helper quad_end(TEMPLATE_SIDE) which lays a 4-track piece to x=1040 and a 200m station at x=900 (40m to the loose end, 20m after SPREAD_CLEAR_M=20m). With TEMPLATE_SIDE (3m push), the old 40 km/h floor was 36.8m so 20m stayed held open to the loose end; under the new 25m min-radius floor (17.06m), 20m now lays a 20m S-curve (~24 km/h) and closes before x=1040, so the test setup no longer produces a held-open end. Option A: shorten q"

Planner p7114, 12-19, against master abb1ccf91. Paths under `trainworld/sim/src/track/` unless they start with `app/`,
`docs/` or `checks/`. Scratch, scripts and outputs: `artifacts/trainworld/scratch/p7114/`.

**Calls after the plan check (orchestrator 8, 12-19):** (1) Neon's check (notes/T-7114-check.md) found block 2 of
`t6570_ring_close_stations_and_refresh_after_joint_clamp` also breaks under 40 km/h (B ends 50 m from the joint, needs
51.55 m). Under call 4 it no longer breaks (see Tests). (2) Message wording from the Neon text review: "The track branches
too close to the platform." / tram "...to the stop." (text-style.md keeps "split" for cutting a segment). (3) No sliding to
a spot that fits and no "how far" in the message (not asked for). (4) **Her 12-19 on R104:** "i feel like 'never slower than
40km/h' is a bit aggressive, since we allow like 20km/h train cuves. why not just allow downt ot the tightest curve we
normally allow?" So the floor is the track kind's own minimum radius, the tightest curve that track may be drawn with.
`S_LEAST_V` no longer applies to station curves. This plan is reworked for that.

**For Anita before the build (9b, 9c):**
- This adds a refusal a player can meet where a station builds today (Track goals 4 and 9, quoted under "Goals"). Her
  12-19 words are the yes for the refusal itself and set its limit.
- It does what she asked: refuse the station. It refuses through the existing "no room to spread out tracks" path with a
  new message. The same floor also loosens the old 40 km/h refusal, so some short-room stations that are refused today will
  build (with slower curves). That is her "allow down to the tightest curve".

## What her save shows (measured, master's WASM)
- Platz der Luftbruecke (node 350): island on 4 tracks, platform 80 m, quad piece 312. Its west platform end is **6.3 m** from
  node 348, where the double (piece 294) branches into the quad. The station pushes the outer two tracks **9.9 m** sideways
  in those 6.3 m. That is a 3.5 m radius against rail's 25 m minimum, and trains are held to **7 km/h** on a 75 km/h track.
  It is the near-vertical kink in her screenshot. Re-placing it on master at the same click builds the same S
  (`replace.txt`).
- I checked every stored station curve in 7 saves (`slows2.txt`: her Berlin, Tallinn 121, Berlin 2, Niigata 26, Seoul 26,
  boblovespi 511, real NYC). The tightest besides hers are Kottbusser Tor (39 m radius), Koepenicker Strasse (50 m) and
  three Tallinn tram stops (30-48 m against tram's 18 m). All are at or above their kind's minimum. Hers is the only one
  below it.

## Simplest model and invariant
- **Invariant: every S a station's spread lays has a radius at least its track kind's minimum radius (`spec().min_radius`:
  rail 25 m, tram 18 m, high speed 50 m); with less room the station edit is refused.**
- In code that is one floor: `least` in `spread_group` becomes `throat::min_radius_s_len(d, min_radius)` of the lane's
  piece kind, in place of `geom::s_len(d, S_LEAST_V.min(vt))`. Every path that reads `least` follows: `fit_room`,
  `even_profile`, `seam_choice`, the inward loop.
- The one path that skipped the floor is T-6570's lost merge. A pushed track and an unmoved neighbour join one track at a
  branch. `resolve_joint_claims` caps the pushed one's S at the merge, and `spread_group` clamps to that cap with no
  floor. It also lets an inner neighbour skip its own floor (`cap_soft`). Both now go through `least`.
- Nothing simpler works. A check on the stored pushes afterwards can't see the kind, and keeping 40 km/h on the other paths
  would leave two floors, which R104 can't state in one sentence.
- Rows: 0 added, 0 removed, R104 rewritten.

## The limit, its basis, and her two cases
- **Limit and basis:** the tightest curve the track kind may be drawn with, the same limit as drawn track's "curve too
  tight" (Goal 4) and the station tool's "track curves too tightly" (Goal 9). Measured as S length against
  `min_radius_s_len(push, min_radius)` = sqrt(4 x push x radius - push²).
- **Hers, refused:** her 9.9 m push on rail needs 29.9 m. She had 6.3 m.
- **Shortest that builds for her station:** platform end **28 m** from the branch. The push there is 8.3 m, the S is 28 m
  (25.7 m radius) and trains slow to about 19 km/h. At 27 m the push is 8.4 m and needs 27.75 m, so it is refused
  (`replace2.txt`). On master everything from 6.3 m builds.
- Stations already at or above their curve's minimum are unchanged (all others in the 7 saves).

## Message (player text)
- New key `issues.noRoomToSpreadSplit`, shown for kind `NoRoomToSpread:Split`:
  `{tram, select, true {The track branches too close to the stop.} other {The track branches too close to the platform.}}`
- Every other `NoRoomToSpread` keeps "No room to spread out tracks here." (reused).
- Changelog: one item, area track ("a station too close to where track branches is refused; elsewhere station curves may
  now go down to the track's tightest curve").

## Track rule row (to Anita before the build)
- R104 now: "A station's spread curve is the gentlest its room allows, and trains slow on it only where that room is short."
- **R104 new (28 words):** "A station's spread curve is the gentlest its room allows, never tighter than the tightest curve its
  track may be drawn with; with less room, the station is refused."
- Code column adds `throat.rs` `min_radius_s_len`, `net/spread/parting.rs` `fit_room`, `resolve_joint_claims`. Check
  column adds the new test.

## Places that change
- **net/spread.rs `spread_group`:**
  - `least` becomes the minimum-radius length of the lane's piece kind.
  - The joint-cap clamp refuses with `split: true` when the cap is under `least` and the room is not `Room::Squeeze`.
  - The inward loop checks every track against its own `least` (no `cap_soft`).
  - Its other constructors and `spread_groups` pass `split: false`.
- **net.rs `Issue::NoRoomToSpread`:** gains `split: bool`.
- **wasm/across.rs `resolve_edge_pick`, world/ops.rs `apply_spread_updates`:** `split: false`.
- **wasm.rs `issue_kind`:** writes `NoRoomToSpread:Split` for `split: true`, as `AddTrack:{why}` does.
- **wasm/copy.rs `named`, wasm/rebuild.rs `culprits`, world/history.rs `apply_checked_core`:** match `{ node, .. }`.
  The R42 joint filter stays.
- **params.rs `S_LEAST_V` doc comment:** drop the spread clause. It stays for drawn crossovers, parted doubles and shunts.
- **app/src/game/issues.ts `TEXT`:** a `"NoRoomToSpread:Split"` entry with `{ tram: onTram() }`. `ROOM` and
  `LAYOUT_ISSUES` (map/toolParts.ts) compare on the kind's name, so they need no edit.
- **app/src/i18n/messages/en.json, context.json:** the key and its note ("refusal while placing or changing a station: a
  track it pushes aside would have to curve out tighter than the track allows before a branch"). Other languages follow
  docs/text-style.md §1 after she acknowledges the text.
- **docs/track-and-service.md §6.1:** "down to the 40 km/h length (`S_LEAST_V`: 37 m for 3 m)" becomes the
  minimum-radius length (17 m for a 3 m push on rail), including an S that ends where its track branches.

## Every way a station meets the limit
All of these go through `apply_spread_updates`, then `compute_station_spread`, then `spread_group`. So the floor
applies exactly where `NoRoomToSpread` already refuses:
- **Strict, refused with the message:** placing (station tool, `add_station_as`, E15 join), changing platforms (template,
  count, an added platform, passing tracks), lengthening or shortening (E31, E32), and Construct of held platform sides.
- **Moving a station:** `move_plan.rs` `planned_spreads` keeps the stored spread when there is no room, as it does today.
- **Track edits:** never re-check a spread (T-5170). A followed station keeps its stored one, and Add a track uses
  `Room::Squeeze`. So no track edit gains a refusal (Goal 4).
- **A neighbour's curves** (R91 refresh, strict where the edit lies under them): an edit that re-lays an old too-tight S is
  refused, as a too-short S is refused there today.
- **Her existing station stays put:** its stored `LSS1` spread loads as saved, and no unrelated edit recomputes it.
  Deleting it works (R35), and so does moving it away. Lengthening it or changing its platforms at the branch is refused.
- **Legacy saves without `LSS1`:** `init_legacy_spreads` (`Room::Own`) uses the new floor. held-saves.mjs checks this.

## Readers, from a search (one owner: `spread_group` for the floor, `Issue` for the kind)
- `NoRoomToSpread`: net.rs:1034; net/spread.rs:1049, :1057; wasm/across.rs:335; world/ops.rs:517; wasm/copy.rs:93;
  wasm/rebuild.rs:964; world/history.rs:1345; app/src/game/issues.ts:38, :198; app/src/map/toolParts.ts:53. Tests:
  edit_table_tests.rs:260; spread_tests.rs:244, :345, :382, :412, :1617, :1636; station_sweep_tests.rs:74 (exact match,
  a junction case: unchanged); tests/reach_tests.rs:116.
- `least`: net/spread.rs:1145-1146, :1213, :1216, :1276; net/spread/parting.rs:116 (`seam_choice`), :139, :154.
- `S_LEAST_V` for spreads: net/spread.rs:1145 only. Its other readers (wasm/crossovers.rs:345, :647, :833; shunt.rs:169;
  reach_tests.rs:243; tram_tests.rs:393) are crossovers and stay. spread_tests.rs:1072 is a spread reader (see Tests).
- `joint_cap`: net/spread.rs:1094, :1150, :1168, :1172, :1185-1186, :1195, :1210-1211, :1239; net/spread/parting.rs:224,
  :279; net/spread/way.rs:112-113. `joint_clamped`, `cap_soft`: net/spread.rs:1076, :1208, :1242, :1246, :1269, :1276,
  :1281 only.

## Deletes
- `Moved::joint_clamped` and `cap_soft` in `spread_group`.
- The spread's use of `S_LEAST_V` (net/spread.rs `least`).

## Tests
- **New `t7114_a_station_too_near_a_branch_is_refused`** (wasm/spread_tests.rs). Copy her shape from the third block of
  `t6570_ring_close_stations_and_refresh_after_joint_clamp`: a double branching into a quad, an island station on all four
  tracks, platform 80 m.
  - Platform end 6 m from the branch: the hover preview (`preview_station_pick`) and the click (`add_station_as`) both
    refuse with `NoRoomToSpread:Split`, and nothing changes.
  - Platform end past the minimum-radius length but short of the full S: builds, and every stored S's radius is at least
    25 m.
- **Rechecked under the new floor:**
  - `t6570_ring_close_stations_and_refresh_after_joint_clamp` block 2 (B 50 m from the joint, 6 m push, needs 23.7 m) and
    block 3 (A 30 m from the joint, needs 23.7 m) both still build. **No change.** Drop call 1's move to x = 1360.
  - `t6570_narrowing_joints_without_passing_tracks_keep_one_push`: the tightest case is 6 to 4 tracks, island, 30 m. Its
    9 m outer push needs 28.6 m of 30. **Expected no change.**
  - **Expected results that change** (her yes covers these):
    - `t4940_short_of_room_the_s_is_shorter_and_slower`, second part: an island with 30 m for a 3 m S is refused today
      (needs 37 m at 40 km/h) and now builds (needs 17.1 m). Shrink the gap below 17 m so it still shows a refusal.
    - `t6443_tracks_to_loose_ends_stay_wide_all_or_none` computes its gap from `S_LEAST_V`. Compute it from the new floor
      (setup, same expectation).
- **Stop rule:** any other failing test (passing tracks `t6570_passing_tracks_*`, `t6570_rebuilt_*`, `t6570_lengthening_*`;
  R85/R86 parting tests): stop and report the test and the S it lays.
- Her save, after `agent_cargo.py wasm`: `node artifacts/trainworld/scratch/p7114/replace.mjs
  artifacts/trainworld/scratch/p7114/fetched/trainsworld-berlin-day-55.save <tree>/trainworld/app/src/wasm/track
  46.27,60,67,68,75,106` refuses 46.27, 60 and 67 (`NoRoomToSpread:Split`) and builds 68, 75 and 106. Master builds all
  (`replace.txt`, `replace2.txt`).

## What the player will see
Placing a station (or lengthening it, or changing its platforms) so close to where track branches that its outer tracks
would have to curve tighter than the track allows is refused with "The track branches too close to the platform." A
little further along it builds, with trains slowing on the curve. Elsewhere, a station short of room for its curve can
now use curves down to the track's tightest, where today it is refused below 40 km/h. Her Platz der Luftbruecke and every
other existing station stay as they are.

## Not asked for
None (call 3).

## Edit time and derived state
- Edit time: one square root per S end inside `spread_group`, in place of another. No scans, caches or per-edit save work.
- Derived state: none. Spreads are stored once (T-5170), and the floor is checked only when they are computed.

## Goals (trainworld/GOALS.md)
- Track 9: "A station you place is refused only in these cases: ... its platforms need the tracks pushed apart, and
  another track or platform is in the way ... platform on a slope or across another track, track curves too tightly, ..."
  This is "track curves too tightly", now measured with the same minimum as drawn track. It counts as new because it
  refuses spots that build today. Asked for by her 12-19.
- Track 4: "A track you draw is refused only in these cases: ..." is untouched: no track edit gains a refusal. Track 8:
  rule count unchanged. Track 1, 6: a refused edit changes nothing.

## Done command, fixture, budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (the whole suite).
- `npm run check --prefix trainworld/app`; `node trainworld/checks/i18n.mjs`.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then the `replace.mjs` run above.
- `node trainworld/checks/held-saves.mjs --landing --new <tree>/trainworld/app/src/wasm/track` (legacy spreads on load).
- `node trainworld/checks/gates.mjs --change feature`.
- Budget: "App logic" plus Rust tests. No benchmarks and no figure diff: no stored spread on her saves changes.

## Production files
- trainworld/sim/src/track/net.rs#Issue
- trainworld/sim/src/track/net/spread.rs#spread_group#spread_groups
- trainworld/sim/src/track/params.rs#S_LEAST_V
- trainworld/sim/src/track/wasm/across.rs#resolve_edge_pick
- trainworld/sim/src/track/world/ops.rs#apply_spread_updates
- trainworld/sim/src/track/wasm.rs#issue_kind
- trainworld/sim/src/track/wasm/copy.rs#named
- trainworld/sim/src/track/wasm/rebuild.rs#culprits
- trainworld/sim/src/track/world/history.rs#apply_checked_core
- trainworld/sim/src/track/wasm/spread_tests.rs#t4940_short_of_room_the_s_is_shorter_and_slower#t6443_tracks_to_loose_ends_stay_wide_all_or_none#t7114_a_station_too_near_a_branch_is_refused
- trainworld/app/src/game/issues.ts#TEXT
- trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json
- trainworld/docs/track-rules.md (R104), trainworld/docs/track-and-service.md (§6.1 spread S floor)
- Read only: throat.rs, net/spread/parting.rs, net/spread/way.rs, wasm/move_plan.rs, app/src/map/toolParts.ts. Check the
  taking marks for spread.rs, spread_tests.rs, issues.ts and en.json at launch.

## Estimate
- Similar work: T-6945 (a new platform refusal with its message, +67/-13, about 2 h from launch to landing including the
  queue), T-6661 (+66/-24, Astra 10.5 min), T-6570 (the joint clamp itself, +291/-102, Astra 20 min).
- About 60 lines of Rust and TS, two test edits, one new test, full Rust suite runs: **about 60 min, Gemini Neon**. Add
  about 20 min if the stop rule fires.

VERDICT: simplest
edit time ok
derived state: none
visible: a new refusal near a branch; elsewhere station curves may go down to the track's tightest instead of 40 km/h
