# T-7114 plan: a station too close to where track splits is refused

Planner p7114, 12-19, against master abb1ccf91. Paths under `trainworld/sim/src/track/` unless they start with `app/`,
`docs/` or `checks/`. Scratch, scripts and outputs: `artifacts/trainworld/scratch/p7114/`.

**Calls after the plan check (orchestrator 8, 12-19):** (1) Neon's check (notes/T-7114-check.md) found block 2 of
`t6570_ring_close_stations_and_refresh_after_joint_clamp` also breaks (B ends 50 m from the joint, needs 51.55 m): list it
under expected results that change and move its joint to x = 1360 so B builds and the A-B gap cases stay. (2) Message wording
from the Neon text review: "The track branches too close to the platform." / tram "...to the stop." (text-style.md keeps
"split" for cutting a segment). (3) No sliding to a spot that fits and no "how far" in the message (not asked for).

**For Anita before the build (9b, 9c):**
- This adds a refusal a player can meet where a station builds today (Track goals 4 and 9, quoted under "Goals"). Her
  12-19 words are the yes for the refusal itself; the rule row wording below still goes to her.
- It does what she asked, one way: refuse the station. It refuses through the existing "no room to spread out tracks"
  path with a new message, using a limit the game already applies everywhere else (40 km/h).

## What her save shows (measured, master's WASM)
- Platz der Luftbruecke (node 350): island on 4 tracks, platform 80 m, quad piece 312. Its west platform end is **6.3 m** from
  node 348, where the double (piece 294) splits into the quad. The station pushes the outer two tracks **9.9 m** sideways in
  those 6.3 m: radius 3.5 m (rail's minimum is 25 m), trains held to **7 km/h** on a 75 km/h track. That is the
  near-vertical kink in her screenshot. Re-placing it on master at the same click builds the same S (`replace.txt`).
- Stored station curves under 40 km/h in 7 saves (`slows2.txt`: her Berlin, Tallinn 121, Berlin 2, Niigata 26, Seoul 26,
  boblovespi 511, real NYC): Kottbusser Tor, Koepenicker Strasse and three Tallinn stops all run at their own curved
  track's speed, which the rule allows. Hers is the only one that breaks it.

## Simplest model and invariant
- **Invariant: every S a station's spread lays allows at least 40 km/h, or the track's own limit where that is lower;
  with less room the station edit is refused.**
- This is already the documented rule. `params.rs` `S_LEAST_V` ("less room refuses the spread") and
  docs/track-and-service.md §6.1 ("down to the 40 km/h length ... or an S has less room than that") both say it.
  `parting::fit_room` enforces it on every path but one.
- The one path that skips it is T-6570's lost merge. A pushed track and an unmoved neighbour join one track at a split.
  The pushed one loses the merge, and `resolve_joint_claims` caps its S at the merge. `spread_group` then clamps the S to
  that cap with no floor. It also lets an inner neighbour skip its own floor (`cap_soft`).
- The fix sends the joint clamp through the same floor and deletes the exemption. One rule, no new number. Nothing
  simpler works: a check on the stored pushes afterwards can't tell 40 km/h from the track's own lower limit, and a new
  radius limit would be a second floor beside `S_LEAST_V`.
- Rows: 0 added, 0 removed, R104 rewritten.

## The limit, its basis, and her two cases
- **Limit:** the S must allow `min(40 km/h, the track's limit over the platforms)` (`least` in `spread_group`). At
  a_lat 1.1 m/s² that is a 112 m radius. It is the speed of a standard 1:9 turnout, and the length drawn crossovers and
  parted doubles already shorten to (T-4940).
- **Measured how:** S length against `geom::s_len(d, least speed)`, d being the track's push. For her 9.9 m push it needs
  66 m. She had 6.3 m.
- **Hers, refused:** same island, same spot: platform end 6.3 m from the split.
- **Mildly sharp, still builds:** the same station slid east until its platform end is 60 m from the split. The push there is
  4.9 m and the S is 60 m long: 51 km/h on the 75 km/h track ("a little bit of extra sharp slope"); at 66 m, 59 km/h. On
  master 6.3, 20, 35, 50, 60 and 66 m all build; after the fix 6.3 to 50 m are refused, 60 and 66 m build.
- Curved stations at their own track's speed (Kottbusser Tor, 24 km/h on a 24 km/h curve) are unchanged.

## Message (player text)
- New key `issues.noRoomToSpreadSplit`, shown for kind `NoRoomToSpread:Split`:
  `{tram, select, true {The track splits too close to the stop.} other {The track splits too close to the platform.}}`
- Every other `NoRoomToSpread` keeps "No room to spread out tracks here." (reused).
- Changelog: one item, area track ("a station too close to where track splits is refused").

## Track rule row (to Anita before the build)
- R104 now: "A station's spread curve is the gentlest its room allows, and trains slow on it only where that room is short."
- **R104 new (27 words):** "A station's spread curve is the gentlest its room allows, never slower than 40 km/h or its track's limit
  there; with less room, the station is refused."
- Code column adds `net/spread/parting.rs` `fit_room`, `resolve_joint_claims`. Check column adds the new test.
- §6.1 already states the floor, so no change there.

## Places that change
- **net.rs `Issue::NoRoomToSpread`:** gains `split: bool` (the refusal came from an S ending at a split).
- **net/spread.rs `spread_group`:**
  - The joint-cap clamp in the per-side loop refuses with `split: true` when the capped length is under `least` and the
    room is not `Room::Squeeze`. Otherwise it keeps today's shorter, slower S.
  - The inward loop checks every track against its own `least` (no `cap_soft`).
  - Every other constructor (`spread_groups`, the `none` issue) passes `split: false`.
- **wasm/across.rs `resolve_edge_pick`, world/ops.rs `apply_spread_updates`:** `split: false` at their constructors.
- **wasm.rs `issue_kind`:** writes `NoRoomToSpread:Split` for `split: true`, as `AddTrack:{why}` does.
- **wasm/copy.rs `named`, wasm/rebuild.rs `culprits`, world/history.rs `apply_checked_core`:** match `{ node, .. }`.
  The R42 joint filter in `apply_checked_core` stays as it is.
- **app/src/game/issues.ts `TEXT`:** a `"NoRoomToSpread:Split"` entry with `{ tram: onTram() }`. `ROOM`
  (issues.ts) and `LAYOUT_ISSUES` (map/toolParts.ts) compare on the kind's name, so they need no edit.
- **app/src/i18n/messages/en.json, context.json:** the key and its note ("refusal while placing or changing a station: a
  track it pushes aside would have to curve out too sharply before a split"). Other languages follow docs/text-style.md §1
  after she acknowledges the text.

## Every way a station meets the limit
All of these go through `apply_spread_updates`, then `compute_station_spread`, then `spread_group`. So the floor
applies exactly where `NoRoomToSpread` already refuses, and nowhere else:
- **Placing** (station tool, `add_station_as`, joining a station E15), **changing platforms** (template, count, a
  platform added, passing tracks asked for), **lengthening or shortening** (E31, E32), and **Construct** of held platform
  sides (`planned_spread`) are all strict. They are refused with the message.
- **Moving a station** (MovePlan): `move_plan.rs` `planned_spreads` keeps the stored spread when there is no room, as it
  does today. The move's own validation is unchanged.
- **Track edits** never re-check a station's spread (T-5170). A followed station whose new spread fails keeps its stored
  one (`record_result`, not strict). Add a track uses `Room::Squeeze`. So no track edit gains a refusal (Goal 4).
- **A neighbour's curves** (R91 refresh, `refresh_stored_spread_s`, strict where the edit lies under them): another
  station edit that re-lays an old too-sharp S is refused with the message, as a too-short S there is refused today.
- **Her existing station stays put** (precedence 2): its stored `LSS1` spread loads as saved and no unrelated edit
  recomputes it. Deleting it works (R35), and moving it away works. Lengthening it, or changing its platforms while it
  stays at the split, is refused: that is her own act on it.
- **Legacy saves without `LSS1`** (`init_legacy_spreads`, `Room::Own`): such a station gets no stored spread on load,
  as any station with a too-short S already does today. held-saves.mjs checks this.

## Readers, from a search (one owner: `spread_group` for the floor, `Issue` for the kind)
- `NoRoomToSpread`: net.rs:1034; net/spread.rs:1049, :1057; wasm/across.rs:335; world/ops.rs:517; wasm/copy.rs:93;
  wasm/rebuild.rs:964; world/history.rs:1345; app/src/game/issues.ts:38, :198; app/src/map/toolParts.ts:53. Tests:
  edit_table_tests.rs:260; spread_tests.rs:244, :345, :382, :412, :1617, :1636; station_sweep_tests.rs:74 (exact match,
  a junction case: unchanged); tests/reach_tests.rs:116.
- `joint_cap`: net/spread.rs:1094, :1150, :1168, :1172, :1185-1186, :1195, :1210-1211, :1239; net/spread/parting.rs:224,
  :279; net/spread/way.rs:112-113 (its test).
- `joint_clamped`, `cap_soft`: net/spread.rs:1076, :1208, :1242, :1246, :1269, :1276, :1281 only.
- `least`: net/spread.rs:1145-1146, :1213, :1216, :1276.

## Deletes
- `Moved::joint_clamped` and `cap_soft` in `spread_group`: the exemption that let an inner S squeeze under 40 km/h
  beside a joint-clamped outer one.

## Tests
- **New `t7114_a_station_too_near_a_split_is_refused`** (wasm/spread_tests.rs). Copy her shape from the third block of
  `t6570_ring_close_stations_and_refresh_after_joint_clamp`: a double splitting into a quad, an island station on all four
  tracks, platform 80 m.
  - Platform end 6 m from the split: the hover preview (`preview_station_pick`) and the click (`add_station_as`) both
    refuse with `NoRoomToSpread:Split`, and nothing changes.
  - Platform end far enough for `least` but short of the full S: builds, and every stored push's S speed is at least
    40 km/h and below the track's limit.
- **Expected results that change** (her yes covers these; name each in the report):
  - `t6570_ring_close_stations_and_refresh_after_joint_clamp`, third block: station A's platform ends 30 m before the quad
    narrows, which builds on master. Move the joint out until the S lies between `least` and the full S, so the block still
    tests a strict refresh after a joint clamp.
  - `t6570_narrowing_joints_without_passing_tracks_keep_one_push`: each case either builds, with one push per track and
    every S at least `least`, or is refused with `NoRoomToSpread:Split`. Every 200 m case still builds.
- **Stop rule:** if any other test fails (passing tracks: `t6570_passing_tracks_*`, `t6570_rebuilt_*`, `t6570_lengthening_*`;
  R85 parting tests), stop and report the test and the S it lays. It would mean the game lays itself a joint S under 40 km/h.
- Her save, after `agent_cargo.py wasm`: `node artifacts/trainworld/scratch/p7114/replace.mjs
  artifacts/trainworld/scratch/p7114/fetched/trainsworld-berlin-day-55.save <tree>/trainworld/app/src/wasm/track`
  refuses at 46.27, 60, 75 and 90 (`NoRoomToSpread:Split`) and builds at 100 and 106. Master's figures are in `replace.txt`.

## What the player will see
Placing a station (or lengthening it, or changing its platforms) so close to where track splits that its outer tracks
would have to kink sideways is refused, with "The track splits too close to the platform." A little further along it
builds as before. Trains slow on its curve, never below 40 km/h. Her Platz der Luftbruecke stays exactly as it is, and so do
all other existing stations.

## Not asked for (out of the build until she says yes)
- Should the station tool slide a refused click along the track to the nearest spot that fits, as at a track end (E14)?
- Should the message say how much further it fits ("It fits 45 m further along."), as platform-room refusals do?

## Edit time and derived state
- Edit time: one comparison per S end inside `spread_group`. No scans, caches or per-edit save work added.
- Derived state: none. Spreads are stored once (T-5170), and the floor is checked only when they are computed.

## Goals (trainworld/GOALS.md)
- Track 9: "A station you place is refused only in these cases: ... its platforms need the tracks pushed apart, and
  another track or platform is in the way ... platform on a slope or across another track, track curves too tightly, ..."
  This refusal is "track curves too tightly", measured on the curve the station itself would lay. It still counts as new
  because it refuses spots that build today. Asked for by her 12-19.
- Track 4: "A track you draw is refused only in these cases: ..." is untouched: no track edit gains a refusal. Track 8:
  rule count unchanged (R104 rewritten, no "except"). Track 1, 6: a refused edit changes nothing.

## Done command, fixture, budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (the whole suite: spread and passing tests).
- `npm run check --prefix trainworld/app`; `node trainworld/checks/i18n.mjs`.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then the `replace.mjs` run above.
- `node trainworld/checks/held-saves.mjs --landing --new <tree>/trainworld/app/src/wasm/track` (legacy spreads on load).
- `node trainworld/checks/gates.mjs --change feature`.
- Budget: "App logic" plus Rust tests. No benchmarks and no figure diff: no line on her saves changes.

## Production files
- trainworld/sim/src/track/net.rs#Issue
- trainworld/sim/src/track/net/spread.rs#spread_group#spread_groups
- trainworld/sim/src/track/wasm/across.rs#resolve_edge_pick
- trainworld/sim/src/track/world/ops.rs#apply_spread_updates
- trainworld/sim/src/track/wasm.rs#issue_kind
- trainworld/sim/src/track/wasm/copy.rs#named
- trainworld/sim/src/track/wasm/rebuild.rs#culprits
- trainworld/sim/src/track/world/history.rs#apply_checked_core
- trainworld/sim/src/track/wasm/spread_tests.rs#t6570_ring_close_stations_and_refresh_after_joint_clamp#t6570_narrowing_joints_without_passing_tracks_keep_one_push#t7114_a_station_too_near_a_split_is_refused
- trainworld/app/src/game/issues.ts#TEXT
- trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json
- trainworld/docs/track-rules.md (R104)
- Read only: net/spread/parting.rs, net/spread/way.rs, wasm/move_plan.rs, app/src/map/toolParts.ts. Check the taking
  marks for spread.rs, spread_tests.rs, issues.ts and en.json at launch.

## Estimate
- Similar work: T-6945 (a new platform refusal with its message, +67/-13, about 2 h from launch to landing including the
  queue), T-6661 (+66/-24, Astra 10.5 min), T-6570 (the joint clamp itself, +291/-102, Astra 20 min).
- About 60 lines of Rust and TS, two test rewrites, one new test, full Rust suite runs: **about 60 min, Gemini Neon**.
  Add about 20 min if the stop rule fires on passing tracks.

VERDICT: simplest
edit time ok
derived state: none
visible: one new refusal message at stations placed or edited too close to a split; nothing else changes
