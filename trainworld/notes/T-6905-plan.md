# T-6905 plan: snap beside sits at the track spacing

**Call made mid-build, 12-18 08:31 (orchestrator, to t6905):** Opus review (notes/T-6905-review.md on master): FIX, 3 findings. (2) PLAN CHANGE accepted: drop the same_bundle filter in bundle_stations_near (the grid lookup keeps it local; the lane solver decides what moves), so stations on differently bundled run pieces and on a nearby run push the beside track, as placing the station afterwards does (R90 both orders). (1) PLAN CHANGE, my call: a new piece that starts or ends alongside a platform must be pushed clear too, with no new refusal: let added_track_pushes take a new piece that covers only part of the platform span as a lane over the part it runs beside (relax lanes_around_in's whole check for new pieces only), so the beside track bends clear like a whole piece does. Add the review's example as a test: Track spacing 4 m, a single drawn beside a single, ending 50 m into a side platform facing it: the new track is at least TRACK_PITCH_M + PLATFORM_STRIP_M from the platform track and no kept rail moves. If that relaxation turns out to need more than a small change in net/spread.rs, stop and report the shape and what it would take, before writing it. (3) Nit: make besideAt's hover ring match the sim (trackSpacing plus the outer offsets, as beside_gap). Side effect the review names: Double up pairs, express quads and the dead-end stub piece now go through added_track_pushes; that is consistent with R16 and accepted, but any test near a station whose expected result changes is stop-and-ask. Then the full suite (agent_cargo.py test --full), the Asia preview timing the brief asks for (a beside ghost passing a station, tree against master in one run), gates, report. General rule: ask before an expected result, a loosened check or a rule changes; everything else you fix and carry on.

**Call made mid-build, 12-18 08:54 (orchestrator, answering t6905's question 1):** Yes to (A): read the preview per rail (preview_lanes), keep the T-6904 property (every rail stays on the start's side, crosses nothing) and add the T-6905 one (rail offset is the gap past Arc and at least TRACK_PITCH_M + PLATFORM_STRIP_M from the platform track beside Arc). Note the changed check in your report as an expected-result change I approved. Question: "t6904_beside_past_a_branch_keeps_the_start_side fails in Shape 1 because T-6905 makes station Arc push the previewed double track +6m clear of its north side platform. With has_spread=true, preview_route_pieces emits two per-rail polylines in pv[p0..] instead of one centerline, so (1) treating pv[p0..] as one polyline creates a jump chord from rail 0 end to rail 1 start that crosses piece 0, and (2) the rail points sit at gap+-2m away from Arc and gap+-2m+6m beside Arc instead of flat gap. Options: (A) split pv[p0..] into per-rail strokes via preview_lanes for route_crosses and check signed>0 "

**Call made mid-build, 12-18 09:14 (orchestrator, to t6905):** Orchestrator: the code is good, but the Asia number blocks landing: a Snap beside preview passing a station goes from 4.4 ms to 281 ms (64x), because trial_light falls back to total_and_built_cost when Op::Spread fires. That makes GOALS.md Performance 1 less true (the wait grows with the save, not the edit), so fix it in this landing: make trial_light price a preview with spread changes through partial_cost, over the pieces the edit and its spread actually changed (the station's pushed lanes included), instead of the whole save. Invariant: the partial price equals the total-cost difference; add a test on a small fixture with a station spread showing partial == total difference (there may already be a partial-vs-total check for other previews: extend that rather than a new one). This also helps Add a track's ghost near stations. Stop and report before writing it if partial_cost can't cover spread edits without a whole-save scan, saying what blocks it. Then rerun the same Asia preview timing (master against tree, one run), the full suite, gates, report. Record the DECISIONS.md line you proposed in your notes; I'll write it.

Written 12-18 against master 0e61c88fa by a read-only planner. Paths are under `trainworld/sim/src/track/` unless they
start with `app/` or `docs/`. Nothing here was run. Her words (notes/her-playtest-2026-12-17-evening.md): "i have track
spacing 4m set, it should try to fit snugly 4m away from the track. it looks liek it's like 12m."

**T-6904 is a different fault.** Both live in `wasm/beside.rs` `beside_ends`, so they land one after the other, never in
parallel. T-6904's station (Regent St) is on a curve, where `beside_jogs` already does nothing, so the jog code this plan
deletes is not its cause. If T-6904 lands second, its planner should read the code after this landing.

## Cause
- **The 12 m is a floor, not a bug in the sum.** `beside_gap` (wasm/beside.rs) returns
  `max(BESIDE_SPACING = 12, max(BESIDE_CLEAR_M = 8, route_pitch) + near_outer + new_outer)`. At 4 m spacing, a single
  beside a single is max(12, 8) = 12 m, and a double beside a double max(12, 8 + 2 + 2) = 12 m. The setting only shows
  above 12 m. Nothing is added twice.
- **History (git log -S / -L on `beside_gap`, `BESIDE_SPACING`):** 8 m (`QUAD_SPACING`) until T-1895 (0681dba2f, 11-02)
  raised it to a flat 12 m; T-4776 (f500ede43, 11-29) added the 8 m clearance for quads; T-4865 (f1ed93c85, 11-30)
  added the Track spacing setting but kept both floors; T-5437 (7f0416dc4, 12-04) only refactored. **T-6318 did not
  touch the gap** (its route.rs change is two lines, bundle kinds only).
- **Why it looks "way higher than it used to be":** the number hasn't changed since 11-30, but since T-6116 and T-6143
  (12-10, 12-11) every track draws thin at its true offset, so a 12 m gap beside a 4 m double now reads as three
  times the double's spacing. This is a likely reason, not a measured one.
- **What the floors were really doing:** keeping the line clear of station room. `beside_jogs` moves the line out
  around tracks a station spread pushes, but only on straight runs, and never for a side platform that faces the line.
  At 12 m that gap was hidden: a side platform needs 10 m between track centres (`TRACK_PITCH_M` + `PLATFORM_STRIP_M`).
  At 4 m the line would run through platforms, on curves always (her Regent St is curved).
- Odd old numbers: `BESIDE_SPACING` 12 and `BESIDE_CLEAR_M` 8 have no basis once the setting exists.

## Simplest model and invariant
- **Invariant: a track drawn beside a run lies one track spacing out from the run's nearest track, and every station
  along it pushes it clear of its platforms exactly as it pushes any track of its bundle (R16): the same gaps as Add a
  track on that side, or as placing the station after the track (the T-6769 "both orders" rule, made three ways).**
- **Store once.** The gap has one owner (`beside_gap`: spacing plus the two outer offsets). Room beside platforms has
  one owner, the station's stored spread (`added_track_pushes`, already used by Add a track and, via the bundle lanes,
  by any later station edit). The line's geometry stops copying station room into its own corners: `beside_jogs` was a
  derived copy of the spread, straight runs only, and frozen into the track's corners after the station changes.
- **Why nothing simpler works.** Changing only `beside_gap` puts track through platforms at every curved station and at
  every side platform facing the line. Extending `beside_jogs` to platforms and curves would grow a second copy of the
  spread solver inside the line geometry, and a deleted station would leave its jog behind.
- **Track rules:** follows R16, R89, R90 (both-orders test), R5 and R6 (start and ends on the line), R1/R2 (bundle).
  Rows added 0, removed 0, edited 0. That the Track spacing setting sets snap-beside spacing is the only sane reading
  of the setting (T-4865: "for parallel tracks and snapping"); that a drawn track gets the platform room an added one
  gets is R16 as written.

## Changes
1. **wasm/beside.rs**
   - `beside_gap`: route_pitch plus `near_outer` plus `new_outer`, no floors.
   - `beside_ends`: no jogs. `exact` compares with the gap; the `line` closure loses the jog-corner insertion (and its
     `chain` helper); `line_at` loses its `jogs` argument.
   - `beside_start`: the same `line_at`, no jogs.
   - `line_off`, `beside_jogs`, `jog_corners` and the `push_at, Push` import go. `run_outer` stays (`beside_gap`).
   - The thresholds that scale with the gap (`on_line` within three gaps, the half-gap crossing skip, route.rs's
     `crossed`) stay as they are and scale down with it.
2. **wasm/flyover.rs:** `GAP` becomes its own 12 m constant (the flyover's legs, unrelated to snap beside), visible to
   flyover_tests.rs, which reads it in place of `beside::BESIDE_SPACING`. No value changes.
3. **world/ops.rs**
   - `plan_spread_edits` (`walk`): an `Op::Edge` for a piece that is not yet live and carries a bundle puts every one of
     its tracks in `plan.added`.
   - `apply_spread_updates`: for such a new piece, the `beside` station set also takes the stations with a platform on a
     live piece of the same bundle near it (the network grid around the piece, filtered by `same_bundle`), so
     `added_track_pushes` runs for them. Existing pieces keep today's lookup (their own platforms and ends).
4. **net/spread/lanes.rs:** `beside_delta` assumes an added track already holds its neighbour's stored pushes, which a
   new piece never does. A lane on a piece with no kept track takes the station's full shift: its nearest kept lane's
   stored push plus the difference in shift, the formula `spread_delta` already uses for `stored`. Same-piece adds keep
   today's result.
5. **app/src/map/toolParts.ts, trackSnap.ts `besideAt`:** `BESIDE_SPACING_M` goes; the pointer's spot is brought to
   at most the Track spacing setting from the track (`trackSpacing`), so the hover ring sits near where the sim puts
   the line. The sim still decides the line.
6. **Docs:** track-and-service.md "A route beside track" (the spacing sentence; "tighter than the 12 m spacing" becomes
   "tighter than the spacing"; stations push it clear of their platforms, R16). ui-building.md "Drawing beside track"
   (the line one Track spacing from the track). DECISIONS.md: the 11-30 T-4776 line is replaced by a 12-18 line citing
   her 12-17 words, and saying the floors' job moved to the station's push. stroke.rs `express_verts` doc drops
   `BESIDE_SPACING`.

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `BESIDE_SPACING` | wasm/beside.rs:11, :214; beside_tests.rs:41, :53; bundle_tests.rs:53; flyover.rs:14; flyover_tests.rs:136, :140; stroke.rs:325 (doc) | gone; flyover's own `GAP` |
| `BESIDE_CLEAR_M` | wasm/beside.rs:13, :214 | gone |
| `beside_gap` | wasm/route.rs:209; wasm/beside.rs:146; beside_tests.rs:21 | `beside_gap` |
| `beside_jogs`, `line_off`, `jog_corners`, `line_at` | wasm/beside.rs:59, :60, :61, :78, :169, :171, :226, :300, :307, :322 (nowhere else) | gone, except `line_at` |
| `BESIDE_SPACING_M` (app) | app/src/map/toolParts.ts:57; trackSnap.ts:20, :504, :524 | gone; `trackSpacing` |
| `plan.added` | world/ops.rs:222-237, :316, :332, :1079, :1114-1121, :1133 | `plan_spread_edits` |
| `beside_delta`, `nearest_kept` | net/spread/lanes.rs:30, :251, :256, :283 | `added_track_pushes` |
| Docs | docs/track-and-service.md:590-592, :607; docs/ui-building.md:287-288; DECISIONS.md:143 | |

## Deletes
```
wasm/beside.rs: BESIDE_SPACING, BESIDE_CLEAR_M, beside_jogs, jog_corners, line_off, the jog-corner loop and `chain` in beside_ends, the push_at/Push import
app/src/map/toolParts.ts: BESIDE_SPACING_M
DECISIONS.md: the 2026-11-30 (T-4776) beside-spacing line (replaced)
```

## What the player will see
With Snap beside on, a track drawn beside another sits at the Track spacing she set. At 4 m a single beside a single is
4 m centre to centre, and a double beside a double is 8 m (nearest tracks 4 m apart, like a quad). Past a station
whose platform faces it, the drawn track bends out around the platform and back in after, the way a track added with
Add a track does. At a curved station it now clears the platforms too. Setting Track spacing to 12 m gives the old look
for singles. If the station is later deleted, the bend goes with it. No new text or control. Changelog: one item,
tracks area, `--fix`: "Track drawn with Snap beside sits at the Track spacing setting, not at least 12 m away."

## Not asked for
- Express pair always lays its pair 8 m from the double (`QUAD_SPACING`), whatever the Track spacing. Should it follow
  the setting too? Not in this build.
- Idea: T-6906 (snap beside any one track) could reuse this model directly: the line is one spacing from the chosen
  track instead of the run's outer one.

## Goals
No refusal, rollback or undone edit added; `BesideNoRoom` is unchanged. Track 2 ("Laying or deleting a track only
affects that track") holds: the station's stored spread gains pushes for the new track only, and the test checks that
no other rail moves. Track 8: rows unchanged. No goal made less true.

## Edit time
No whole-world scan in a loop. Per beside edit or ghost: one grid lookup around each new piece and `added_track_pushes`
for the stations found, the same work Add a track does at a station. Known cost: when a spread changes,
`trial_light` skips partial costing and runs `total_and_built_cost`, so a beside ghost passing a station costs what
an Add a track ghost there costs today. Away from stations nothing changes.

## Derived state
None added. One derived copy removed: station room frozen into the line's corners (`beside_jogs`). The push lives in
the station's stored spread, undone with the edit (R102), and recomputed when the station is edited (R8).

## Production files
- `trainworld/sim/src/track/wasm/beside.rs#beside_gap#beside_ends#beside_start#line_at#beside_jogs#line_off#jog_corners#BESIDE_SPACING#BESIDE_CLEAR_M`
- `trainworld/sim/src/track/wasm/flyover.rs#GAP`
- `trainworld/sim/src/track/wasm/stroke.rs#express_verts` (doc only)
- `trainworld/sim/src/track/world/ops.rs#plan_spread_edits#apply_spread_updates`
- `trainworld/sim/src/track/net/spread/lanes.rs#beside_delta#nearest_kept`
- `trainworld/app/src/map/toolParts.ts#BESIDE_SPACING_M`
- `trainworld/app/src/map/trackSnap.ts#besideAt`
- Tests: `trainworld/sim/src/track/wasm/spread_tests.rs#t6769_both_orders_give_the_same_gap`,
  `trainworld/sim/src/track/wasm/beside_tests.rs#beside_start_stays_put#beside_ends_inside_a_curve`,
  `trainworld/sim/src/track/wasm/bundle_tests.rs#track_drawn_beside_shares_a_bundle`,
  `trainworld/sim/src/track/wasm/flyover_tests.rs#t3092_flyover_lays_two_one_way_legs`
- Docs: `trainworld/docs/track-and-service.md`, `trainworld/docs/ui-building.md`, `trainworld/DECISIONS.md`

## Tests (no new test names, so no Check cell changes; each is already named in track-rules.md)
- **`t6769_both_orders_give_the_same_gap` (R16, R90) gains a third order:** the same side-platform station, then a
  single drawn with Snap beside on that side. Its gap from the platform's track over 1500-2500 must match the Add a
  track order within the test's 0.05 m (10 m beside the platform, 4 m at 1500 and 2500), with `assert_rails_kept` on
  the station's own rails. Copy the existing `route`, `place`, `outer_gap` helpers.
- **`beside_start_stays_put` (R5):** the last assertion becomes gap = pitch + two outer offsets (double beside double
  = 2 x pitch at 4, 5, 6 m); add a single beside a single at 4 m showing 4 m.
- **`beside_ends_inside_a_curve` (R6):** reads `beside_gap` in place of the deleted constant.
- **`track_drawn_beside_shares_a_bundle`:** expects `beside_gap`'s 8 m, not 12.
- These expected-result changes are this plan's; any other test whose expected result moves is a stop-and-ask
  (CLAUDE.md "A failing test"), naming the test, expected, got.
- **Stop rule:** if the third order's profile differs from the Add a track order and the cause is not the
  `beside_delta` baseline (for example a new piece's loose end inside the platform span), stop and report the profile.

## Done command and budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `npm run check --prefix trainworld/app`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then one game run with `node trainworld/checks/play.mjs`:
  Track spacing 4 m, Snap beside on, draw beside a double past a side-platform station; screenshot to
  `artifacts/trainworld/t6905/`.
- `node trainworld/checks/gates.mjs --change fix`
- Budget: "App logic" (typecheck + 1 game run) plus the Rust suite; no benchmarks. Service and routes are untouched.

## Estimate and builder
- Similar: T-6769 (side platform gaps, +203/-165) took 23 min (Astra); T-6762 43 min. This one is about +90/-110 lines
  of code plus tests and docs, with a WASM build and a game run: **about 75 min, Gemini Neon** (the change is in sim/,
  with one small app edit).

VERDICT: simplest
