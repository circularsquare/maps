# T-5881 plan: one Rail says where a rail is (landing 1 of notes/T-5881-sizing.md)

**Call made mid-build (12-11, orchestrator, from the Code-written review artifacts/trainworld/claude-reviews/t5881-code-written.md):**
`crossovers.rs` `spot_on_piece_ex` is one more reader of a rail's position: it sizes auto crossovers from the drawn gap
through `Rail` (`Rail::plain`), no longer from slot spacing unless the piece has a spread. So an auto crossover on an
eased double with no station spread is sized for the eased S, the same S `s_cap` times, and may come out longer than
before. Part of this landing.

**Second call (12-11, orchestrator, after the close check refused an end snap in `render_chainages`):** a rail ends
exactly at b (`Rail::chainages`, as master's `RailAt` did; I5 and joins need it). `stroke.rs` `render_chainages` stays
as on master. `stroke.rs` `ghost_tangent`, read only by the preview ghost, ends at the exact `len` too, so the ghost
follows the rails' one end rule; no plain-double branch in `preview_route_pieces`.

Written against master 57cf7d2d7 (no sim change since the sizing's 54914a143). Paths are under `trainworld/sim/src/track/`
unless they start with `docs/`. Nothing here was run. Landings 2 and 3 are T-6113 and T-6114; this plans only landing 1.

## Simplest model and invariant
- **Store the sum once, as a type.** `Rail` (today's `RailAt` in wasm/polylines.rs, moved to drawn.rs) is built per
  track and holds what its place is made of: own offset, stored profile (`ease_sum`, R4), station pushes looked up once
  (E1), linked ends (E16). It answers the whole sum and names its parts.
- **Invariant:** a rail's drawn offset, and each named part of it, is summed only inside `Rail`:
  - `laid_at(s)` = own + stored profile;
  - `push_at(s)` (and `push_excluding(s, nodes)`) = station pushes;
  - `off_at(s)` = laid + push + end ramp (E16 linked ends, or a lead's moved end);
  - `unpushed_at(s)` = `off_at - push_at`.
  Nothing outside `Rail` adds two of these layers together. The only sums left outside add a *trial's* pushes, which no
  stored state holds yet: `spread_clear` (laid + trial pushes) and across.rs's after-spread column (unpushed + trial push).
- **And:** a ghost piece is sampled at its rails' own chainages, so the ghost and the built rails are the same points.
- **Nothing simpler:**
  - Fixing only `s_cap` leaves three sums (`track_off_at`, `RailAt`, the preview's `ease_spans`) that drift apart
    the next time a layer changes, as `s_cap` did.
  - Baking pushes into stored eases was rejected in the sizing (every station edit rewrites its neighbours' eases).
  - `Rail` is existing code moved, not a new model.

## Changes
- **drawn.rs**
  - `Rail<'a>` (moved `RailAt`): `net`, `e`, `key`, `own`, `ends`, the spreads `Arc` and its push indices, `plain`.
    - Two constructors: `Network::track_rail(t)` and `Network::rail(e, key)` (own from `track_own`). A dead piece gives a
      plain rail at 0, as `track_off_at` does today.
    - Methods: `laid_at`, `push_at`, `push_excluding`, `off_at` (clamps s), `unpushed_at`, `stored_at` (laid + push,
      the value a link lands on), `pos_at` (x, y, heading), `point` (x, y, height), `len`, and `moved_to` (pub(crate)).
  - `track_off_at`, `track_pos_at`, `slot_offs_at`: one-line calls on `rail(e, key)`. Their ~30 production readers
    don't change.
  - `spread_push_at(e, key, s, exclude)`: `rail(e, key).push_excluding(..)`, so the push sum has one body.
  - `linked_end_offs`: the target's `rail(oe, okey).stored_at(os)`. A wider piece has no linked ends, so this can't recurse.
  - `track_end_offs`: `[unpushed_at(0), unpushed_at(len)]`, keeping its `!edge_ok` guard that returns `[NaN; 2]` for a
    dead piece (`stored_ends`, offset_tests.rs:28, walks every track id; a dead piece's `Rail` would say 0).
    - Same values as today: a linked end lands on its target; any other end is own + profile.
    - The frame is now named ("unpushed"), so it stops mixing frames silently.
  - `track_ease_off` becomes `track_laid_at(e, key, s)`: own + profile for callers that must not read spreads
    (`spread_clear`). It and `Rail::laid_at` share one private fn, so own + profile is written once. `track_moved_at`
    is deleted.
- **wasm/polylines.rs**
  - `RailAt` goes; the drawing half stays here as a second `impl Rail` block (`chainages`, `sample`, `tangent`), since
    drawn.rs must not import wasm's `render_chainages`. `RailAt::new(net, &spreads, t)` becomes `net.track_rail(t)`
    (:225, :295, :500, :624, :641, :768); `line_entries` and the locals drop `spreads`.
  - `lead_ends` reads `stored_at`, `own`, `moved_to`; **its lead move stays as it is** (on purpose: trains run over it).
  - `sample_mid` and the preview share one helper for the chainages of two rails' middle (both rails', `spaced`).
- **wasm/draw.rs `preview_route_pieces`**
  - One `Rail` per track. Chainages: the track's own `chainages(0, len)` per drawn track; the middle helper where a
    double is drawn as one; `render_chainages` for busways and nothing else.
  - Points: `rail.point`. A double drawn as one uses the mean of the two rails' points, as `sample_mid` does.
  - Lanes: from the two rails' `off_at`.
  - `wide_double` keeps reading `track_end_offs`. The speeds and the stitching stay as they are.
- **net/edit.rs `s_cap`:** each end reads its target's `rail(oe, key).stored_at(s_end)` (eases now counted).
  - It still returns None when the target track isn't compiled yet: keep the `piece_tracks(..).find(..)?` guard.
  - The frame flip and `tail_merge` stay as they are.
- **net/spread.rs `spread_clear`:** `place_m` (a copy of `slot_off_m`) goes. Each track's base at a sample is
  `track_laid_at` at that chainage. The trial's pushes are added as now.
- **wasm/across.rs `station_pick_with`:** the drawn offset and the `ease` line (drawn - push - slot) read one
  `rail(l.piece, l.key)`: `off_at(mid)` and `unpushed_at(mid) - own`. Same numbers.
- **invariants.rs**
  - `rail_points`: one `Rail` per track. `push` = `push_at`; `moved` = `off_at - laid_at`.
  - `EditProbe::rails_kept`: the same, from `net.rail(part, key)`. The doc on `RailPoint.moved` changes to match.
- **Docs**
  - docs/track-rules.md: R3, R4 and E16's code column names `drawn.rs` `Rail`.
  - docs/track-and-service.md, crossover speed: "`d` apart as drawn (`Rail`: eases and spreads), `s_cap`".
  - docs/code-map.md, the drawn.rs line: "`Rail`, where each track is drawn, and single-lead links".

## Readers, from a search (every one owned by **drawn.rs `Rail`** after this landing)
- **`RailAt`:** wasm/polylines.rs:41-149, :153, :225, :245, :263-275, :295, :373, :500, :624, :641, :766-768;
  polylines_tests.rs:417, :453, :476.
- **`track_off_at` (wrapper):** ends.rs:343; net/conns.rs:277, :377; wasm/crossovers.rs:441-442, :684, :751, :792, :981,
  :987, :1142, :1274, :1785; wasm/draw.rs:630 (goes), :767-768; wasm/across.rs:449; wasm/route.rs:857, :862, :1589,
  :1597-1598, :1641, :1684, :1688, :1801, :2659; tests (branch, crossover, offset, spread, polylines, lane_preview, mend).
- **`track_moved_at` (deleted):** drawn.rs:152; invariants.rs:256, :476.
- **`track_ease_off` (-> `track_laid_at`):** drawn.rs:95, :110, :140, :152; wasm/draw.rs:609 (goes); wasm/polylines.rs:83;
  polylines_tests.rs:619.
- **`spread_push_at` (wrapper):** invariants.rs:256, :474; net/edit.rs:118 (goes); wasm/across.rs:450 (goes);
  wasm/draw.rs:609 (goes); wasm/stations.rs:1094 (`exclude`); wasm/route.rs:1801, :1811, :1818 (T-6113's);
  polylines_tests.rs:608-609, :748, :754; spread_tests.rs:1523, :1558, :1621 (via the wrapper, unchanged).
- **`linked_end_offs`:** drawn.rs:108, :133; wasm/draw.rs:604 (goes); wasm/polylines.rs:60 (into `Rail::new`); mend_tests.rs:526.
- **`track_end_offs`:** wasm/draw.rs:575; wasm/snapshot.rs:130 (the app's `offsets`, stateRowsParts.ts:391: values
  unchanged); branch_tests.rs:578; offset_tests.rs:28, :601, :876, :2200, :2216, :2454-2464.
- **`slot_offs_at`:** drawn.rs:175; net/stations.rs:694; wasm/across.rs:163; wasm/route.rs:318; wasm/stations.rs:1082 (test only).
- **`track_pos_at`:** invariants.rs:255, :271; wasm/beside.rs:237; many tests.
- **`s_cap`:** net/edit.rs:94 `v_kind_cap_on`, feeding `v_cap` (:76, :80: preview limits, service speeds) and
  `v_kind_cap` (wasm/money.rs:489, wasm/snapshot.rs:792); branch_tests.rs:619; offset_tests.rs:872.
- **`spread_clear`:** net/spread.rs:616 (`spread_clear_pushes`, called at world/ops.rs:449), :1050.
- **`line_entries`:** wasm/polylines.rs:524, :691.

## Deletes
- wasm/polylines.rs: `RailAt` with `new`, `pushed_at`, `stored_off_at`, `off_at`; its `spreads` field and parameters.
- drawn.rs: `track_moved_at`; the inline sums in `track_off_at`, `linked_end_offs`, `track_end_offs` and `spread_push_at`.
- wasm/draw.rs `preview_route_pieces`: `ease_spans`, `zones`, `varies`, `zone_in`, `has_ease`, the extra-chainage loop,
  the linked `taper_lens` block, the `off_at` closure.
- net/spread.rs: the `place_m` closure. net/edit.rs: `s_cap`'s `off + spread_push_at` sum. wasm/across.rs: the `ease` subtraction.

## What the player will see
A crossover (or a parted double's single) whose ends sit where a double narrows or widens now gets the speed limit of
the curve it is drawn with; before, it was timed as if the double were at its plain spacing. Trains over those change
speed, so trip figures move a little on saves that have one. The ghost of new or reshaped track has exactly the points
the built track will have, so nothing shifts by a few centimetres when it lands. A station whose platforms push tracks
apart beside a narrowing track is checked against where that track is drawn, so a rare one may be refused or allowed
differently. No new player text. One changelog item, track area, `--fix`: "A crossover where double track narrows or
widens gets the speed limit of the curve it is drawn with."

## Edit time
- **Preview:** each non-plain rail samples its piece on the 5 m grid, as the map's rails already do: O(length / 5) per
  track per preview, no whole-world scan. `Rail::new` is one clone of the cached `spread_all` and one `linked_end_offs`,
  about one `track_off_at` call today.
- **`spread_clear`:** `track_laid_at` is a scan of the piece's few tracks plus `ease_sum`, and reads no spreads, so a
  trial never rebuilds `spread_all` mid-refresh. Wrapper callers in loops cost what they do now.

## Derived state
None. A `Rail` is built per read from stored tracks, eases and spreads, and never kept.

## What it leaves for T-6113 and T-6114
- **T-6113:** wasm/route.rs `end_target_offs` still aims push-free (`no_push` at :1801, :1811, :1818). It will read
  `Rail::unpushed_at` / `push_at` and aim at drawn offsets.
- **T-6114:** ends.rs `end_off` / `end_target` stay push-free (own + profile + owed, 1 mm `MEET_M`) while `leads_at`
  stays drawn (`LEAD_M` 0.5 m); the pickers (route.rs `link_pick`, `single_track_pick`, conns.rs `bundle_pick`) stay
  separate. T-6114 folds them onto `Rail` after T-6081, which edits route.rs and conns.rs, so this landing touches neither.
  It also owns the last split: `s_cap` takes `linked_ends(..).first()`, `linked_end_offs` exactly one wider target; only
  the value they read is shared now.

## Production files
- trainworld/sim/src/track/drawn.rs#*
- trainworld/sim/src/track/wasm/polylines.rs#RailAt#sample_mid#rail_polylines_in#lead_ends#line_entries#line_polylines_in#stop_stands_in#platform_way_in
- trainworld/sim/src/track/wasm/draw.rs#preview_route_pieces
- trainworld/sim/src/track/net/edit.rs#s_cap
- trainworld/sim/src/track/net/spread.rs#spread_clear
- trainworld/sim/src/track/wasm/across.rs#station_pick_with
- trainworld/sim/src/track/invariants.rs#rail_points#rails_kept
- trainworld/sim/src/track/wasm/polylines_tests.rs#t5881_ghost_is_the_rails (and the `RailAt`, `track_ease_off` call
  sites :417, :453, :476, :619; :619 becomes `track_laid_at`, so the `own` local at :606 goes); trainworld/sim/src/track/wasm/branch_tests.rs#t5881_crossover_across_a_taper_takes_its_drawn_s
- docs/track-rules.md, docs/track-and-service.md, docs/code-map.md
- **Overlap (master...tw/*, 12-11):** no open tree edits these functions. t5862 and t6080 edit other functions of
  wasm/draw.rs (`with_clear`, `push_pieces`, `tracks_spaced`); t5900 edits net/edit.rs's line setter. Rebase only.

## Tests (each fails on master, then passes)
- **`t5881_crossover_across_a_taper_takes_its_drawn_s`** (wasm/branch_tests.rs, shaped like t5173 at :591):
  `eased_joint()`, a crossover laid by the player's path (`draw_xo`, or `add_route` as t5173) with its ends on the eased
  stretch beside `taper`. Premise: at one end `track_off_at` differs from own + push by at least 0.5 m. Claim: `s_cap`
  equals `geom::s_speed(L, gap)` within 0.2 m/s, the gap between `track_off_at` at its two ends. No crossover on the
  ease in 2 tries (narrow side, then wide): stop and report the shape needed.
- **`t5881_ghost_is_the_rails`** (wasm/polylines_tests.rs): on `eased_joint()`'s `narrow_piece` (eases) and
  `four_track()`'s `main` (pushes), `preview_route_pieces(net, &[e])` split at its -1 speed breaks gives per drawn track
  the points of that track's `rail_polylines_in(net, &[e])` row: same count, each within 1e-6 m.
- **Every existing test passes unchanged.** If a spread test's result flips (`spread_clear` now counts eases), stop at
  the first one and report it with both outcomes and your read of which is right (her 12-10 rule). Don't change its
  expected result.

## Done command, budget
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (this moves speeds: her 12-08 rule).
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`.
  The real NYC and Tallinn saves must still report 0 I3/I5 breaks.
- `node trainworld/checks/gates.mjs --change fix`. No app change: no typecheck, no WASM build.
- Budget row "Trip figures, sim". The orchestrator's one NYC figure diff at landing should show small moves only on
  lines over crossovers on tapers.

## Estimate and builder
- Similar: T-5833 L1a (line rows onto `RailAt`, Neon) +229 lines, 58 min for its landing run, 141 over three
  (launches.jsonl:492-499); T-6004 (stroke rows, same file, Opus) about 97 min over three runs.
- This landing: about +180 / -200 lines, mostly moved: **about 80 min** plus the full suite.
- **Builder: Gemini Neon** (track work; nothing it runs needs `vite-node`).

VERDICT: simplest
edit time ok
derived state: none
visible: crossover speed caps on tapers (trip figures move a little); ghost points equal built rails; rare spread refusals near a taper may change
gaps: T-6113 (aim ends at drawn rails), T-6114 (one picker, one meet test); `s_cap`'s and `linked_end_offs`' target selection rules still differ (T-6114)
