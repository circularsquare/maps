# T-6592 plan: a line keeps one width along its whole way

**Call made mid-build, 12-18 09:05 (orchestrator, to t6955):** Orchestrator: thanks for stopping. Fixture setup is yours to fix (trainworld/CLAUDE.md: changing a test's setup so it lays track the way the game does is fine). Make the line in four_track() run its two directions on two neighbouring tracks over the same window, by the game's own calls (for example exact stops with the out stop on one track's platform and the back stop on the neighbour's, or two-way running as her Leeds approach does), so the test checks what the plan says: one LINE_PAIR stroke for that window, no third track joining. If four_track() can't give that without changing what other tests expect, add a small scene beside it instead. Keep the assertion as the plan wrote it. Then the ignored real-saves diagnostic (on the saves that load; US packs are offline, so say which ran), the WASM build, the typecheck, one screenshot of her Leeds save's four-track approach at zoom 16-17 (C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t6904/trainsworld-leeds-day-2.save) on your own Vite, gates, report. boot-smoke.mjs isn't needed.

Written 12-18 against master 08d22e784 (T-6900/T-6908 landed as 33dbd4463). Read only; nothing run. Paths under
`trainworld/app/src/map/` unless they say `sim/`. Her words: 12-14 "a tram line's visual thickness juts changes a lot when
i would want it to be uniform. seems like it gets thinner whenever nearish an island platform"; DECISIONS 12-14 "a line's
stroke is one width with or without an island platform"; 12-17 "maybe one is getting treated as single track and another
segment is getting treated as double"; goal L1 "A line's width depends only on how many lines run beside it".

**The Context is stale.** The 10.7 vs 8.0 px step was per-track strokes pulled onto the middle; since T-6900 they stay on
their rails and a pushed-apart double is one stroke, so the two forms of a lone line now agree. What is left on master:
- **Single vs double:** a lone line is W on one track and W + g on a double (g = its two tracks' spacing on screen): Berlin
  z15 10.6 vs 13.4 px, z16 10.6 vs 16.2. That is her 12-17 "single track ... double".
- **Island bulge:** g grows to 2.5 pitches beside an island, so the band swells to 17.6 px at z15 (13.4 elsewhere).
- **Ribbon vs lone:** lines in a ribbon fold g away by `bandOn`, a lone line does not, so a line widens by g where it
  leaves a ribbon on the same double.
- **3+ track pieces** send a line on two tracks as two per-track strokes, each with its own high speed wire (T-6955, Leeds).

## Why the earlier fixes didn't hold
- T-5750 (12-07) made single 0.71x and double 1.24x on purpose: two scales by track count.
- T-5265 (12-03) matched the forms by pulling per-track strokes onto the middle: two code paths, no test comparing them.
- T-6066 (12-10) gave every stroke one scale, but the double's stroke kept its own spacing term; each form tested alone.
- T-6116 (12-10) parted tracks on their own spread curve; T-6143 replaced it the next day.
- T-6143 (12-11) added the spacing G to lone one-stroke lines only; ribbon lines kept folding it, per-track strokes stayed
  on the middle: three rules.
- T-6176 (12-16) was scoped to pairs and measured them against the lone line's W + G, so it kept the step.
- T-6900/T-6908 (12-18) made the lone forms agree by giving every lone stroke W + true spacing (the single/double step and
  island bulge stay), left ribbons folding, left 3+ pieces per track; its test compares forms only for high speed, mode 0.

Common cause: the spacing term is decided in each branch (`pairW` with `lv` or `lfm`, `paired`, `ramping`, where a
per-track stroke sits), and a line on two tracks arrives in two forms depending on the piece's track count.

## Simplest model and invariant
- **Invariant:** outside station boxes, a line's drawn width is W + spread, where W is its kind's width for the view,
  zoom and lines beside it, and spread is 0 on one track and on two tracks grows from 0 to their true spacing g as
  4 m on screen goes from 4/7 to all of the size at which its view draws two tracks apart (Line view: the line's own
  unbanded W, where its two tracks' strokes stop overlapping; Traffic: `LANE_PART_PX`, where its lanes part); never
  less than keeps both rails inside (g - W). Spread reads the unbanded W, so it is the same in a ribbon and alone. One owner, `strokeWidth.ts`, computes both; every stroke form reads them.
- **Store once (sim):** a line on two neighbouring tracks of a built piece over one window is always one pair row
  (E19), whatever the piece's track count. Then "on two tracks" has one form, and the app needs no partner lookup.
- **Pixel check:** once spread = g, the pair stroke paints exactly two strokes W at +-g/2 (T-6900's I-B, unchanged).
  Before that it is one line W wide over both rails. In Traffic the growth is laneState's `grow`, already a uniform.
- **Why nothing simpler works:**
  - Keep W + g (today): the step and bulge above stay; L1 and her 12-14 decision stay false.
  - Reuse `bandOn` for everyone (12-14 note A.1): it ends at the narrowest line or the box cap (3.6 px on her saves at
    z15), so spread is full from about z15.4 and the step stays from there to z16.6.
  - Pull per-track strokes toward their partner in the app (T-5265, `pinFor`): each stroke needs its partner, and that
    pull is what made T-6900's Bunsenstrasse knob.
- **Left that no model removes:** close in a double must show two tracks, so between spread starting and the tracks
  parting (about z16.1-16.6 rail, z15.4-16.2 tram) a double is wider than a single. A short zoom window, never a step at
  one zoom.
- **Track rules:** 0 rows added, 0 removed. E19 reworded (30 words): "When a line runs on two neighbouring tracks of a
  built piece between the same two places, it is drawn as one wide stroke down their middle, following the tracks."

## Two landings (over 90 min together)
- **Landing 1 = T-6955, re-scoped "A line on two tracks of a four-track piece is one stroke"** (sim, about 45 min,
  Astra). Widths unchanged today (pair = two per-track strokes at +-g/2), one wire instead of two at Leeds. Its Goal holds.
- **Landing 2 = T-6592 {after: T-6955}** (app, about 80 min, Astra): the spread owner.

## Changes, landing 1
- **sim/src/track/compile.rs `shares_line_stroke`:** any built piece of two or more tracks (planned still excluded).
- **sim/src/track/wasm/polylines.rs `stroke_groups`:** today it pairs a row with the first prior row of the same window
  (`first.get_or_insert`) and never asks whether that group is already paired, which on 3+ tracks would put three tracks
  in one pair or miss a neighbour. New: a row joins a group on its own track with the same shape as today; otherwise it
  searches its piece's bucket for a group whose lead row has the same window (`SAME_S`), lies on a neighbouring track
  (no other track of the piece between them at the window's middle chainage), and has no pair yet (`pair.is_none()`),
  and pairs with the first such group (rails within `PAIR_LIMIT_M`, as today); no match, its own group. A paired group
  never takes a third track. Doc comment: "piece", not "double".
- **sim/src/track/wasm/polylines_tests.rs `check_strokes`:** expects a pair only where the builder would make one: the
  two rows lie on neighbouring tracks and neither row's stroke is already a pair with another track; a row on a third
  track of the same window is expected unpaired. Every row still lies on exactly one stroke.
- **sim/src/track/wasm/polylines_tests.rs:** new `t6592_four_track_line_on_two_tracks_is_one_stroke` on `four_track()`
  (wasm/tests/scenes.rs): each line on two neighbouring tracks of `main` over one window is one `LINE_PAIR` stroke, points
  midway (0.01 m), lane = gap / pitch, `check_i5` holds. If the fixture has no line on two non-neighbouring tracks,
  that case is not built (no invented scene).
- **sim/src/track/wasm/mend_tests.rs, new ignored `t6592_real_saves_two_track_strokes`:** loops `city_saves()` (NYC,
  Tallinn, as `t6416_her_niigata_parallel_tracks_cross_nothing` does), loads each with `load_real`, prints its
  `load_breaks` I5 lines and how many two-track stretches stay per track because the two windows differ. Report the
  numbers; no threshold. An I5 break marked "(pair)" on a piece of 3+ tracks is real: report it.
- **docs/track-rules.md E19:** the wording above; test column adds the new test.

## Changes, landing 2
- **strokeWidth.ts:** `lineGrowth(G, partAt)` (0 to 1 as G goes from 4/7 of `partAt` to all of it) and
  `lineSpreadPx(g, growth, W)` = max(g x growth, g - W, 0), with GLSL twins (as `BAND_WIDTH_GLSL` in bandConstants.ts).
  **W here is the line's unbanded width**, what it draws alone: its ramp x `wmul` x `lineK` x mute, capped in boxes,
  before `bandWidth`'s ribbon share. So the spacing term is the same in a ribbon and alone (ribbon bands sit at slots
  off their rails anyway, T-6147). The header comment says it owns the spacing term too.
- **rendererShaders.ts `STROKE_VS`:** `pairW` is the owner's spread from `lv` and the unbanded W for every built line
  stroke (Line, Traffic, station-box pass, bands); growth is `lineGrowth(G, W)` in Line view and `u_lanes.z` in Traffic
  (laneState's `grow` is `lineGrowth(G, LANE_PART_PX)`, so no new uniform and no renderer.ts or rendererDraw.ts edit).
  `paired`, `ramping` and the `lfm` form go. `pairEdge`'s `lone` is W + spread. The tram and high speed wire offset,
  `innerGap` and the Traffic mode 1 band read it unchanged (in Traffic spread = G once t > 0).
  `bpLine` keeps full spacing: it fills blueprint's middle, whose tracks sit at true offsets (T-331, R38).
- **docs/ui-map.md** "Widths and double track": the rule. **DECISIONS.md** Map: her 12-14 decision built; lone lines no
  longer add the spacing while folded (reverses that part of T-6143; tracks and trains stay at true offsets).
- **Changelog:** one item, area map, `--fix`: "A line on double track is as wide as on single track until its two
  tracks come apart, also beside island platforms."

## Readers, from a search (owner in brackets)
| Thing | Readers (file:line) | Owner |
|---|---|---|
| line W | rendererShaders.ts:371-375, :419-422, :606; strokeWidth.ts:22-34; rendererDraw.ts:67, :174, :248 | strokeWidth.ts |
| spacing term | rendererShaders.ts:356, :396-400, :434, :437-438, :443, :460, :475, :609 | strokeWidth.ts (new) |
| fold `bandOn` | rendererParts.ts:90-98; rendererDraw.ts:174-181; drawnJoins.ts:18, :26; rendererShaders.ts:382-397 | rendererParts.ts |
| growth, lanes | rendererParts.ts:63-67, :103-113; rendererDraw.ts:216-223 (`u_lanes.z` = grow) | rendererParts.ts |
| band share, pair | bandConstants.ts:25-34; rendererShaders.ts:420, :441-446; oneWayMarks.ts:450 | bandConstants.ts |
| box cap | rendererDraw.ts:92, :175; rendererShaders.ts:422, :469 | rendererDraw.ts |
| Traffic widths | demandLayers.ts:50, :54; trafficBands.ts:103-125 | demandLayers.ts |
| pair form | sim compile.rs:421-434; sim polylines.rs:373, :383-418, :652; polylines_tests.rs:199; networkLines.ts:552, :1085; drawnJoins.ts:57 | compile.rs `shares_line_stroke` |

Unchanged on purpose: pick.ts:34-35, :320, :451 and trackHover.ts:231 reach out from each rail, so they still cover the
narrower drawn stroke (up to g/2, at most 3 px, of extra reach). drawnJoins.ts:41-47 checks each row's real rail, which
the coverage term keeps inside its stroke. Trains (rendererShaders.ts:1567-1569, samples on rails) stay on their tracks.

## Deletes
- Landing 1: the `edge_tracks == 2` clause of `shares_line_stroke`.
- Landing 2: `paired`, `ramping` and the `shared ? bandOn : 0` branch in `STROKE_VS`; the `lfm` choice in `pairW`.

## What the player will see
Line view, zoomed out to about zoom 16: a line on double track is as wide as the same line on single track (10.6 px at
zoom 15-16 where it was 13.4-17.6 on doubles), beside island platforms too, and where it leaves or joins a ribbon. Closer
in, the line grows into its two tracks over about half a zoom level and then parts as today. On a four-track approach
(Leeds) a line on two tracks is one stroke with one white wire, as on the double. Traffic view: the same far out; doubles
grow into their two tracks as 4 m goes from 4 to 7 px, then part as today. Two lines side by side at zoom 15 are 12.7 px
where they were 14.1 (still 120% of the narrower lone line). Trains stay on their real tracks, so from about zoom 15.3 to
16.5 a train on a double sits 1.4-3 px off its line's middle and its outer edge sticks out of the line by up to 2 px.

## Not asked for (one question each)
- Trains sticking out by up to 2 px at zoom 15.3-16.5: OK, or should trains follow the line's drawn tracks there (a
  follow-up: one more reader of the spread in the train shader)? I'd accept it; it keeps "trains on their track" literal.
  **Her answer 12-18 ~11:25: "yes trains can stick out past theirdrawn lines."** Landing 2 waits only on the
  Line-vs-Traffic width list (artifacts/trainworld/review/line-widths-line-vs-traffic.md) being folded into one plan.
- Lines are still narrower through station boxes (the box cap, T-236). Keep that?
- A planned stretch of a line keeps blueprint's narrower look. Keep that?
- Idea: Traffic could grow each line into its tracks at its own width, as Line view will (fits T-6909).

## Edit time and derived state
- Landing 1: one neighbour test per pair candidate (a piece has at most 16 tracks), in the same pass. No whole-world
  scan, no new per-edit work. Landing 2: a few shader operations per vertex; no new pass, buffer or uniform upload per edit.
- Derived state: none. Pair rows are worked out on each read; the spread is a pure function of the zoom and the stroke.

## Goals
None made less true. L1 becomes true for one track vs two, islands, ribbons and four-track pieces. Still untrue after:
station boxes (cap), planned stretches, the half-zoom growth window, and Traffic close in (T-6909). L2 and L4 unchanged:
the join check and trains read real rails.

## Production files
- Landing 1: trainworld/sim/src/track/compile.rs#shares_line_stroke; trainworld/sim/src/track/wasm/polylines.rs#stroke_groups;
  trainworld/sim/src/track/wasm/polylines_tests.rs#t6592_four_track_line_on_two_tracks_is_one_stroke#check_strokes;
  trainworld/sim/src/track/wasm/mend_tests.rs#t6592_real_saves_two_track_strokes; trainworld/docs/track-rules.md
- Landing 2: trainworld/app/src/map/strokeWidth.ts#lineGrowth#lineSpreadPx#LINE_SPREAD_GLSL; trainworld/app/src/map/rendererShaders.ts#STROKE_VS;
  trainworld/app/src/map/strokeWidth.test.ts#*;
  trainworld/docs/ui-map.md; trainworld/DECISIONS.md
- Overlap: T-6909 and T-6568 edit `STROKE_VS` and the band code; check `agent-tree.mjs list` at launch.

## Tests and done
- **Landing 1:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`; the same with
  `t6592_real_saves_two_track_strokes -- --ignored --nocapture` (new I5 breaks are real: report them); `agent_cargo.py wasm`,
  then `node trainworld/checks/boot-smoke.mjs --city nyc`; `node trainworld/checks/gates.mjs --change fix`. Budget: sim
  row without `--full` and without the NYC figure diff (no route or capacity moves).
- **Landing 2, strokeWidth.test.ts** (from the shader's own source, as now). The invariant loop, every kind (rail,
  tram, high speed) x view (Line; Traffic at the thinnest, a middle and the busiest riders) x muted or not x box cap or
  not x spacing 1 and 2.5 pitches x zoom 9-20 every 0.05, at every switch of form:
  - one track vs two tracks: the difference is exactly the owner's spread, and 0 while 4 m is under 4/7 of the part size;
  - in a ribbon vs alone: the spacing term (`pairW`) is identical, since both use the unbanded W; only the band share
    and pair extra differ (the existing pair loop, including "inside edge moved", keeps passing unchanged);
  - Traffic mode 0 vs modes 1-3 across t = 0, at `wmul` = 1 only: same outer edges. Other rider widths jump there
    today because modes 1-3 ignore `wmul`; that is T-6909, not this task;
  - `lineGrowth(G, LANE_PART_PX)` equals laneState's `grow`; the shader's spread equals `lineSpreadPx`; both rails lie
    inside the stroke (the pair-row check at the end, unchanged);
  - no jump between neighbouring zooms beyond the analytic change (today's 0.5 px rule).
  Expected values this plan changes (the builder updates and lists them): the high speed middle-vs-two-tracks check
  (one.w + G becomes one.w + spread), "double width", "transparent centre" and "centre stripe" in the island loop, and
  the "single + G" case in the shape loop. Any other changed expectation: ask. Also `npm run check --prefix
  trainworld/app`, `npm run test:ts --prefix trainworld/app -- src/map/bandConstants.test.ts`, gates `--change fix`.
- **Sheet (UI budget):** T-6900's saves (artifacts/trainworld/scratch/t6900/comparison.save with its in-memory city key fix,
  berlin.save), master vs after, Line view, zoom 14-18 every 0.2: single, double, high speed double, the island stretch,
  plus Leeds' four-track join at 16.5 and 17 if her save loads (scratch/t6900/fetched/leeds-day-2.save); one Traffic row.
  Judge every neighbouring pair of zooms for a width jump; name any.

## Estimate
- Similar: T-6900's first landing (+40/-38, shader) one Astra run of 15 min; T-6176b (+72/-35) 16 min; T-6900's final
  round about 100 min over four Astra runs (it rebuilt its scene each time; this reuses it).
- Landing 1: about 40 lines and a test, **about 45 min**. Landing 2: about 60 lines, the test loop and the sheet,
  **about 80 min**. Builder Astra for both (it runs agent_cargo and test:ts).

VERDICT: simplest
