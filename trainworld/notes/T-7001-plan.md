# T-7001 plan: tram lines take high speed's zoom rules, with their two thin wires as the mark

**Call made mid-build, 12-18 15:20 (orchestrator, to t7001):** Opus visual review: artifacts/trainworld/claude-reviews/t7001-visual.md, verdict FIX on evidence: the shots don't show the wires. No code change is asked for yet; re-shoot so the look can be judged. (1) A master baseline from your tree's own Vite on master (git stash is shared, so build master's look another way: a second Vite on a clean copy, or check out master's rendererShaders.ts/strokeWidth.ts/draw.ts into a scratch copy, never stash). Cores were all claimed by builds a moment ago; if the ledger wait times out again, wait and retry rather than skip. (2) Pick spots on served tram lines with trains running: one single track, one double track, one single-to-double join, found from the save, not the station of a line with 0 trains. (3) Shoot at devicePixelRatio 2 and add 3x crops of the tram stroke, so a 1 px wire is visible; also crop a high speed line at the same zooms to show the switch zoom matches. (4) Sheets: master beside after, z14-18 every 0.2, per spot, Line and Traffic. (5) Say whether review finding 6 (green strokes on the inner edge of each track at Line 4's station, z17.4-18) is on master too. Then judge your own sheets against her words and report.

**Call made mid-build, 12-18 15:47 (orchestrator, to t7001):** Second visual review: artifacts/trainworld/claude-reviews/t7001-visual2.md, FIX on findings 1 and 4. Orchestrator call on finding 10 (decided from her words, 'everything we apply to high speed we should prboably also apply to tram', and T-7001's own Context 'Widths, splits and bare track follow high speed's rules'): tram lines take high speed's widths; drop the 0.75-of-rail tram width wherever it lives (one owner), keeping only the thin white wires as tram's difference. Update the docs line that says 0.75. That should make finding 1 (no wires visible on single tram track zoomed out) go away; show it with the same 3x crops. Finding 9: look at the z16.6-16.8 Traffic mid-slide frames and say whether the wire is lopsided or pixel rounding; fix if lopsided. Finding 4 (one track of a tram double uncoloured, also on master): check whether Line 9 and Tram Live really run on only one track there (their service), and say which; don't change it here. Then rerun your checks and the sheets (master beside after), and report.

**Call made mid-build, 12-18 15:57 (orchestrator, to t7001):** Orchestrator, one question before landing: in sheets/sheet-hsr-vs-tram-line.png the tram single (after) is still far thinner than the high speed single at the same zoom (z18: tram about a quarter of Line 2's width; z15: about half), and Line 4's tracks look thinner than Line 3's. Is that a width rule that depends on something else (trains per hour, riders, line kind) and so expected, or is a tram width scale still left somewhere (track width, a ribbon, the diagram)? Find out from the code and the save's figures, fix it if a tram-only scale remains, and report which. If it is expected, add one sheet comparing a tram line and a regular rail line with the same service so the widths can be judged.

Written 12-18 against master 052421083 (STROKE_VS last changed by 50f29acb6, T-7004). Read only; nothing run. Paths
under `trainworld/app/src/` unless they say otherwise.

Her words, 12-18: "everything we apply to high speed we should prboably also apply to tram. to keep stuff consistent";
ask a-2026-12-18-19, should tram take high speed's white centre: "no. they have their own thinner line. but like yeah
thats the only difference"; "i kinda like how tramlines have 2lines whenzoomed out"; ask a-2026-12-18-22: "for tram:
zoomed out i do want two thin white lines. close in it should get one line each. the thin white lines here represent
the cable above the tram." So the cable stays on single track close in (one wire), unlike high speed's white (T-7003),
and high speed's white and its pale close-in middle (T-7004) are the part tram swaps for its wires.

## Where tram differs from high speed today
| | High speed (master) | Tram (master) | After |
|---|---|---|---|
| Line view, single track | white third, times `1 - t`: gone by t = 1 | two wires at `WIRE_OFF * w` either side at every zoom | two wires meeting as one over `t` |
| Line view, double / split | white third; pale middle from t > 0 | wires at `max(WIRE_OFF * w, pairW / 2)`: on the track centres already from 4 m = 3.3 px (about z15.3 Leeds) | wires move onto the tracks over `t` |
| Traffic, single | band and track white times `1 - t` | two wires at t = 0, one wire from the first frame of t > 0 (a jump) | two meeting as one over `t` |
| Traffic, double | band keeps its third, tracks none | two wires, then one per track from t > 0 | unchanged (same switch) |
| Crowded band in a Traffic ribbon (`late`) | white drawn | no wires (`!late`) | wires drawn |
| Wire size | from `cw` | from `w` (`cw` + 1 on a ribbon band) | from `cw` |
| Bare track | grey stripe at the piece's centre; moves between the tracks at `bareApart` | two wires; one per track at `bareApart` (single: one) | unchanged: same zoom, same in both views (T-6968's loop covers tram) |
| Widths | ordinary; bare built 1.4x far out (`HSR_WIDTH`) | `TRAM_WIDTH` 0.75 of its kind | unchanged: each kind's own scale (R38) |
| Fade far out | white: none | wires fade below 3 to 5 px of line (`u_hsr.y/z`), 0.7 px floor | unchanged: Not asked for |
| Planned lines, blueprint, ghost | white at every zoom | wires only once t > 0, rail colour | unchanged: Not asked for |

## Simplest model and invariant
- **Invariant:** a tram line stroke (kind 1, built or Traffic) has two wires at `mix(WIRE_OFF * cw, pairW / 2, t)`
  either side of its middle, where `pairW / 2` is its tracks' centre (0 on one track). So on one track they meet as one
  centred wire at t = 1 and stay one closer in; on a double or a station's split they reach each track's centre at
  t = 1 and follow it. A track a line stroke draws alone on a two-track piece (lane modes 2, 3) has one centred wire.
- **Same zooms as high speed:** `t` is the factor high speed's white and middle take (`laneState`, `u_lanes.y`: 4 m on
  screen 7 to 10 px; Leeds about z16.3 to z16.8). The split rule is high speed's: `lfm > 0` (pairW > 0) counts as two.
- **One expression, no branch added:** the `max(...)` in lane mode 0 becomes the `mix`, and lane mode 2 on one track
  (Traffic) takes the same `mix`, where `pairW` is 0. `t` and `pairW` are already there; nothing jumps, since `t`, `cw`
  and `pairW` move smoothly with zoom and along a throat. At a single meeting a double's narrowing end (`pairW` to 0)
  both are one centred wire at t = 1; keeping `max` for doubles would leave two wires 1.5 px apart meeting one there.
- **Wires stay on their track:** worked at Leeds (dpr 1, tram line 6.44 px, lane 0.6 x 4 m x 0.75): t = 0, wire 2.3 px
  out on a band whose see-through gap is 0.3 px; t = 0.3, 2.8 inside its track's colour 1.2 to 6.7; t = 0.9, 4.6 inside
  2.6 to 7.1. The test checks it at every zoom.
- **Why nothing simpler works:** high speed's factor on width (`1 - t` on `hw`) would erase the single's cable, against
  her "one line each". Keeping `max` and fading only the single's offset (lfm branch) works for singles but leaves the
  double switching near z15.3, not where high speed does, and the step at a single-into-double join.
- **Track rules:** 0 rows added, 0 removed (R38 widths untouched; no row draws wires).

## Changes
- **rendererShaders.ts `STROKE_VS`, the tram wire branch:** the offset becomes the invariant's `mix` for kind 1 strokes
  in lane mode 0 and in lane mode 2 on one track (`lfm <= 0`); 0 for kind 1 tracks drawn alone on two-track pieces;
  bare track (kind 0) keeps `WIRE_OFF * w` in lane mode 0 and 0 apart, as today. Wires sized from `cw` (`wireWidth`
  and the offset). Drop `!late` from the branch's condition. Comment, one line: her 12-18 rule, the cable on every
  track, two wires meeting as one on single track as a double's tracks part.
- **One copy of the wire shares:** `WIRE_OFF` and `WIRE_SHARE` move to strokeWidth.ts beside `HSR_WHITE_SHARE`;
  rendererShaders.ts and diagram/draw.ts import them (draw.ts had its own copy). `WIRE_MIN_PX` and draw.ts's
  `TRAM_WIRE_MIN_PX` stay where they are.
- **docs/track-and-service.md**, the tram look sentence (street and tram track "look alike on the map"): wires on a
  line move onto its tracks as a double's tracks part (4 m from 7 to 10 px on screen), so on single track the two meet
  as one down its middle; bare track keeps one along each track once drawn apart; blueprint's only then.
- **DECISIONS.md** Map: her 12-18 calls (tram follows high speed's rules; the cable stays on single track; tram takes no
  white or pale middle).
- **Changelog:** one item, area schematic, `--note "after T-7003, T-7004"`: "Zooming in, a tram line's two thin white
  lines move onto its tracks at the same zooms high speed lines change: one down the middle of single track, one on
  each track of double track."

## Readers, from a search (owner in brackets)
| Thing | Readers (file:line) | Owner |
|---|---|---|
| wire offset `v_wire.w` | rendererShaders.ts:258, :311, :621, :626, :745-746, :753 | `STROKE_VS` tram branch |
| wire half width `v_wire_hw` | rendererShaders.ts:259, :312, :612, :619, :622, :705, :726, :746-748; strokeWidth.test.ts:43, :46, :239, :258-269 | `STROKE_VS` |
| `WIRE_OFF`, `WIRE_SHARE` | rendererShaders.ts:29, :619, :621; diagram/draw.ts:31, :766 | strokeWidth.ts (moved) |
| `t` | rendererShaders.ts:358; rendererParts.ts:100-106 `laneState`; rendererDraw.ts:223 (`u_lanes`) | `laneState`, unchanged |
| `pairW`, `lfm` | rendererShaders.ts:358, :402, :438, :462, :621 | `STROKE_VS`, unchanged |
| `late` | rendererShaders.ts:410-411, :482-485, :617 | `STROKE_VS` |
| wire colour | rendererDraw.ts:205; shadeTable.ts:74, :97, :112; diagram/draw.ts:32, :768 | shadeTable.ts `tramWire`, unchanged |
The diagram (diagram/draw.ts `paint`) has no zoom of this kind and keeps two wires; only its constants' import changes.

## Deletes
- The `max(WIRE_OFF * w, builtLine ? 0.5 * pairW : 0)` offset and the `!late` clause in `STROKE_VS`.
- diagram/draw.ts's own `WIRE_OFF`, `WIRE_SHARE`.
- track-and-service.md's "one along each track once they part" for lines (replaced by the rule above).

## What the player will see
Line view, a tram line on single track: zoomed out unchanged, two thin white lines. Zooming in, from where double track
starts to show its two tracks (about z16.3 at Leeds) to about z16.8, the two lines slide together into one thin white
line down the middle, which stays at every closer zoom. On double track: two lines zoomed out as today; from about
z15.3 to z16.3 they sit a little closer together than today (about 2.3 px from the middle against 3.5 at z16.2), then
slide out onto the two tracks by z16.8; close in one on each track, as today. Traffic view: single track does the same
slide instead of jumping to one line at z16.3; double track unchanged. Crowded tram lines in a Traffic ribbon keep their
wires. Bare tram track, planned tram lines, widths and the schematic: unchanged.

## Not asked for (one question each)
- Far out (below about z12) tram lines lose their wires as the line narrows; high speed keeps its white at every zoom.
  Keep wires at every zoom too? I'd keep the fade: two wires on a 2 px line would turn it white.
- Planned tram lines show no wires until the tracks part, then in blueprint blue; planned high speed lines keep white
  at every zoom. Give planned tram lines wires zoomed out too? I'd leave it (no room between blueprint's rails).
- Idea: the white half-pixel soft profile changes once when the two wires become one (`rWire` 0.5 to 1 in `STROKE_FS`,
  same ink). If the sweep shows it, ease `rWire` with the offset; otherwise leave it.

## Edit time, derived state, goals
Render only: one `mix` per vertex in place of a `max`; no new pass, uniform, cache or per-edit work. Derived state:
none; a second copy of two constants folded. Goals: none made less true (L1 widths, L4 trains untouched).

## Production files
- trainworld/app/src/map/rendererShaders.ts#STROKE_VS#WIRE_OFF#WIRE_SHARE
- trainworld/app/src/map/strokeWidth.ts#WIRE_OFF#WIRE_SHARE
- trainworld/app/src/diagram/draw.ts#WIRE_OFF#WIRE_SHARE
- trainworld/app/src/map/strokeWidth.test.ts#*
- trainworld/docs/track-and-service.md; trainworld/DECISIONS.md; trainworld/changelog/next.json (through tools/changelog.py)
- Overlap: T-7008 (polylines.rs stroke_groups) touches no file here.

## Tests and done
- Fixture: strokeWidth.test.ts's `env`/`drawnOf` harness and the T-6967 invariant loop's shape; add `pairW` to the
  fields `drawnOf` returns.
- **Tram wire loop:** tram line x Line view and Traffic (thinnest, 1, busiest crowded) x lane 0, 1, 2.5 x alone or a
  2- and 3-line ribbon x box cap 0 or 4 x muted x selected x every lane mode `laneModes` draws x zoom 9-20 every 0.05.
  It must show: offset equals `mix(WIRE_OFF * cw, pairW / 2, t)` in lane mode 0 and on one track in lane mode 2, and 0
  on a two-track piece's own track; `hw` as master's formula with `cw`; once `innerGap > 0` each wire lies inside its
  track's colour; between neighbouring zooms the offset changes by no more than its formula's change plus 0.5 px; the
  crowded ribbon case draws wires.
- **Unchanged:** bare tram track (the T-6968 loop) and planned tram lines give master's offset and `hw`.
- Changed expectations: none exist for tram wires today. Any changed expectation elsewhere: ask.
- `npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app -- src/map/strokeWidth.test.ts
  src/map/bandConstants.test.ts`; `node trainworld/checks/shader-varyings.mjs`; gates `--change fix`.
- **Zoom sweep (deciding check):** her Leeds save with tram line 14
  (artifacts/trainworld/scratch/t7002/trainsworld-leeds-day-8.save), master served on a second port beside after, same
  camera; Line and Traffic, z14 to z18 every 0.2, view toggle checked before each shot (Traffic shows the riders band),
  a regular and a high speed line in frame where the save allows. Tram single and double track both in frame: if the
  save lacks one, lay it with the tram tool through play.mjs, the same clicks in both builds. Plus z16.2 to z16.9 every
  0.05 on single tram track in both views, one frame at a single joining a double at z17.5, and bare tram track at
  z15 and z17. Copy artifacts/trainworld/scratch/t6967/sweep_leeds.js. Name any frame where a single shows two wires
  above z16.8, a wire leaves its track's colour, anything differs below z15.2, bare track differs at all, or
  neighbouring frames step.

## Estimate
Similar: T-7003 (48 min launch to landing with a mid-build reshoot), T-7004 (44 min, three mid-build calls). About 8
shader lines, a constant move, one test loop, two doc lines and the sweep: **about 45 min**. Builder Neon, resumed from
t7004 (it holds this shader and the Leeds sweep scripts).

VERDICT: simplest
