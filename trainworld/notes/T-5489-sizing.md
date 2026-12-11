# T-5489 sizing: single-rail track (read-only, master 57cf7d2d7, 12-10)
**In plain words.** Today a double or quad is one stored centre line plus a track count, and each rail's place is worked
out from its slot, easing, station push and linked ends. After this, every stored piece is one rail with its own line on
the ground; a double or quad is 2 or 4 pieces sharing a group tag for drawing and selecting. About **50 landings
(40-65)**, roughly **1-2 weeks of real time** with three agents. Track work is frozen throughout, every save converts
once on load, and the "which piece?" bugs end for good.

## What it touches (master, crude function-level grep)
- sim/src/track: 169k lines (71.5k tests), 4,040 functions plus 2,748 test functions. About 930 functions (109 files)
  read a piece's track list (149), a slot or key, the bundle tag (29), or a stored "piece + key" reference (416: line
  paths, platforms, waypoints, pushes, easings). Roughly 250-400 need real rewriting: route, crossovers, rebuild,
  spread, stations, links, flyover, oneway, compile, lateral, drawn, ways, bundle_ways, save. The sim already runs on one
  derived edge per rail (`TrackId`), so train running, capacity and timing barely change. WASM: 35 of 695 exported
  functions take a slot or key. App: 45 files read a piece's track count, about 119 mention slots or drawn rails (worst:
  trackStrokes, lineBands, strokeSlots, ribbonSlots, trackPick). Tests: about 590 touch it, 300-450 change or go.

## Landings (90 minutes each)
1. Stable rail ids, T-5522 option 2 (not built: `TrackRec` has no rail id), else splits still rename references: 2.
2. New stored model, save level and converter, compile reading it, a piece-shaped view kept for old readers: 5-7, serial.
3. Readers moved off that view, three at a time: geometry 4-6; ways and connections 3-5; stations and platforms (T-5481
   folded in) 5-7; drawing and editing tools 12-18; line paths and waypoints 3-4; app drawing, picking, ribbons 6-10.
4. Delete the piece view, old tests and checks: 4-6.
Time: three agents land about one an hour (2.5 h each, half with a second review); the serial start is about a day. So
about 3 days nonstop at best, but route.rs, crossovers.rs and rebuild.rs are shared (closer to two agents) and her
playtests come on top: 1-2 weeks, then a tail of fixes. The last rework this size (T-3444) ran 11-16 to 11-29.

**Players see** no new track features or fixes during it (the game looks the same if built on master behind the piece view).
After: each rail picked, deleted, reshaped and joined on its own; two doubles side by side at a node behave like any four
rails; stations on any adjacent rails; a crossover is two rails meeting at a node. Old saves load a bit slower once.

## Drawbacks
- **Every save converts.** Pushes, easings and linked ramps get baked into each rail's line; a rounding slip or wrong
  pairing breaks a line on load. Needs round trips on NYC, Tallinn and her Asia save and a kept original (as T-3953).
- **Memory and edit speed.** A quad stores 4 pieces, about 4x the nodes and curve points (2x on a double). The per-rail
  graph doesn't grow, but snapping, picking, undo copies and the save's track part grow 2-4x on multi-track, and a curve
  drag re-fits every rail of the group. The track share of an edit's wait grows, not trip calculation (1 edit_bench).
- **Drawing.** Rails cost the same, but the zoomed-out single stroke for a double and the line ribbons need a group
  centre line worked out from the rails: new derived state, which her 12-07 simplicity rule warns about.
- **Stations.** A station names the rails it covers; a platform sits between two named rails or beside one; island and
  side layouts move the rails. Open: keep the push as a layer, or bake it in and store how to undo it on delete. Add a
  track, one radius for both rails and dragging a double, free today, become group operations to build.
- **Freezes** all track editing, geometry, station, save code and app track tools: about 34 open tasks (three track
  lines); T-5881 lands first or folds in. Demand, world data, buses, UI carry on.

## What it rules out that breaks today
- "Which piece?" at a node with two doubles side by side (her 12-10 reports 4 and 5, T-6068).
- A crossover or station on 2 tracks of a quad cutting all 4, rewriting lines on tracks it never touched (T-5522).
- A rail's place summed from layers that disagree (T-5881): slot, spacing, linked ramp and end easings go away.
- Way and partner guessing across bundles (bundle_ways, `set`, T-4826's default), the `Bundle` tag, keys renumbered on joins.
