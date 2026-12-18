# T-6976 diagnosis: stutter when the map loads new ground (2026-12-18, read-only)

Her words (12-18): the lag when loading new tiles "does kinda happen a lot and is pretty disturbing". Then: "it
definitely scales with save size / amount of stuff built ... not with what's on screen. it is slow even if nothing is on
screen."

## Simplest model that makes it go away

Most of the stutter is one piece of work: **the hillshade's flat-ground mask** (`map/demFlat.ts` `flatMask`). For every
new terrain (hillshade) tile from terrain zoom 10 up, it works out on the main thread how flat each pixel's ground is,
by looking up 25 terrain-class cells around every cell under the tile. That is about 2 million lookups on a zoom-10
tile. The answer depends only on the terrain grids, so it is the same every time for a given block of ground.
**Work it out once per terrain block, when the block arrives, off the main thread, and the tile mask becomes a
1-2 ms lookup** (or move `flatMask` as it is into `workers/demFlat.worker.ts`, which already does the blur).
Either way this frame work leaves the main thread for every tile at every zoom. A player sees nothing different.

This cost does **not** depend on the save: `flatMask` reads only terrain grids, never track, stations or lines. That
was measured: the same empty-ground pan costs the same per tile on all three saves (table 2). What does grow with the
save is a smaller set of stalls (table 3). They stand out once the hillshade cost is gone.

## How it was run

- The 8800 snapshot build (`.tw-snap`, 34d2ef4fa, T-6963 included), served from my scratch folder on port 8817.
  Headless Chrome 1400x900, pinned to 4 cores, 3 demand workers (what Auto gives a 4-core machine). Basemap and
  terrain tiles were loaded from the internet as the game loads them; the 12-18 probe blocked both.
- Real mouse drags (60 steps a stroke, a 400 ms gap between strokes) and wheel zooms. The clock was running unless
  noted. Every scenario was in ground not visited before in that session.
- Each long frame (over 50 ms) was attributed by its long-animation-frame script entries (always) and by a main-thread
  CPU profile (CDP Profiler, 0.5 ms), plus a CDP trace (devtools.timeline) where noted. Frames whose profile window
  holds no samples are probe artefacts (the profiler starting) and are left out.
- Saves (copies): Leeds day 2 (12 stations, 5 lines, 551 page elements); St Petersburg day 5592 (1,122 stations,
  74 lines, 71,162 drawn track segments, 2,876 page elements); her Asia save day 633 (3,207 stations, 280 lines,
  328,455 drawn track segments, 10,231 page elements).
- Probe, analysis scripts, CPU profiles and traces: `artifacts/trainworld/scratch/d6976/` (probe.mjs, run.mjs,
  analyze.mjs, classify.mjs, loafsum.mjs, callruns.mjs; `runs/*.json`; `traces/`).

## 1. Where the long frames come from (hillshade on, the game's default)

| Scenario | Leeds | St Petersburg | Asia |
|---|---|---|---|
| Zoom 8 to 15 and back at the network | 14 long frames, 1.4 s; flatMask 13 of them | 23, 2.5 s; flatMask 21, re-anchor 1 (184 ms) | 44, 6.3 s; flatMask 38 (5.3 s), re-anchor 1 (534 ms), CJK labels 3 (269 ms), panel 1 (150 ms) |
| Pan z9, about 700 km of US ground (Asia save) | | | 62-63 frames, 7.6-10.5 s, **8-9 per 100 km**; flatMask 59-61 of them, up to 449 ms |
| Pan z10 near the network | 1.7 per 100 km (city outline, audio start) | 0 | 2.5 per 100 km: flatMask 3, panel re-render 3 (up to 200 ms) |
| Pan z11 near the network | 1.2 per 100 km | 2.2 per 100 km (GC 83 ms, 2 not attributed) | 1.3 per 100 km (audio start 200, demand publish 150, hover pick 100) |
| Pan z13 near the network | 0 | 0 | 2.7 per 100 km (panel re-render 183) |

The zoom stalls bunch up where terrain tiles are zoom 10 and 11, around map zoom 8.5 to 10.5. On Asia: "in 8-9" had 6
long frames, "in 9-10" 9, "out 11-10" 5, "out 10-9" 16, and 3 more after the zoom stopped. Two things make them worse.
First, the cost per tile: zoom-10 terrain tiles take 50-200 ms each (median 74 ms on the z9 pan), zoom 11 about 13 ms,
zoom 12 about 4 ms. Second, tiles wait up to 1.5 s for terrain grids and are then all flattened in one go
(`gridsFor`, then the timer or the clock worker's grid message), so several tiles land in one frame.
The basemap's own vector tiles cost nothing measurable: MapLibre's worker results take at most 2 ms on the main thread.

## 2. Does it scale with the save? The same empty-ground pan on each save

Empty ground in Kansas and Nebraska, nothing of any save in view, clock running, a fresh session per save.

| Same pan, per ~290 km at z10 / ~70 km at z12 | Leeds | St Petersburg | Asia |
|---|---|---|---|
| z10, hillshade on: frames over 50 ms | 4 | 4 | 9 |
| flatMask per tile (100-104 terrain tiles flattened) | 13 ms | 12 ms | 13.6 ms |
| z12, hillshade on | 0 (3.8 ms a tile) | 0 | 1 (demand publish, 150 ms) |
| z10, hillshade off | 0 | 0 | 1 (MapLibre frame, 83 ms) |
| z12, hillshade off | 0 | 0 | 0 |
| main-thread script per second while panning, z10 on / off | 188 / 96 ms | 182 / 126 ms | 245 / 183 ms |

flatMask's cost per tile is the same on all three saves at the same place (the code has no track input). The steady
script time over empty ground does grow with the save: with the hillshade off, 96 ms a second on Leeds, 126 on
St Petersburg and 183 on Asia, about 1.6 to 3 ms a frame. That is whole-world work done every frame (T-6946 measured
the train guard over every trip at 0.55-0.6 ms a frame on Asia). It is not felt at 60 frames a second here, but it
leaves less room on a slower machine. On empty
ground the extra long frames on Asia come from other sources (hover pick 47-81 ms, audio start 103-122 ms, zone outline
file parse 78 ms, panel re-renders). "Clock worker message" frames of 100-200 ms on empty ground, seen on all three
saves, turned out to be flatMask too: terrain grids arrive from the clock worker and release the tiles that were
waiting. They are gone with the hillshade off.

## 3. Long frames left with the hillshade off (hillshade turned off in Settings at runtime)

| Source (file, function) | Leeds | St Petersburg | Asia | When | Grows with |
|---|---|---|---|---|---|
| Re-anchor: whole network posted at the new anchor and rebuilt (`workers/clockClient.ts` `arrive` -> `atAnchor`/`takeState` -> `map/renderer.ts` `setNetwork`), then the GPU upload | ~0 | 184-221 ms | 473-707 ms | first zoom past 10 at a place 100+ km from the last anchor (switching cities) | whole network |
| Demand publish, the apply half after T-6963's yield (`workers/demandClientPublish.ts` `inOrder` job, the `days` batch) | 0 | 60-67 ms | 112-156 ms | when figures land: zones opened by the pan, after an edit | lines and stations |
| Lines tab re-render with the clock running, every row's tips rebuilt (`ui/LinesTab.tsx`: `clock.hour` re-renders all rows; `Git`, `Wit`, `D0e` money tip) | 0 | not seen | 150-200 ms, about once per 35 s | each game hour | lines |
| Hover pick on the first mouse move after a zoom change (`map/pick.ts`, the pick at the cursor; T-6946 cause 2) | 0 | 0 | 47-100 ms | first move after a zoom band change | track |
| Audio start (`map/audioOut.ts`, `new AudioContext`) | 62-83 ms | | 103-229 ms | once a session, first press | no |
| MapLibre local CJK label glyphs (`_drawGlyph`, `measureText`) | | | 80-134 ms | Japanese/Chinese labels first drawn | no (language) |
| Zone outline file parse (`JSON.parse` of an outline file) | | | 61-79 ms | new outline files | no |

So her "scales with what's built" is right for the rows marked as growing with the network. They come up less often
than the hillshade stalls, and on this machine they are under a fifth of a second except the re-anchor.

## T-6963 on master (her earlier ask a-2026-12-18-6)

The far-z9 case it fixed: on master the publish's unpack half (`daysOf`) is at most 19 ms a run in every scenario, and
no long frame on the far-z9 pan was a demand publish. The 12-18 probe's 177 ms frame is gone. The apply half can still
take 60-156 ms on big saves (table 3), about once per pan that opens zones. "Hold figures until the camera stops"
would move that one frame to the end of the pan. Not needed now; worth reconsidering after the hillshade fix, if that
frame is the one left.

## Fixes, ranked by stutter removed

1. **Hillshade flat mask off the main thread** (removes about 80-95% of all long-frame time measured: 5.3 of 6.3 s on
   the Asia zoom, 7.6 of 7.6 s on the z9 pan, every hillshade stall on empty ground).
   - Proper fix (store once): the flatness of each class cell (the 5x5 mean) is computed once per terrain block when
     its grid is decoded, in the worker that decodes it, and kept beside the grid. The demFlat worker samples it per
     tile (65k reads). Nothing visible changes. Size: one landing, about 1-1.5 h of one agent, plus one probe run.
   - Stopgap, minutes: raise `FLAT_MIN_Z` from 10 to 12 in `map/demFlat.ts`. This removes the 50-450 ms tiles
     (zoom 10) and the 13 ms tiles (zoom 11). What a player could see: below map zoom about 10.5, towers and raised
     roads in dense centres show as slight relief speckle in the hillshade (a pixel or two at that zoom, which the
     file's own comment says).
   - Alongside either: flatten tiles one per task when the grids arrive, never all in one task.
2. **Re-anchor cost** (184-707 ms, grows with the network; once per city switch). T-6946's options still hold: move
   the anchor at move end, not mid-zoom, and reach further (stopgap, small), or store positions in world units with no
   anchor (big). No visible change.
3. **Lines tab every game hour** (150-200 ms on 280 lines with the clock running). Build tips on hover, not per
   render, and re-render only rows whose figures changed or are on screen. Small-medium. No visible change.
4. **Demand publish apply** (60-156 ms on big saves): the camera gate from T-6963's plan, or split the subscriber half.
   Small. With the gate, figures update when the map stops (up to about 2 s later while moving).
5. Smaller, once a session or first-move: build the hover pick grid in idle slices (T-6946 cause 2), start audio on
   the first sound rather than the first press, CJK label glyphs from the glyph server instead of drawn locally (that
   changes how Japanese and Chinese place names look on the basemap).

After fix 1, a re-run of this probe would show what is left. If her own play still stutters on a big save after
that, her diagnostics download from a laggy pan (the game's freeze trace) would show what this headless run cannot:
her real window size, open panels and clock speed.

## Not explained here

- A few long frames (2 on St Petersburg's z11 pan, up to 266 ms; 1-2 on others) had the main thread idle and no
  script. In the traced Asia empty pan the GPU process's main thread did 1-5 ms in every long frame, so GPU work is
  unlikely, but no idle frame came up in that run to check directly. Not followed further.
- Runs without a trace placed CPU samples by the profiler's own clock, which can be off by tens of ms. Their sources
  in the tables come from the long-animation-frame entries, which are exact.
- Tracing with the V8 and frame categories crashed the page (out of memory in the renderer). The lighter categories
  plus the CPU profiler were used instead.
- About 85 minutes of runs, over the 45 asked for: the follow-up questions (empty ground on every save, hillshade off,
  one traced repeat) took the rest.
