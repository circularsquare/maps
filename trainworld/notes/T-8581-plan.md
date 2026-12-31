# T-8581: the first visit no longer freezes before the menu

Plan, 2026-12-31. [M] = measured today, [R] = read in the code, [G] = guess. Scripts, sources and results: `artifacts/trainworld/scratch/t8581/`.

**Today's master is slower than the live game, and part 1 makes it faster than the live game.** First start with an empty browser profile, seconds to the start menu [M]:

| | Live (12-25 build) | Master, 12-31 | Master with part 1 |
|---|---:|---:|---:|
| In turn, computer fairly quiet, round 1 | 11.1 | 17.3 | 8.6 |
| Round 2 | 9.8 | 12.9 | 7.2 |
| Computer busy, not side by side | 17-27 (`T-8512-BC.md`) | 22-28 (3 runs) | 9.4-10.2 (3 runs) |
| Trains program alone, in the two quiet rounds | 5.8, 4.0 | 11.6, 7.6 | 2.7, 2.0 |

The seconds depend a lot on what else the computer does, so compare along a row. In the quiet rounds part 1 takes 44 to 50% off master's wait.

## Cause

1. Chrome on Windows hands each drawing program to Windows' own shader compiler (through ANGLE, D3D11). It copies a function in at every place it is called, and its time grows far faster than the length.
2. The trains program works out three points of each car (middle, back, front) by three calls of `trainRowAt` and three of `laneAt`. `trainRowAt` holds three searches with a way out in the middle, two `wayAt` and five `lineAt`; it has grown since 12-25: the trains program takes about twice as long as the live one.
3. It is not the graphics card: on Windows' software renderer the same programs take about as long (trains 23.0 s, 1.9 s with parts 1 and 3, on the busy computer) [M]. So NVIDIA and Intel players on Windows should wait too [G]. How long depends on their processor [G].

What each cut leaves of the trains' 27 s [M, busy computer, one run each]: only the middle worked out 4.8; `trainRowAt` without ways and walks 5.0; `trainRowAt` as a plain `lineAt` 2.6; no places 8.8; no bends 15.8.
Strokes, 2.9 s: no single cause. Four calls of `unpickedAt` 0.9, six of `strokeEnd` 0.9, two of `placeAt` 0.6, colours 0.4.

## The rule

**In a shader, a function with a search or many texture reads is called from one place. Needed for several points, it is called in a loop over them.**

## Part 1, tonight, for 0.6: the three points in one loop

`TRAIN_VS` `main()`: `h` is worked out first, then `for (int k = 0; k < 3; k++)` calls `trainRowAt` and `laneAt` once each, at `carD` with 0, `-h` or `h` added, and an if per `k` puts the results in the variables the rest of `main` already uses
(`p`, `back`, `front`, `Rc`, `dc`, `lb`, `lbb`, `lbf`, `pl`, `plb`, `plf`). Not arrays. Nothing else in the shader changes, and the fragment shader stays.
The edit is written and tried: `node artifacts/trainworld/scratch/t8581/edit1.mjs <tree>/trainworld/app/src` makes it, test included; it stops if master's text has moved.

Why this and no more: it takes about three quarters or more of the trains' time away, and touches neither where a train is placed (`terminalBays.ts`, `trainEval.ts`, and their twins on the CPU) nor how programs are started.

**Proof that it draws the same** [M], `same.mjs`, in the real game on today's build. Each time the game draws its trains, both programs run on the same buffers, textures and settings:

| Save | Comparisons | Corners of cars | on ways of their own | Numbers unlike | Pixels painted | Pixels unlike |
|---|---:|---:|---:|---:|---:|---:|
| Typical (`same-typ.log`) | 84 | 52,762 | 842 | 0 | 337,951 | 0 |
| Big (`same-big.log`) | 42 | 17,092 | 2,984 | 0 | 103,092 | 0 |

Every number the shader hands on is the same to the last bit. The kinds of vehicle were forced onto the save's trains, and a cabin's way round the end was forced too: no save with a real cable line was tried. On the big save no train was in view at zooms 14 and 16.
One graphics card (AMD), Chrome. The first train drawn on the map after loading a save doesn't wait again (10 to 13 ms); that was seen for whole trains, not for trains split into cars.

**Expected results that change** (needs the orchestrator's yes): `curvedTerminus.test.ts`, the last block. Old: `TRAIN_VS` contains three `trainRowAt(...)` calls, spelled out. New: it holds the one line that adds 0, `-h` or `h`, and calls `trainRowAt` and `laneAt` exactly once each.
The same thing is tested (a car's middle and both ends come from `trainRowAt`), and a second copy, which would bring the wait back, now fails. On my copy: `curvedTerminus` 63 checks passed, `networkEval` ok.

**What stays true** [R]: `gl.ts` isn't touched, so a real compile error, a lost context, `compileOptional` and the order at start are as now. Every program is ready before the first frame. Phones get the same arithmetic with fewer copies of it; I had no phone to try.

## Part 2, after 0.6: start the slow programs together

The page asks each program for its result before the next one starts, so the browser works on one at a time. Started first and asked later, it works on several [M], all of the renderer's programs with part 1 in: one after the other 7.6 s, all started first 3.4 to 3.5 s, only the six slowest started first 3.8 s (computer busy, one run each).
No extension is needed for that. The menu would come after about 4 to 6 s [G]. The task's goal, a few seconds, needs this part, so T-8581 stays open after part 1.

- `gl.ts`: `begin(gl, vs, fs, feedback?)` makes, compiles and links and asks nothing. `startPrograms(gl, pairs)` begins each and keeps it for that context by its source. `compile` takes the one that was started, or begins it, then asks for the link.
  Only if that failed does it ask each shader, so the message is the same as now: `shader: <log>`, `link: <log>`, or `GL_LOST` for a lost context or an empty log. `compileOptional` needs no change.
- `renderer.ts` `init`: first line `startPrograms` with strokes, trains, stations, bridges, platforms and the selection's outline. The `compile` calls stay as they are (`shader-varyings.mjs` finds the programs by them).
- A program begun and never asked for can't happen: all six are asked for further down in `init`. On a restored context `init` runs again and begins them on the new one; on a lost one `startPrograms` does nothing and `compile` throws as now.

Not in 0.6: it changes how every program is started on every phone and browser, several at once, and there is no time to try it on phones before the cut.

**Not planned.** Showing the menu while programs are still being prepared: the menu's logo is drawn with the trains, strokes and stations programs, the three slowest, so there is nothing to put off. Asking later without blocking (`COMPLETION_STATUS_KHR`) would mean a first frame with layers missing.
Part 3, one search and one `lineAt` inside `trainRowAt` (trains 3.5 to 1.7 s) and loops over a stroke's two ends (2.9 to 2.0 s): with part 2 in, both together save under a second (3.4 to 2.6 s) [M], for a rewrite of where trains are placed. Leave it.

## Production files
Part 1:
- `trainworld/app/src/map/rendererShaders.ts#TRAIN_VS`
- `trainworld/app/src/map/curvedTerminus.test.ts`
- `trainworld/docs/code-map.md` (the rule above, one line, beside the shader lines)
- `trainworld/changelog/next.json`

Part 2:
- `trainworld/app/src/map/gl.ts#compile#begin#startPrograms` (the last two new)
- `trainworld/app/src/map/renderer.ts#init`

## What a player sees

Windows, first visit or first start after an update: on this computer the menu comes after 7 to 10 s; without part 1, 0.6 would take 13 to 28 s, longer than the live game. The page still stands still for that time. After part 2 about 4 to 6 s [G]. Later starts: 2 s, as now. The map looks the same.
Changelog, part 1, area as the builder finds closest, `--fix`: "on Windows the game opens faster the first time, and the first time after an update". No strings in the game.

## Tests and the game run (part 1), from the repo root

`B=artifacts/trainworld/scratch/t8581`, `T` = the tree's full path. The scripts claim their own cores, use a new profile each and open no window.
1. `npm run check --prefix trainworld/app` in the tree, and `node trainworld/checks/ts-test.mjs trainworld/app/src/map/curvedTerminus.test.ts trainworld/app/src/map/networkEval.test.ts`.
2. `node $B/bundle.mjs master` (master's shaders), `node $B/bundle.mjs part1 T` (the tree's).
3. `node $B/same.mjs builder artifacts/trainworld/perfbench/saves/player-typical.save part1` (8 to 9 minutes, so in the background; most of it is the old program being prepared): every "unlike" must be 0. It compares zooms 9.5, 12, 14 and 16, trains whole and car by car, as train, tram, bus, ferry and cabin, also chosen, with its halo, on a hidden level and at other times. Any other number: stop and report it.
4. The game run: `node $B/game.mjs after .tw-snap/trainworld/app/dist part1`. Must say `swapped 2`, 0 errors, and trains at most half of a `node $B/game.mjs before .tw-snap/trainworld/app/dist master` run right before it (2.0 to 3.1 s against 7.6 to 11.6 in mine). It puts the tree's shader into the build on 8800, so no build is needed; if that build is no longer master's, `swapped` is 0.

## Minutes

Part 1: about 20 for the builder [G], 8 to 9 of them step 3 [M], then the landing. Sonnet; everything is decided. Part 2: about 45, Sonnet with an Opus review, plus a look on one phone.

**For 0.6: part 1 only. It should be in before the cut: without it the update makes the first start slower than today.** The players' browsers have to prepare the changed programs on release day either way.

## Edit time, derived state, goals

Edit time: none, no edit code. Derived state: none. Visible: as asked. Controls: none new. Limits: none removed. Goals: none further away.
Drawing speed: placing the trains costs the card a little more, since a loop replaces the three copies: with 79 trains of 8 cars, 0.034 ms a draw instead of 0.023; with 34, 0.015 instead of 0.011 [M]. On a weak built-in card with many trains in view it is more, still small beside the rest of a frame [G].
