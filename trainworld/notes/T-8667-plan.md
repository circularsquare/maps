# T-8667: the lines program and the trains program take less time to prepare

Plan, 2027-01-01. [M] = measured today, [R] = read in the code, [G] = guess. Scripts and results: `artifacts/trainworld/scratch/t8667/`.
**Do both parts or neither.** The programs are prepared side by side, so the wait is the longest one's: with lines alone shortened, the trains program still holds the map back.

## Why it is slow
Direct3D's compiler copies every function in at each call and works through every path to an early `return`. Each program alone, empty profile, AMD card, busy computer, middle of three runs, two for OpenGL and Vulkan [M]:

| Lines program (`parts.json`) | s | | Same, left out | s |
|---|---:|---|---|---:|
| as it is, first and last in each run | 3.2, 3.1 | | **the 15 early `return`s go on instead** | **2.1** |
| its fragment half with a plain vertex half | 0.3 | | `strokeEnd` worked out as a plain copy | 2.3 |
| its vertex half with a plain fragment half | 3.2 | | **`unpickedAt` (called from 4 places)** | **2.3** |
| `levelRgb`, `speedRgb`, `profitRgb` plain | 2.8 | | `placeAt` (2 calls) | 2.4 |
| the selected lines loop | 2.9 | | 4 of the 6 `strokeEnd` calls | 2.5 |

- All of it is the vertex half. Its length hardly matters: without the returns the translated code is 1% shorter and a third faster to compile. ANGLE's own translation was under 0.1 s (T-8581). Varyings and precision were not tried one by one: the plain vertex half writes the same varyings and takes 0.3 s with the whole fragment half.
- **It is Windows' compiler.** Same card, same text, first run: OpenGL 1.0 s, Vulkan 0.05 s, Direct3D 3.5 s.
- The trains program alone takes as long (3.8 s). `trainRowAt` has five calls of `lineAt` and two of `wayAt`, each in a path with its own `return`.

## What changes
**1. Lines, `STROKE_VS` `main()`** (`pickExits` in `cand.mjs` is the whole change as text edits):
- `unpickedAt` is called from one place. The two branches under `if (partSel)` each work out their two points, a loop of two asks about them, and the branches then use the two answers as now.
- `bool off = false;` at the top. Each of the 15 `{ gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }` becomes `off = true;`. `if (off) { ... return; }` stands in two places, before `bpLine =` and before `StrokeEnd e0 =`, so a stroke not drawn still skips the costly part. The last line of `main` puts a stroke found `off` later outside the picture.

**2. Trains, `trainRowAt` in `TRAIN_ROW_GLSL`** (`ends1` in `trains.mjs`; `node trains.mjs show` prints the function): the three searches stay as they are, but note which way was found (`way`, `atEnd`, `win`, `cnt`) instead of returning. The end of the function calls `lineAt` once and `wayAt` once. Where trains stand is not worked out differently. The TypeScript twin stays.

Tried and left out: one pair of calls for the other lanes' widths and one search loop in `unpickedAt` (2.0 s against 2.2, and the cut of a partly picked piece then differs in the fifth decimal); `placeAt` in a loop (nothing); one search for all ways in `trainRowAt` (1.9 s against 2.2, a rewrite of the search). Splitting the program in two was not needed.

## What it saves
| Prepared [M] | today | with the change | |
|---|---:|---:|---|
| lines alone (`cand1`, `onD3D`) | 3.2, 4.0 s | 2.2, 2.4 s | 30-40% |
| trains alone (`trains`, `onD3D`) | 3.8, 4.1 s | 2.2, 2.5 s | 40% |
| all 20 begun together, lines only changed (`both2`) | 4.9 s | 4.5 s | 8%, within the noise |
| all 20, trains only changed | 4.9 s | 3.8 s | 22% |
| **all 20, both changed** | **4.9 s** | **3.2 s** | **35%, 1.7 s** |

The six runs of today's and both changed: 6.2, 4.9, 4.7 and 3.2, 4.5, 2.8 s. The computer was full, so take a third as the size, not 35%.

**Per frame** [M, typical save, the card's vertex work of each of the 20 line draws at zoom 9.5, 12, 14 and 16]: every draw got cheaper, 4 to 12%, for example 0.216 to 0.193 ms. Trains, 126 in view: 0.051 to 0.030 ms a draw, about 40% less (14 in view: 25% less), which gives back what T-8581's first part added.

**Not known from here**: NVIDIA and Intel cards. The slow part is Windows' compiler on the processor, the same for every card (Windows' software renderer took about as long, T-8581), so the share should carry over and a slower processor waits longer [G]; the card maker's own step after it is not measured. Firefox on Windows uses the same compiler [G: same share, a shorter freeze]. Macs, iPhones and Android don't use it; OpenGL here gained 0.2 s of 1.0 in one run, so expect little there.

## Risks
- The text looks redundant and someone puts a `return` or a second call back. `docs/code-map.md` gets one line beside the rule on calls: a shader's `main` has few early returns, for the same reason.
- `off` strokes run on to the next exit, so what they read must be safe: a texture read out of range gives 0 in WebGL2, and nothing of theirs is drawn [R].

## Proof
1. **Drawn exactly as today.** `same.mjs`, in the real game on a real save: every line draw of a frame run by both programs on the same buffers, textures and settings, each number handed on and each pixel compared. Done on my copy, typical save, zoom 9.5, 12, 14 and 16, 18 settings each (as it is, each paint, a level hidden, Traffic widths, high speed, tram, monorail, maglev and cable looks, track pairs with crossovers, pieces picked in part three ways): **360 comparisons, 4.7 million corners, 12 million pixels, none different** [M]. Builder: again on the built text, typical save. The big save too: mine drew no lines within 5 minutes of loading with one worker, so give it two and the view of a city.
2. Trains the same way, `same-trains.mjs`, done on my copy, typical save, four zooms, 21 settings each (the clock moved, a level hidden, a train chosen, each kind of vehicle, cars apart): **84 comparisons, 90,000 corners, 2,448 of them on a platform's own way or a walk past the end, 557,000 pixels, none different** [M]. Builder: again on the built text. Its first view takes up to 15 minutes to begin, so start it early.
3. Time: `time.mjs` with `both2.mjs`, three rounds. Passes at a quarter less for all 20 together.
4. Typecheck and `strokeWidth`, `networkEval`, `curvedTerminus`, `bandConstants`. Two of them turn the shader's text into JavaScript, and only that setup changes: `strokeWidth.test.ts` declares `off`; `networkEval.test.ts` reads the new last lines of `trainRowAt`. No expected result changes [R, not run].
5. `node checks/shader-varyings.mjs`, and one screenshot of a picked piece of track.

No player text. Changelog: one item if it goes out apart from T-8581's second part, else that item covers it.

## Production files
- `trainworld/app/src/map/strokeShaders.ts`
- `trainworld/app/src/map/terminalBays.ts`

## From the check (wins over the text above)
The side-by-side comparison also covers the states the trial left out (`T-8667-check.md`, point 3): the Profit and Reach paints, ghosts, a
hidden mode, blueprint parts and roads, both full passes, lines drawn ahead, and the busway and rubber tire looks; once with the depth test
on; and the big save, run when the computer has room for it.
