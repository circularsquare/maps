# T-8581 step 2: the menu comes first, the map's programs are prepared behind it

Plan, 2027-01-01, second version after `T-8581-2-check1.md`. [M] = measured today, [R] = read in the code, [G] = guess. Scripts and results: `artifacts/trainworld/scratch/t8581c/`.
**For the update after this afternoon's, not in it** (why: at the end). Parts 1 and 2 are in and stay as they are.

## Where the time goes
First start of the built game, empty profile, headless Chrome on Windows (AMD), every shared core claimed by other jobs, so slower than this morning's 6.2 to 7.6 s [M, `plain1.json`]:

| Seconds | What |
|---:|---|
| 0 - 0.77 | page and scripts downloaded and run; the logo picture and "is loading..." painted at 0.55 |
| **0.77 - 10.06** | **the page waits for the map's programs, 9.3 s (85%)**: lines 5.2, then trains 3.0 more, the 14 small ones about 1.0 |
| 10.06 - 10.95 | the map is made (MapLibre's own programs 0.05), tools, panels, saves listed, the menu with its moving logo |

WASM and the game's data are asked for only after the wait.
**Asked about without waiting** [M, three runs, the game's script held back]: all 20 programs begun together on a spare canvas, `COMPLETION_STATUS_KHR` asked every 30 ms: ready after 4.3, 4.9 and 5.4 s, no gap between two frames over 60 ms meanwhile. The game then waited 0.12 s for its own copies. Graphics memory peaked at 287 MB, against 273 MB in the normal start.

## What the menu needs
- Not the map nor the overlay [R]. The moving logo needs the programs, but the loading page's logo is already a picture of its first frame, same size and place (`pageLogo.ts`), and can stay until they are ready.
- The pick needs the finished setup. A game in the address already shows its loading card before the map is made (T-5327). A pick does the same.

## The invariant
**No `NetworkRenderer` is set up before `programsReady`; only the map's setup and the moving logo wait for it. The menu or the loading card is painted before the first program is begun. A pick of a saved game or a file is remembered the moment it is made.**

## The step
1. `gl.ts`: `programsReady(gl)`, async, over the programs begun. With `KHR_parallel_shader_compile`: ask `COMPLETION_STATUS_KHR`, and while it says no, wait 30 ms. Without: ask one program's `LINK_STATUS`, then `afterPaint`, **but no pause while the page is hidden**. A lost context ends it. It never throws: `compile` takes each program afterwards and reports errors as now.
   (The check has `afterPaint` covering hidden tabs. It uses `setTimeout(0)` there, which browsers hold to about one a second, so it would add the same 20 s.)
2. Every program `init` compiles is begun, not six, or about 1 s of waiting stays: each layer file gets a `PROGRAMS` list beside its `compile` calls, and the renderer's is its own plus theirs, lines and trains first. `shader-varyings.mjs` compares each list with its file's `compile` calls, both ways (the probe with feedback stays out).
3. `renderer.ts`: `prepareRenderer(gl)` begins the list, waits, resolves the exported `programsIn`. `init` begins programs itself only on a restored context.
4. `overlay.ts`: `overlayCanvas()` makes the overlay's real canvas (there is no spare one in the game) and context, pixel ratio from `drawnRatio()`. **The `webglcontextlost` `preventDefault` and `watchGraphics` move here from the constructor**, so a loss during the wait is noted like any other. `Overlay` takes the canvas and puts it in the map.
5. `main.ts`, one place, before `startFiles(urlChoice)` and `createMap`:
   menu up (**only if `!urlChoice && !lastDied`**, so the out of memory screen is never under it), or the loading card -> `askWorkerFiles()` -> `afterPaint` -> `prepareRenderer` -> `afterPaint` -> the rest of the setup as today.
   - Before `createMap`: the overlay, boundaries, shade and labels do `isStyleLoaded()` or else wait for an event that may be over by then, and `main.ts` waits for `load` [R].
   - Before `startFiles`: trips started earlier could answer before anyone listens. They start no later than today [R].
   - Line 282 goes (the menu adds `choosing`). Line 284's jump to the world view happens only while `choosing` is on, so not after an early pick.
6. The pick. At once: `openLighter`, the lighter reload, `startLoad` (the loading card). The rest of today's `onPick` runs at the bottom of `main.ts` from a promise of the pick, so early and late picks are one path.
   At once also `openingFrom(choice)`, so a reload after lost graphics goes on with a saved game or a file. **A New game isn't remembered** (it has no address): the reload shows the menu again and the player clicks once more. Cut on purpose (orchestrator, 01-01): graphics lost in the first seconds of a first visit are rare, and remembering it needed a stored pick, an address and a changed Try again (two faults found in the second check).
7. `showStartMenu` returns a promise, resolved when the menu is rendered or its `?next=new` pick is made.
8. `StartLogo.tsx` takes the `#page-status` svg as it mounts (before `finishPageStart` removes it), and after `programsIn` swaps its canvas in. If its setup fails the picture stays.

**The basemap behind the menu while programs compile: yes, as its own landing after this one.** It would come 4 to 5 s sooner and hardly competes: a small MapLibre program asked for in the middle of the compiling was ready within 20 ms, five times out of five [M, `beside1.json`; its other two didn't compile in my script].
But it changes how five places attach to the map (`styleUp` or `style.load`, and `main.ts`'s `load` block, which needs the overlay) on every start, for a background, and would hide which change broke a start.

**`oneWayMarks` compiled three times: true, not worth it here.** The second and third come from the browser's cache: all 21 programs but the lines' take 45 ms together then [M]. Three objects sharing one program is a tidy-up for Firefox at most.

## What a player can do before the map is ready
- New game, a saved game, a file, a shared network: the loading card at once, the game when the map is ready. Continue and shared links: the same card, its bunny moving, where today it stands still.
- **Double click on Start**: the first click takes the menu away, the second is ignored (`draft.busy`, and `done` in `showStartMenu`) [R].
- **Back**: the sheet's Back goes to the menu, as today. The browser's Back leaves the page, as today; the game adds no history steps, and after a pick there is no way back but a reload.

## What can go wrong
| Case | What happens |
|---|---|
| Graphics lost in the wait | `compile` throws `GL_LOST`, the page reloads once by itself, as today, and goes on with a saved game or a file. A New game, or no pick yet: the menu again, a half filled in sheet lost |
| A program that fails | Same message as today, over the menu (101 over 100). A decorative layer is left out |
| No extension (Firefox, by MDN's table) | Menu first, then the page stands still while each slow program is prepared, seconds at a time. Better than today, not cured |
| Phones, memory | 20 begun together instead of six; the 14 new ones are small. Not tried on a phone |
| An error of the page's own while the menu is up early | Ends the start with the failure screen. Today nobody can click then |
| Checks that click the menu | `smoke`'s first and `t2123` wait for the loaded game, so they hold [R]; the builder looks at the other seven files that name `.start-menu` |

## Production files
- `trainworld/app/src/map/gl.ts#programsReady`
- `trainworld/app/src/map/renderer.ts#init#prepareRenderer`
- `trainworld/app/src/map/overlay.ts#Overlay#overlayCanvas`
- `trainworld/app/src/map/buildingFloors.ts`
- `trainworld/app/src/map/busLayer.ts`
- `trainworld/app/src/map/gradeMarks.ts`
- `trainworld/app/src/map/oneWayMarks.ts`
- `trainworld/app/src/map/parkingLots.ts`
- `trainworld/app/src/map/transferBubbles.ts`
- `trainworld/app/src/main.ts`
- `trainworld/app/src/ui/StartMenu.tsx#showStartMenu`
- `trainworld/app/src/ui/StartLogo.tsx`
- `trainworld/checks/shader-varyings.mjs`
- `trainworld/docs/code-map.md`
- `trainworld/docs/code-tour.md`
- `trainworld/changelog/next.json`

## Proof
1. Typecheck, `shader-varyings.mjs`, `smoke.mjs`; `first.mjs plain <label> <Vite address>` on master and the tree: the menu's button before the first overlay program is begun, no gap over 0.5 s after it.
2. **A game that never starts is caught by** a script beside `first.mjs`, empty profile each time. It clicks Start in New York as soon as it shows, fails if the programs were ready by then, and passes only on a running game: world in, menu gone, no failure screen, and after play the clock and the overlay's frame count go up, within 120 s. Four runs: (a) as it is; (b) extension hidden (`getExtension` gives null); (c) the overlay's graphics lost once after the click: one reload, then the menu, and a second click starts New York; (d) the same with a saved game: one reload, then that game, no menu.
3. Once each: trains program broken (`t8581b/start.mjs` has the trick), `?new=1`, a start after an out of memory load (the failure screen on top), and (a) in Playwright's own Firefox, headless.
4. On the next built game, by the orchestrator: `first.mjs plain`. **Target: the menu can be clicked within 2 s** (about 1 s expected [G]).
5. **Anita, two minutes on an iPhone**, in a private tab (so her saves stay out of it): open the game, tap Start in New York at once: the map comes and the game opens. Then in a new private tab tap Start, switch to another app for ten seconds, come back: the game opens, no menu, no graphics message. Only a real phone shows memory, Safari's compiling and the switch away. 8800 answers only on her computer, so this needs an address a phone can reach: the orchestrator's to settle.

Player text: none new. Changelog, `--fix`: "the menu opens much sooner the first time you play, and the first time after an update".

## Builder, and what is left
Opus, about 2.5 hours with the game runs [G], then a review. Edit time, limits, goals: none touched. Left: on a first visit the map still comes after about 5 to 6 s; Firefox still stands still for a while; a cheaper lines program (half the wait) would help both.
**Not today**: it reorders the start for every browser, a fault would be a game that doesn't start, and the phone look takes more than an afternoon leaves. Today's build already starts faster than the live one (`T-8581-1-plan.md`).
