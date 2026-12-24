# T-7650 plan: the kept picture of track and lines is checked when it is made

By reading, 2026-12-24, with the check's fixes (T-7650-check.md) and the orchestrator's decisions in. Nothing was run. Code read in r051 (f6be01da7, live). `strokeCache.ts`, `rendererDraw.ts`, `renderer.ts`, `gl.ts`,
`rendererStrokes.ts`, `strokePost.ts` and `linePlaces.ts` are the same on master, so line numbers hold for both.

**The cause of neither report is proven.** Landing 1 closes one hole that fits what the players saw. Landing 2 makes the next report settle it.
The hole fits both players badly on memory: both have 16 GB; one has a 69 MB picture, the other 4 lines.

## Rule

**The map draws track and lines from a kept picture only if the graphics card made that picture whole. If not, it keeps one without
antialiasing, and if that fails too it draws straight onto the map.**

One owner: `StrokeCache` (`map/strokeCache.ts`) makes the buffers, checks them, and answers whether there is a picture to use. The two ways
down exist already: a picture without antialiasing is what screens with a pixel ratio of 3 get, and drawing straight is what a view larger
than the card's limit gets (`cacheMax`, T-3192). No new way of drawing, no setting, no number.

Simplest model considered: no kept picture at all, always draw straight. Rejected: every frame would draw the whole network again while
trains move, which is what T-1638 removed.

## The three claims, checked

| Claim | Verdict | Evidence |
|---|---|---|
| 1a. The buffers are never checked | Right | `strokeCache.ts` 65-105; no `getError` anywhere in the app |
| 1b. A failure hides track and lines with no error | Right for the antialiased buffers (the largest). If the picture's own texture failed, an incomplete texture reads as opaque black, so the map would go black instead | `strokeCache.ts` 81-96, 143-152; the black is from the WebGL rules, not seen |
| 1c. About 330 MB on a sharp screen | The sum is right (56 bytes a pixel), the example is wrong. Reports give the canvas in real pixels already, so 1603x926 is 83 MB, not 332 | `graphicsInfo.ts` 56-58. The reports with a size need 32 to 83 MB |
| 1d. The complex map's picture is never freed | Right, too small to matter: 4 MB, or 16 on a sharp screen | `overlay.ts` 194-197 |
| 2a. Every platform, direction or route edit starts a layout worker for every line | Nearly: only when some line's drawn rows changed, once per state, ending one still running | `clockMain.ts` 482, 506; `linePlaces.ts` 76-116 |
| 2b. The stroke buffers are then rebuilt whole | Wrong as "then". An edit normally writes its own segments. Whole only when the table of places is full (room for an eighth more), so once in many edits on a big network, often on a tiny one | `strokePost.ts` 189-207; `renderer.ts` 775-789 |
| 2c. Old and new alive at once | Right, small: about 20 MB for New York's lines (148,000 points, 102 bytes each, a quarter spare) plus 4 to 8 MB of places, beside a graphics process of about 500 MB | `rendererStrokes.ts` 283, 320-322; T-7362.md |
| 3a. `restore()` compiles without checking the context | Wrong: `compile` asks first and again on a failure. What is left is a gap where the card is gone and the browser hasn't said so yet; that gives the empty "shader: " message | `gl.ts` 10-24 (`compile`) |
| 3b. That loses the lines for good | Only if the context stays alive. If it is really lost, the next restore starts from the top | `renderer.ts` 1322-1367 |
| 3c. Some state isn't cleared | Right, minor: `gathers` only holds memory; what is drawn ahead of an edit keeps dead buffers until the next edit | `renderer.ts` 385, 1092, 1117 |

**Where the notes disagree, and which is right**
- T-7628.md says shaders are compiled at page start only. The new reading is right: some are compiled at first use, and all again on a restore.
- T-7628.md says an edit never uploads the lines whole. Wrong when the table is full; T-7628-platforms.md is wrong that it is usual.
- T-7628-platforms.md calls the fading of unselected lines ruled out. It is only for the second player, whose track went too. For the
  first it stands as T-7650.md has it.
- T-7628-platforms.md gives the unchecked buffers 60% for T-7650. Too high: see the memory figures above. I'd say 15% (a judgement).
- T-3430.md is the one known case of this look. There the driver reported **no** failure, so this check would not have caught it. It
  also rules out the obvious saving: two layers sharing one antialiased buffer is what made lines vanish on that Chromebook.
- Claim 2 doesn't explain the losses on the menu or with 4 lines, and the graphics process measured the same with and without the new line drawing (T-7362.md).

## Is the kept picture worth its memory?

Yes. No cap by size: it would change the look on large sharp screens, and no reported canvas is large.
Left out: making the second layer (track through station boxes) only from zoom 14. It saves about a third of the memory below that zoom, but
can stall the first frame that crosses 14, and nothing says memory hit these players.

## Landing 1: the guard

### 1. The picture's owner checks it when made
`strokeCache.ts`, `gl.ts`, `rendererDraw.ts`
- New `fits(w, h): boolean`, whether there is a picture to use at this size:
  - an empty size (`w <= 0` or `h <= 0`) answers false at once and records nothing;
  - the same size as last asked: the last answer, a failure included, so a size that failed isn't tried every frame;
  - else `allocate` with the canvas's samples, then once more with 0. No second try where the canvas has no antialiasing (samples 0 or 1);
  - both failed: the buffers are freed and the answer is false until the size changes or the context is new.
- **The size asked for and its answer are kept apart from the size made** (`w`, `h`, which freeing sets to 0). A failed try frees the buffers but keeps
  what was asked. The public `free()` also forgets what was asked and the key, so the next `fits` makes them again.
- A try has worked when every framebuffer is complete and WebGL has no new error. Errors are drained before and after by one helper in `gl.ts`: `getError` gives
  one at a time, so it loops until there is none or the context is lost, 8 times at most.
- `begin`, `end` and `rb` go by the samples the buffers were made with, not the canvas's: without antialiasing `end` must not copy a buffer onto itself.
- `allocate` empties the key, so the picture is drawn again. `stale` no longer allocates.
- `rendererDraw.ts` 97 and 104: `cache` is the kept one only where `fits(vp[0], vp[1])`, asked before the key is put together. The rest handles `cache` being null
  already (111, 121, 451, 991).

### 2. A half-drawn picture isn't kept
`rendererDraw.ts` `drawFrame`, `overlay.ts` `drawSnapshot`. Today the key is stored before the drawing, so an error leaves an empty picture until the camera moves.
- The passes after `frameSetup` go in a `try`. On an error: `cache.clear()` (exists, unused) and the canvas's framebuffer bound again, or the next frame
  would clear the picture's buffer, not the canvas. Then the error goes on as today.
- In every case (`finally`): `rnd.quiet = false` and `rnd.timer.end()`, which move there from the function's end.
- `drawSnapshot` turns the scissor off in a `finally` too, or an error there leaves the whole map clipped to the small picture's corner.
- Neither player's report has a page error, so this is not their cause.

### 3. The complex map's picture is freed when it closes
`overlay.ts` `setSnapshot(null)` calls `snapCache?.free()`: 4 to 16 MB. Opening it again makes the buffers again; the shader stays.

### What a player sees

Nothing when nothing fails, in look or speed: the same buffers and draws, with one check each time the window's size changes or the complex map opens.
Where the card can't make the picture, track and lines stay, with rougher edges; on the last step down the map may be slower with a big network.
No new text, no changelog item (no player's bug is shown to be fixed).

Rule in a sentence: "Track and lines are always drawn, plainer if your graphics card is short of memory." Exceptions: none.

### Edit time, derived state, goals

- Edit time: untouched. No scan, nothing per edit.
- Derived state: none that follows edits. `StrokeCache` remembers its own last asked size and answer.
- Goals: none served, none further away.

### Proof and budget

Budget row: App logic: `npm run check --prefix trainworld/app` and **one game run in all**, on the tree's own build, no benchmarks and no unit test. No before
picture from r051, unless it comes free. `node trainworld/checks/play.mjs start new-york --port <yours> --size 1400x900`, two lines laid, a complex station built, then
one script with `do --file`, kept in the builder's own `artifacts/trainworld/scratch/<tree>/`. `window.tw.overlay.gl` is the context and
`window.tw.renderer.mainCache` the picture. A changed window size makes the buffers again. In this order, in the same game:

| Step | How | Expected |
|---|---|---|
| Nothing forced | read the picture; trains moving, camera still for 60 frames | the canvas's samples; `redraws` doesn't rise |
| Antialiased buffers not made | `gl.renderbufferStorageMultisample` does nothing, resize. The framebuffer is really incomplete, no answer is faked | track and lines there, samples 0. The one screenshot |
| No buffers at all | `gl.renderbufferStorage` does nothing too, resize | track and lines there, no picture; at zoom 15 track shows through the boxes; over 60 frames no buffer is made again |
| It can be made again | functions back, resize | the canvas's samples again |
| Memory error with complete buffers | `gl.getError` answers 1285 once, after the first try | samples 0 |
| Error while drawing | `gl.blitFramebuffer` throws once | the next frame shows track and lines, the camera still |
| Complex map closed and opened | open the station's panel, close it, open it | its picture has no buffers while closed; it is drawn again |

T-3430's fault (the driver says all is well and the picture is empty) isn't caught by this; landing 2's report entry would show it.

### Hotfix from tw/r051

Landing 1 as a whole, about 60 lines in four files, if a hotfix goes out anyway. It is a guard, not a proven fix, so no reason for one. The first three files are
the same on r051 and master; `overlay.ts` differs by 6 lines elsewhere. `linePlace.ts`'s one-word undo of the new line drawing (T-7362.md) stays the
fallback if reports point there. Nothing does now.

## Production files
trainworld/app/src/map/strokeCache.ts
trainworld/app/src/map/gl.ts
trainworld/app/src/map/rendererDraw.ts
trainworld/app/src/map/overlay.ts
trainworld/docs/architecture.md

`architecture.md`: "The stroke cache" gets the rule.

## Landing 2: what a report says about the map (after T-7632, together with T-7649)

Not part of landing 1. It ships only once T-7632's privacy text is live.

**A `map` entry beside `graphics`,** made only when a report is sent: `Overlay.report()`, reached through `live.overlay?.report()`, left out where
there is no map (the start menu, the failure screen). Not in `stateReport`, which the freeze trace also calls. The server takes any key.

`view line, zoom 12.4, one line selected, faded; hidden: 0 lines, 0 levels, 0 kinds; ahead hides 0; strokes 5210; picture 4x, coloured pixels 93049; WebGL errors none`

| The report says | Then it is |
|---|---|
| selected and faded, or another view | T-7650.md causes 1 and 2 |
| hidden or "ahead hides" above 0 | hidden by a setting, or by an edit that never let go |
| strokes 0 with lines in view | our culling: nothing was asked to be drawn |
| strokes above 0, coloured pixels 0 | the card lost it: a driver fault like T-3430, or memory if 1285 is among the errors |
| "picture 0x" or "no picture" | landing 1's failure really happens to players |
| coloured pixels above 0, the player sees none | copying the picture onto the map, or the browser |

- Coloured pixels are read back from the picture in strips, once. They are only reported, never used to decide: some privacy browsers alter or
  refuse such reads. The lines must still be gone when the player sends.
- The error helper of landing 1 starts to remember every code it drained, since reading an error clears it.
- **Privacy:** no place, name or id; zoom is a number without a position. Draft F's "what the game was doing" covers it; "what the map was showing" would be plainer.

**Two facts on T-7649's line about a loss:** `network changed 2 s before, lines laid out whole 40 s before`, from times kept in `setNetwork`
and `slotted`. Many losses within seconds of a change point at claim 2; none within a minute of one speaks against it. No code for claim 2 until
then: putting the layout off while trips calculate would show lines out of their bundles.

**After a loss** (claim 3; it fits here because it makes the report's error honest):
- `gl.ts` `compile`: a failure with an empty log counts as a lost context (`GL_LOST`), for shader and link. A real compile error has a log.
- `renderer.ts` `restore`: `gathers` cleared, `aheadRes` emptied, and `buildAhead()` after the network is set.

## What stays a guess

- What made the lines vanish for either player. The 4-line game speaks against memory.
- That a browser reports a failed buffer at all; some lose the whole context instead, and then this check never fires.
- What a layout worker holds while it runs: not measured.
