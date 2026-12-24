# T-7650 plan: the kept picture of track and lines is checked when it is made, and a report says what the map drew

By reading, 2026-12-24. Nothing was run. Code read in r051 (f6be01da7, live). `strokeCache.ts`, `rendererDraw.ts`, `renderer.ts`, `gl.ts`,
`rendererStrokes.ts`, `strokePost.ts` and `linePlaces.ts` are the same on master, so line numbers hold for both.

**The cause of neither report is proven.** This closes one hole that fits what the players saw, and makes the next report settle it.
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

Yes. No cap by size: it would change the look on large sharp screens, and no reported canvas is large. One saving costs nothing: the second
layer (track through station boxes) is used only from zoom 14, but both are made at once. Made when first needed, the picture takes 36
bytes a pixel until then, not 56: 83 MB becomes 53 at 1603x926.

## Two tasks

**T-7650 (this plan):** steps 1 to 4. **T-7649 (exists, waits for T-7632):** step 5, two facts more on its line about a loss. No code for
claim 2 until such a line points at it: putting the layout off while trips calculate would show lines out of their bundles.

### Step 1. The picture is checked (hotfix)
`strokeCache.ts`, `rendererDraw.ts`
- New `fits(w, h, layers): boolean`: same size and no more layers than made: the last answer, a failure included, so a size that failed isn't
  tried again each frame. Else `allocate(w, h, layers, samples)` with the canvas's samples, then with 0. After each: every framebuffer
  complete and no new WebGL error. Both fail: free everything, answer false. A new size or a new context tries again.
- `allocate` empties the key, so the picture is drawn again. `stale` no longer allocates. The constructor's `layers` goes.
- `begin` and `end` use the samples the buffers were made with, not the canvas's.
- `rendererDraw.ts` 97 and 104: `cache` is the kept one only where `fits(vp[0], vp[1], through ? 2 : 1)`. Everything after reads `cache` being null already
  (111, 121, 451, 991).
- Errors are read through one helper in `gl.ts` that remembers every code seen, since reading an error clears it (step 4 prints them).
  Before making buffers it is called once, so an older error isn't taken for theirs.

### Step 2. A half-drawn picture isn't kept
`rendererDraw.ts` `drawFrame`: if a pass throws, `cache.clear()` (exists, unused), then throw on. Today the key is stored before
the drawing, so an error leaves an empty picture until the camera moves. Neither player's report has a page error, so this is not their cause.

### Step 3. Coming back after a loss
- `gl.ts` `compile`: a failure with an empty log counts as a lost context (`GL_LOST`), for shader and link. A real compile error has a log.
- `renderer.ts` `restore`: `gathers` cleared, `aheadRes` emptied, and `buildAhead()` after the network is set.
- `overlay.ts` `setSnapshot(null)` frees the complex map's picture (`StrokeCache.free` becomes public).

### Step 4. What the map drew, in the feedback report
A new `map` entry beside `graphics`, made only when a report is sent (`Overlay.report()`, read by `FeedbackPanel.tsx` `reportContext`).
Not in `stateReport`, which the freeze trace also calls. The server takes any key.

`view line, zoom 12.4, one line selected, faded; hidden: 0 lines, 0 levels, 0 kinds; ahead hides 0; strokes 5210; picture 4x 2 layers, coloured pixels 93049; WebGL errors none`

| The report says | Then it is |
|---|---|
| selected and faded, or another view | T-7650.md causes 1 and 2 |
| hidden or "ahead hides" above 0 | hidden by a setting, or by an edit that never let go |
| strokes 0 with lines in view | our culling: nothing was asked to be drawn |
| strokes above 0, coloured pixels 0 | the card lost it: a driver fault like T-3430, or memory if 1285 is among the errors |
| "picture 0x" or "no picture" | step 1's failure really happens to players |
| coloured pixels above 0, the player sees none | copying the picture onto the map, or the browser |

Coloured pixels are read back from the picture in strips, once. They are only reported, never used to decide: some privacy browsers alter or
refuse such reads. The lines must still be gone when the player sends.

**Privacy:** no place, name or id; zoom is a number without a position. Like T-7649's line it ships only once T-7632's text is live. Draft F's "what
the game was doing" covers it; add "what the map was showing" to be plain.

### Step 5. In T-7649, on its line about a loss
Add `network changed 2 s before, lines laid out whole 40 s before; picture 4x 83 MB`. From two times kept in `setNetwork` and `slotted`.
Many losses within seconds of a change point at claim 2; none within a minute of one speaks against it.

## Hotfix from tw/r051

| Part | Lines changed | Safe because |
|---|---|---|
| Step 1 | `strokeCache.ts` 24-58, 65-105, 107, 120-140 (about 35); `rendererDraw.ts` 97, 104; `gl.ts` one helper (about 8) | Where nothing fails: the same buffers, the same draws, one check per change of window size and one when station boxes first show |

- It is a guard, not a proven fix: worth taking if a hotfix goes out anyway, no reason for one.
- Step 4 would tell us more than step 1. It joins the hotfix if T-7632's text is live by then.
- Steps 2, 3 and 5 wait for the next update.
- `T-7362`'s undo (`linePlace.ts`, one word) stays the fallback if reports point at the new line drawing. Nothing points at it now.

## What a player sees

Nothing when nothing fails, in look or speed. Where the card can't make the picture: track and lines stay, with rougher edges; on the last step
down the map may be slower with a big network. No new text, no changelog item (no player's bug is shown to be fixed).

Rule in a sentence: "Track and lines are always drawn, plainer if your graphics card is short of memory." Exceptions: none.

## Edit time, derived state, goals

- Edit time: untouched. No scan, nothing per edit.
- Derived state: none new. `fits` remembers the size it was asked for, as `stale` does now.
- Goals: none served, none further away.

## Forcing each failure (no weak card needed)

All in one game: `node trainworld/checks/play.mjs start new-york --port <yours> --size 1400x900`, then `do --file`, scripts in
`artifacts/trainworld/scratch/t7650plan/`. `window.tw.overlay.gl` is the context, `window.tw.renderer.mainCache` the picture. A changed window
size makes the buffers again. Lay two lines first.

| Failure | How | Expected |
|---|---|---|
| Antialiased buffers not made | replace `gl.renderbufferStorageMultisample` with a function that does nothing, resize. The framebuffer is then really incomplete, no answer is faked | r051: stations stay, track and lines gone (the before picture). After: lines there, picture 0x |
| No buffers at all | the same for `renderbufferStorage` too | lines there, no picture; zoom 15: track shows through the boxes |
| Memory error with "complete" buffers | `gl.getError` returns 1285 once after the first allocation | picture 0x |
| A picture that fails, then can be made | put the functions back, resize | picture 4x again |
| Error while drawing | make `gl.blitFramebuffer` throw once | r051: lines gone until the camera moves. After: back on the next frame |
| Loss and return | `WEBGL_lose_context` `loseContext()`, then `restoreContext()` | track, lines and an edit's preview are back |
| Loss in the middle of coming back | during the restore, one `getShaderParameter` answers false and `getShaderInfoLog` answers "", then lose the context for real and restore | the page error says the context was lost, never an empty "shader: "; the map is back after the second restore |

T-3430's fault (the driver says all is well and the picture is empty) can't be forced this way; `--use-angle=swiftshader` showed it once. Step 4 is
what would show it.

## Proof and budget

Budget row: App logic: typecheck and one game run, no benchmarks. `npm run check --prefix trainworld/app`, then the table above in one game with
two pictures (antialiased buffers refused, before and after). With nothing forced: `mainCache.redraws` over the same 20 camera moves equals
master's, and the picture at zoom 12 and 15 is the same pixel for pixel. No unit test: the browser's own refusal is what is being tested.
Live: the share of reports with "picture 0x" or "no picture".

## Production files
trainworld/app/src/map/strokeCache.ts
trainworld/app/src/map/rendererDraw.ts
trainworld/app/src/map/gl.ts
trainworld/app/src/map/renderer.ts
trainworld/app/src/map/overlay.ts
trainworld/app/src/ui/FeedbackPanel.tsx
trainworld/docs/architecture.md
trainworld/docs/ui-panels.md

Hotfix: the first three only. Docs: `architecture.md` "The stroke cache" gets the rule and when the second layer is made; `ui-panels.md` 699 gets the
`map` entry. T-7649's own files are in its patch, plus `renderer.ts` and `rendererStrokes.ts` for the two times.

## What stays a guess

- What made the lines vanish for either player. The 4-line game speaks against memory.
- That a browser reports a failed buffer at all; some lose the whole context instead, and then this check never fires.
- What a layout worker holds while it runs: not measured.
