# T-7650: lines that vanish on some computers, the fix

Written 2026-12-24 from master 587124151. Cause: [T-7650-diagnosis-2.md](T-7650-diagnosis-2.md). The shipped first landing is [T-7650-plan-1.md](T-7650-plan-1.md).
Not proven on a bad computer: we have none. The likeliest cause (about 75%) is that the second set of stroke buffers comes out empty there.
"Second set" below means the simplified copies (zoomed out) and the gathered buffer (the strokes near the view). "Whole buffers" are the network's own.

## The model

**Small networks are always drawn from the whole buffers. Bigger ones use the second set until it paints nothing where the whole buffers paint something. Such a view is repaired at once; after two failing views (another zoom or centre) they use the whole buffers too, until the page closes.** (Two views since the review of 12-24; the text below still says one, T-7650.md has what was built.)

- **Small** is track plus line segments of at most 10,000 together (`WHOLE_MAX`), whatever the zoom. No copies, boxes or gathered buffer are made for them.
- The whole buffers are what the reporting player sees right after loading, when the lines still show.
- Track rules: no rows added or removed. No goal in GOALS.md becomes less true.

### Why the second set can't go altogether

Counted 2026-12-24 with `play.mjs` on 8800, 1400x900, AMD RX 6600, at each save's busiest place. One redraw of the whole overlay, median of 7 (script: `artifacts/trainworld/scratch/t7650b/count2.js`). Vertices are 4 times the instances.

| Save (segments) | Zoom | Now: draws, instances, GPU ms | Whole buffers: draws, instances, GPU ms |
|---|---|---|---|
| typical (41,091 track, 47,902 lines) | 5 | 4, 31,568, 0.8 | 4, 200,168, 4.6 |
| | 9.5 | 4, 35,638, 0.9 | 4, 200,168, 4.6 |
| | 13 | 4, 13,862, 0.6 | 4, 200,168, 4.1 |
| | 14.5 | 7, 20,400, 1.0 | 7, 354,125, 7.2 |
| | 16 | 12, 17,472, 0.8 to 1.4 | 12, 585,180, 10.5 to 11.2 |
| big (274,870 track, 323,938 lines) | 5 | 4, 205,060, 4.2 | 4, 1,347,252, 18.5 |
| | 9.5 | 4, 149,030, 9.4 | 4, 1,390,600, 19.6 |
| | 13 | 4, 22,400, 1.0 | 4, 1,390,600, 19.6 |
| | 16 | 20, 49,104, 6.0 | 20, 4,018,192, 36.0 |

- A redraw happens every frame while the camera moves, so whole buffers for everyone would cost the typical save 5 to 13 times the GPU time. Laptop graphics are slower than this card (not measured).
- Skipping what is off screen by ranges of the whole buffers, without gathering, was counted for the track alone. Typical at zoom 16: 168 draws, 83,552 instances, 1.9 ms (gathered: 8, 14,848, 0.7). Big at zoom 16: 464 draws, 240,016 instances, 5.0 ms (gathered: 16, 40,976, 1.5). It does nothing below zoom 7. So it is good enough for a computer whose second set is bad, and too slow for everyone.
- **Where 10,000 comes from:** at zoom 16 each segment is drawn about 6.6 times at about 18 ns. 10,000 segments come to about 1.2 ms, what the typical save costs there today. Zoomed out it is about 0.5 ms.
- **Who that covers:** segments per line varied from 300 (five short lines) to 1,800 (the typical save), so roughly 5 to 30 lines. Both reports with 4 lines fall under it. The report with 79 lines probably doesn't, so the check for bigger networks is still needed.

### The check for bigger networks

1. When the main map's kept picture is redrawn and anything in it came from the second set, one `ANY_SAMPLES_PASSED_CONSERVATIVE` query goes round the track and line draws. One query at a time.
2. Something painted: nothing more happens. The next redraw asks again, since one player's lines came and went.
3. Nothing painted, **and the picture's key hasn't changed since the query**: the picture is drawn again, once, from the whole buffers, with a query of its own.
4. That paints: `wholeOnly` is set until the page closes. It paints nothing either: the view is empty, and the picture stays as it is.

- **It can't fire wrongly.** Both draws have the same key, so the same camera, selection and hidden lines. No strokes in view: the cull leaves nothing to draw and no query is made, or both draws paint nothing. All lines hidden: both paint nothing. Faded lines still count as painted, since the query counts samples and not colors. A tiny view: same key, same answer. A hidden page draws no frames, so the answer waits. A lost context gives no answer, and `restore` drops the query.
- **It can't loop.** Step 3 runs at most once per ordinary redraw, and its result never starts another. While the camera moves the key changes each frame and the answer is thrown away, so the comparison only happens once the view stands still.
- **Cost:** one query a redraw. In the diagnosis the answers were ready without extra frames. The extra redraw costs what the table's right side says, once on a bad computer, and once per stop when a view shows none of a big network at low zoom.
- With the game paused, frames are asked for until the answer is in, for at most a second. Then the query is dropped, so a paused game goes back to sleep.
- **What it misses:** only one of track and lines gone (one query covers both), and a driver that draws every stroke wrongly (about 15%). The report line below tells both.
- After an edit, changed segments are written into the whole buffers in place. If a bad computer lost those writes too, new track would be missing until a reload. No report shows this.

## What the player will see

On most computers, nothing. Where lines vanished: with a small network they stay. With a bigger one they can vanish once for a moment when the view changes, then come back and stay. The map may then move less smoothly on that computer until the page is reloaded.

## Changes

- `rendererParts.ts`: `WHOLE_MAX`, with where the number comes from.
- New `strokeCheck.ts`, class `StrokeCheck`: the pending query, the key it was asked for, `wholeOnly`, and steps 1 to 4 as one small set of states. It knows nothing of segments or passes, so it is tested with a faked context.
- `renderer.ts`: holds one `StrokeCheck` and `wholeMax = WHOLE_MAX` (a field, so a check can set 0 and get the second set on a small game), and what track and lines were last drawn from. `restore` drops the pending query and keeps `wholeOnly`.
- `rendererStrokes.ts` `pickStrokes`: small network returns the set itself with no ranges, before any state is made, and calls `dropLodOf` if state is left from when it was bigger. `wholeOnly` or the comparison: the set's own boxes and merged ranges, no copy and no gathering. It notes the source of each set. A set without state already works in `carryLod`, `dropLodOf` and `setNetwork`, which all test for it.
- `rendererDraw.ts` `frameSetup` (where `redraw` is worked out) reads the answer and asks for the comparison; `strokesPass` puts the query round `trackStrokes()`. Not for the snapshot (`c.view`), which only follows `wholeOnly`. Not without a kept picture.
- `strokeCache.ts`: `report` split so the painted pixels can be counted alone; a way to ask whether the key is still the one queried.
- `overlay.ts` `report`: the two facts below. Its comment names T-7650-plan.md for how to read the line: point it to T-7665.md.
- `checks/t4509-zoom-edits.mjs`: sets `wholeMax` to 0 at its start, else it no longer tests copies.
- `docs/architecture.md`, "Fewer stroke instances" and "The stroke cache"; `docs/ui-panels.md`, the `map` line; `notes/T-7665.md`, its table.
- One raw changelog item: track and lines no longer vanish on some computers.

### What reports say

- `strokes 316 from whole (track), gathered (lines)`: whole, copy or gathered for each, and `second set failed` when `wholeOnly` is set.
- `coloured pixels 497, whole 109697`: as shown, then after a redraw from the whole buffers. `report` counts, redraws from whole, counts, then draws normally again in the same task, so nothing flickers. It runs only when a report is sent.
- **Reading it** (replaces "strokes above 0, coloured pixels 0"; ramp marks and buses share the picture, so this fault leaves some pixels): far fewer than whole means the second set is bad. Both low with strokes above 0 means the strokes are drawn wrongly whatever the buffers. Both high means the fault comes after the picture. Copies and whole differ a little on a healthy computer.
- **Privacy:** drawing facts only: no place, name or id. They fit "what the map was showing", the wording already waiting on Anita (a-2026-12-24-45). No new ask.

## The hotfix's plainer drawing: stays for now

No report supports it. The third player's picture was made whole (its ramp marks show), and the first two reports can't tell. It covers a different failure, a card refusing the picture's buffers, which this plan doesn't. The line that shows a refusal (`picture 0x`, `no picture`) isn't live yet.
**Follow-up to file:** after the release that carries T-7665, if no report has either phrase, delete `fits`, `asked` and the retry without antialiasing from `strokeCache.ts`.

## Deletes

Nothing: no system is replaced. The old reading rule in notes/T-7665.md goes.

## Readers, by grep on master (`app/src/map/` unless said)

| Thing | Read or written at | Owner |
|---|---|---|
| `pickStrokes` | rendererDraw.ts:268 | rendererStrokes.ts:495 |
| `lodOf` | renderer.ts:364,799,1343; rendererStrokes.ts:497,498,565,585,673,780,803,856,858,872,903,906; checks/t4509-zoom-edits.mjs:52,61 | rendererStrokes.ts |
| `gathers` | renderer.ts:394,1344; rendererStrokes.ts:526,527,859,860,904,905 | rendererStrokes.ts |
| `boxesFrom` | renderer.ts:799; rendererParts.ts:246; rendererStrokes.ts:562,573,843,846,850 | rendererStrokes.ts |
| `strokeRedraws` | renderer.ts:403; rendererParts.ts:323; rendererDraw.ts:266; rendererStrokes.ts:509,883 | rendererDraw.ts |
| `mapStrokes` | renderer.ts:407; rendererDraw.ts:466; overlay.ts:275 | rendererDraw.ts |
| `mainCache` | renderer.ts:343,413; rendererDraw.ts:97; overlay.ts:277 | rendererDraw.ts |
| `Overlay.report` | app/src/ui/FeedbackPanel.tsx:85 | overlay.ts |
| other queries | gl.ts:106,111 (GPU time: another target, may overlap) | gl.ts |

**Edit time:** small networks do less (no copies carried). Bigger ones the same. **Derived state:** none stored. Small or not is worked out at each redraw. `wholeOnly` lives in the page and is never saved.

## Production files

- `trainworld/app/src/map/strokeCheck.ts#*` (new)
- `trainworld/app/src/map/rendererParts.ts#WHOLE_MAX` (new)
- `trainworld/app/src/map/renderer.ts#NetworkRenderer#restore`
- `trainworld/app/src/map/rendererStrokes.ts#pickStrokes`
- `trainworld/app/src/map/rendererDraw.ts#frameSetup#strokeDraws#strokesPass`
- `trainworld/app/src/map/strokeCache.ts#StrokeCache#report`
- `trainworld/app/src/map/overlay.ts#Overlay#report`


## Alone to players

**Alone to players, on top of 0.5.1.1 (d85d89fc7, the release branch; 96d89145c is its merge back into master and holds master's own work too):** yes. The same files plus `rendererShaders.ts`. `rendererParts.ts` is the same on both. `rendererDraw.ts`, `rendererStrokes.ts`, `strokeCache.ts` and `overlay.ts` differ on master only by T-7665's and T-7649's report code; `renderer.ts` and `rendererShaders.ts` also by other work that this fix doesn't use. Leave out `Overlay.report` and `StrokeCache.report`, which 0.5.1.1 doesn't have, unless T-7665 and its privacy wording go too.

## Proof without the bad computer

**Unit test**, new `strokeCheck.test.ts`, faked context as in `placeTexture.test.ts`. It must show: painted changes nothing; empty then painted sets `wholeOnly`; empty twice changes nothing and asks for no third redraw; a changed key throws the answer away; a lost context or no answer changes nothing.

**Browser check**, new `checks/t7650-lost-strokes.mjs`, set up like `t4509-zoom-edits.mjs`: a small game with a few lines. It drops every `bufferSubData` into a buffer that isn't one of the whole buffers of `renderer.track` or `renderer.lines` (the trick is in `artifacts/trainworld/scratch/t7650b/force.js`). At a copy zoom and a gathered zoom, press a line, then Escape, and count painted pixels:
1. Writes dropped: the same count as with writes intact. On master this must fail, which is the "before".
2. Writes dropped, `wholeMax` 0: once settled, the count equals a whole redraw's, and `wholeOnly` is set.
3. Writes intact, `wholeMax` 0: `wholeOnly` stays unset through the same clicks, with every line hidden, and away from the network. The number of redraws stops growing once the view is still.
4. No GL error, and the report line has both counts.

**Big save, by hand, once:** `play.mjs` with `player-big.save` on the tree, the same dropped writes, at zooms 5, 11 and 16. Lines come back, `wholeOnly` is set, one screenshot before and after. Then a fresh load with writes intact, the same views: `wholeOnly` stays unset. On both player saves the instances a redraw must equal master's in the same views.

**Done:** `npm run check --prefix trainworld/app`; the unit test; `t7650-lost-strokes.mjs` and `t4509-zoom-edits.mjs` on the tree's own Vite; `node trainworld/checks/gates.mjs --change fix`. Stop and report if case 1 passes on master, or if case 3 sets `wholeOnly`.

## Not asked for

Nothing.

## Estimate

One landing, 60 to 80 minutes, about 200 lines with tests: T-7665 (134 lines, the same files) took 39 minutes from launch to landing, and this adds a browser check and the big save. Builder: Claude Opus, since a wrong GL state here fails quietly.
If it runs over, split: landing 1 is `WHOLE_MAX` with `wholeMax` and case 1; landing 2 is the check for bigger networks and the report line.

VERDICT: simplest that covers all three reports. `WHOLE_MAX` alone is simpler and covers the two with 4 lines.
