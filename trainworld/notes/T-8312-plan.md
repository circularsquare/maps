# T-8312: no wait after an edit on big saves

Rewritten 12-29 for Anita's recorded play (982 s, 268 lines, 3,430 stations) and a replay of her save on the version she played.
Final. Order: after the map moving with the track tool, and the pointer (T-8310).

## What her recording shows (measured)

Of 233.7 s of gaps over 50 ms, two causes belong to this task: **45.2 s, 19%**.

| Cause | Gaps | Total | Middle one |
|---|---|---|---|
| First map frame within 0.7 s of a new network, map still | 140 | 24.4 s | 167 ms |
| The network and trips arriving from the clock worker | 132 | 20.8 s | 116 ms |

16 of the 17 slow phases the recorder kept from those minutes are `map-overlay`, 101-142 ms, each 0.1 to 0.7 s after a new network. So that first draw is the overlay's own work.
New networks don't come only from edits: 348 states in 982 s. What helps an edit helps all of them.

## What fills it (replay on her save, 14 placed pieces)

| Work | ms a piece | Where |
|---|---|---|
| Boxes round every 16 samples of every line, made again though no line moved | 64-81 | `buildBlocks`, map/trainCull.ts, first asked for by the first draw |
| `setNetwork`, of which the copies carried over 18-27, the track's slots 11-13 | 27-51 | map/renderer.ts |
| Track pieces' search grid built whole, on some pieces only | 85-125 | `edgesNear` (map/snapIndex.ts), first asked for by the end marks (endMarkers.ts `ptAt`) or the first ghost (trackDraw.ts) |

- **The arrows are not the cause.** In the same run, with their upload left out, the longest gaps were 117-150 ms (middle 142), with it 133-167 (middle 142). They are 15.4 MB of the 16.3 MB a piece sends. Leave them alone here.
- 14.5-16.3 MB is right for one piece. The recorder's 144 MB was the total since the page opened.

## Rule

Anything made from the network's arrays is kept while those arrays are the same objects, and made again only for the rows the patch names.

## Changes

1. **Line boxes** (`lineBlocks`, map/trainCull.ts). Beside the `WeakMap` by network, keep the last result with the arrays it was made from: `samples`, `lineTable`, `sampleBend`, `bends`. The same four objects give the same boxes. About 10 lines. This alone takes 64-81 ms off a placed piece.
2. **Line edits** (same function): copy the boxes of the rows that `patch.stretches` doesn't name, and make only the named ones. About 30 lines. Build it only if a line edit still has a frame over 50 ms after 1.
3. **The search grid** (map/snapIndex.ts). `T-4284` lays an edit over the last grid. Find why some placed pieces still build it whole: my reading is that the cell size asked for was never built on the grid being carried. If so, build that size in the idle time after a network arrives, not in the first frame that asks. If the reason is another, stop and report it.

Not in this task: undo signatures and distances along the track (`warmUndo`, `workTrackFull`). In her recording they are 0.9 s and 0.6 s in all.

## What could break, as a player would see it

- 1 and 2: trains missing at the edge of the screen on a line that moved, or a train that can't be clicked (pick.ts reads the same boxes).
- 3: new track that can't be snapped to, or an end mark at an old place, for a moment after a click.

## Tests

- After a patch that touches only track, `lineBlocks` returns the same object. After a line edit, the patched boxes equal a whole build. Also with `?patch=check`.
- 3: the grid after a placed, a deleted and an undone piece finds the same pieces as a scan of all.
- Edit speed: typecheck, one game run, `edit-work.mjs` count.

## Done when

- Six pieces placed on her save (`artifacts\trainworld\scratch\t8267\play.save`, needs save level 128): `buildBlocks` runs for none of them, and the first draw after each is under 40 ms.
- Say what is left of the whole gap. By adding up, 60-70 ms remain, so this halves the wait and does not end it.

T-8261 shares no code with this (bus arrows, on the map's own layer).

## Production files

- `C:\Users\anita\projects\maps\trainworld\app\src\map\trainCull.ts`
- `C:\Users\anita\projects\maps\trainworld\app\src\map\snapIndex.ts`
