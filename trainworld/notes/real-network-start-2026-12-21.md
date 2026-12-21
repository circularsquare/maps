# New York's real network does not open on 8800 (2026-12-21)

Diagnosis only, nothing changed. Build 50acfa446 on 8800; the browserless counts use master's app code at c929dd291 or later
(`app/src/map` is the same as in 50acfa446).

## Reason
Reproduced once from the start menu, fresh headless profile (Sandbox, New York, Real world network New York, Start). Worker console:

    network build threw; the kept state is dropped and the next build is whole Error: Too many bends at a line knot
    a game did not open, back to the start menu: loadText.failed
    real network did not load: Error: Too many bends at a line knot

The save and the track model load. The throw is in drawing the lines: `bendWriter` in `app/src/map/bandConstants.ts` (line 238),
from `StrokeBuilder.add` in `trackStrokes.ts`, called while `networkLines.ts` lays out the lines. A bend is a zoom at which a line changes how it moves
beside its neighbours. A point on a line holds at most 127, because two counts share one 16-bit number (`RADIX = 128`).
New York has 71 writes over that, 138 at most. The first network build is inside `newGame`, so a drawing error counts as a failed open.

`tw-open-failures` was not read for the failed run. From the code it only gets `loadText.failed`: `why` is filled for panics only, so a feedback
report would not carry this message.

## Only with side by side lines on
Only side by side lines (`localExtras()` in `game/localExtras.ts`: on for dev servers and port 8800, off in published builds) make
bends. With them off the count is 0 on New York, Berlin and London (three networks counted), so this throw is not reached there.
8800 with `?published=1` opened New York and was calculating trips a minute later:
`artifacts/trainworld/review/real-network-start-nyc-published-2026-12-21.png`.

## Commit
7b94d5f55 (12-20 12:18, T-7258, one order and one width along a stretch). `ribbonSlots.ts`, `networkLines.ts` and `lineBands.ts`
were swapped for older versions, the rest left at master with today's WASM:

| Version | New York | Berlin |
|---|---:|---:|
| before 7b94d5f55 | 106 | 92 |
| before 8fc33cb0b (so with 7b94d5f55) | 138 | 127 |
| 8fc33cb0b, and master | 138 | 127 |

The throw itself is from 0a028215d (12-13). 7b94d5f55 is in 80a74175, so the build before this one should fail too (not run).

## Which networks and saves
All 41 real networks, side by side lines on, most bends at a point (limit 127): nyc 138, ber 127, osa 72, mos 65, sai 54, tyo 51,
lon 47, chg 42, par 38, the rest under 38. Only New York fails; Berlin is exactly at the limit. Berlin and Tokyo also opened in the browser.

Ordinary saves, side by side lines on: T-007-real-nyc 94, NYC boblovespi day 489 45, Helsinki days 77, 99 and 121 6 to 26. None fails
(5 saves counted, not all held saves). Any save dense enough would fail the same way on 8800, and by the code an edit that
takes a line over the limit would also throw in the network build (not tried).

## Builds
- Master: same fault on 8800 and dev servers.
- 0.5.0.5 beta: has both commits, side by side lines off, so not affected.
- 0.4.7.4 live: has neither the limit nor the message.
- 0.5.1: T-7362 plans to give players a new line drawing. If today's side by side drawing were switched on for them, New York would fail for everyone.

## Fix
1. `bandConstants.ts`, `RADIX` 128 to 181. Two counts up to 180 still fit the signed 16-bit number (180 x 181 + 180 = 32,760), and the
   shader and the CPU readers all take the number from `RADIX`. New York's 138 then fits.
2. Same file, `bendWriter`: past the limit, join the two closest bends (add their changes) instead of throwing, so a crowded point is
   drawn slightly off and the game still opens.
   Joining only bends at the same distance changes nothing on screen but is not enough alone: New York still has 131.

Neither is built or tested. The full redraw (T-7302, T-7368 on) is meant to replace this drawing.

## Check
`checks/smoke.mjs` starts no real network; it imports T-007-real-nyc.save, which reaches 94. `checks/t3225-real-load.mjs` starts every
real network from the menu and would have caught this, but it is not in smoke (INDEX.md: 1 run since 11-21). Smallest addition:
the New York start in smoke (`T3225_UNTIL=drawn`, city `nyc`); in t3225 a failed open waits out its 15 minute timeout, so it should also stop on
`tw-open-failures`. Cheaper: count bends on nyc and ber without a browser (under a minute here).
