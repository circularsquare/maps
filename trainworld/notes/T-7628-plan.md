# T-7628 plan: fewer lost graphics, and counts that say who loses them

By reading, 2026-12-24. The diagnosis is in T-7628.md. The cause is not proven, so nothing here is sold as the fix.

## Simplest model

**A browser that lost the graphics once gets a lighter page until the next version.** The counts look like a few devices
losing them over and over, so the change goes to those devices and to nobody else. One stored value (the build that last
lost them here) drives the lighter page and the first or again count.

## Hotfix, on r051, smallest first

1. **The gone screen above the start menu.** `.loading-screen` gets z-index 101. Today the menu covers it and the player
   can still pick a game.
2. **The card's name in the report.** The start probe already has a context: it keeps the renderer's name, and the
   report's graphics line uses it when a new context is refused.
3. **Remember a loss.** When the graphics are refused (`graphicsGone` turns true, at the start or later), store this build
   in localStorage. Read once at page start. A new version starts clean.
4. **Counts that say more.** The line becomes "graphics context refused (menu, first)" or "(game, again)": where it was,
   and whether this browser had lost them before on this build. Same for "graphics context lost". No ids, nothing about the device.
   Read the stored value before step 3 writes it.
5. **The lighter page**, only where step 3 has a loss stored:
   - no logo canvas: the menu's own `?logo=0` path, headed "Welcome to trainsworld!" (a reused string);
   - no antialiasing on the network canvas: `msaaHere` returns false, and the kept line layers follow it by themselves.
     That saves most of the canvas's 100 MB at 1.2 megapixels (an estimate), and lines have rougher edges there.

No new or changed player text, no change for a browser that never lost its graphics. If it must be cut short, ship 1 to 4 only.

## Only on master

- The steps above, plus the new wording from T-7628.md in every language. "Your game is saved" may show only after
  `saveThen` reports the write done: `saveBeforeReload` also ends after 1.5 s with nothing written.
- At a loss during startup, wait until a context has worked for 3 s before the one automatic reload.
- Rare programs (floors, car parks, bubbles, chevrons, buses) compiled when first drawn.
- The logo as a still picture for everyone. The moving logo is Anita's design, so this waits for her word, and only if the
  menu's "first" losses turn out to be a large share.

## What could stop losses, ranked

| Change | Chance it cuts the count clearly | Risk a day after a release |
|---|---|---|
| Lighter page after a loss (step 5) | about 40%: aims at repeats, takes the most memory and work off the page | low: two existing switches, only on browsers that already lost |
| Still logo for everyone | about 20%: one of the two placed losses was on the menu | low in code, but every player sees it |
| Rare programs compiled on first draw | about 10%: losses came minutes after setup | medium: five layers read their program at upload; a compile moves into play |
| Waiting before the reload | about 5%: few losses are at startup | low |
| Turning off the new line drawing | about 5%: 0.5.0.5 was worst without it | high: the old line bugs return |

Left out after the check: asking for graphics again every 30 s. It stops no loss, and nobody has shown that a browser gives them back.

## When to ship

Read 0.5.1's first whole day first (12-25 UTC). 0.5.0.6 opened with 4 losses in 156 plays and had 1 in 2,108 the next day.
If 0.5.1 falls to about 3 in 1,000, this rides with the next hotfix that is needed anyway. If it stays near 8, it is worth one.

## What the counts must show

Count, per build, computers only: "refused" minus the "WebGL2 context refused (...)" lines, plus "lost". A page refused at the start
sends both lines, and only if its player opens feedback.

- Today: 0.5.1 had 16 in 1,907 plays (8.4 in 1,000), 0.5.0.6 had 8 in 2,688 (3.0).
- **Better:** 12 or fewer in the first 3,000 plays, where today's rate gives about 25. It must hold over two whole days.
- **Fixed:** 5 or fewer in 5,000 plays (1 in 1,000), where 0.5.0.6's rate gives 15.
- **The lighter page works:** few "again" lines for each "first". Many "again" means it doesn't help those devices.
- **Mostly "first", as many as before:** it is many players, not a few devices. Then time the shaders (T-7628.md section 6) before anything else.
- 0.5.1's own count on the same days is the comparison, since some players keep the old page open.

## Checks

- `crashCount.test.ts`: the four forms of the line, and one line a page.
- Typecheck, and one game run with a faked refusal (an init script that loses the contexts and refuses new ones, as T-3582's check did):
  the screen covers the menu, the next page has no logo.
- `rate.py` in the crash scratch folder matches "context refused" anywhere in a line, so it double counts. Use the rule above.

## From the check (12-24)

- Steps 2 and 3 run at every start, so each has its own try and catch: a browser that won't name its card or has storage blocked starts as before.
- A refusal at the start happens before the menu is marked as open. It counts as "start", so the places are start, menu and game.
- One key per page in `crashCount.ts`, so a page that is lost and then refused sends one line.
- There is no T-3582 check in checks: write the faked refusal as a throwaway script.

## Production files
trainworld/app/src/ui/style-main.css
trainworld/app/src/map/graphicsInfo.ts
trainworld/app/src/map/webgl2.ts
trainworld/app/src/game/loading.ts
trainworld/app/src/game/crashCount.ts
trainworld/app/src/ui/StartMenu.tsx
trainworld/app/src/map/overlay.ts
