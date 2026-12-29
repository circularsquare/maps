The save, points, sharing and undo handling is sound. I found one thing to fix and one optional point. This was a code read only: I ran no game, tests or typecheck.

**1. A double click on Buy buys the hat and gives it straight back (medium).** `trainworld/app/src/ui/inspector/AchievementsView.tsx:107-109` (the `btn mini` button in `Shop`)
- Buy and Return are the same button in the same place. Its action comes from `owned` at the moment of the click.
- When the clock worker is idle, its answer should come back well inside the 100-300 ms between the clicks of a double click. By the second click the button already says Return, so that click sends `return`.
- The player double-clicks Buy and ends up with no hat and the points back, as if buying were broken. Double-clicking Return buys the hat again the same way.
- `changePurchase` can't catch this, because buy then return is a valid sequence. It only catches two buys.
- No points are lost or made.
- Fix: ignore the later clicks of a multi-click (`e.detail > 1`), as `TopBar.tsx:290` and `LinesTab.tsx:781` do.

**Optional: speech bubbles now float above hatless faces.** `trainworld/app/src/map/faces.ts:589`
- Every bubble's tail now ends at the top of the taller sprite, 55 sprite px above the face centre. It was 30.
- Over a face with no hat, the gap between head and tail grows from about 3 px to 10-14 px on screen.
- The plan's call 1 asks for the tail to clear the tallest hat, so I don't count this as a fault. Using the taller offset only for bought hats would keep the old look for everyone else.

**Saves**
- **Owned hats in the save:** they are written only when there are some. On load, unknown keys and repeats are dropped.
- **Older save:** it opens with no hats. Its points appear once its achievements are worked out.
- **Older build:** the level file makes it refuse the save. That includes the Community reader, which would otherwise have dropped the field silently (`sharedSave.ts:115`). The server's save check names no level, so nothing there blocks it.
- **New games:** both routes, empty and from a real network, clear the hats.
- **Sandbox:** the worker refuses both actions. The hats aren't sent to the page, so neither shop nor hats show. A normal game turned into a sandbox keeps its list in the file, unused.
- **Modded:** it earns and pays like any other game, with no free hats.
- **Shared copy:** achievements and hats are both carried over, and each copy is independent after that.
- **Autosave and account sync:** a buy or return calls `markEdited()`. A buy during a save in progress marks the game changed again, so the next autosave writes it. A failed save restores the mark.

**Points and message order**
- **Two quick buys:** the worker handles them one at a time and rechecks ownership and points each time.
- **Return during a purchase:** it runs after the purchase, in order.
- **Spent above earned:** unspent shows 0. Returning a hat then adds points only once the shortfall is covered.
- **Falling figures:** earned steps are never taken back, so a falling figure can't lower the total.
- **Returning the last hat:** the money update drops the missing key properly, so no stale hat stays on the page.
- **Undo and redo:** network undo touches neither hats nor points.

**Faces**
- **Reach:** each new face in any city reads the current list. Faces already on the map finish as they were, about 2 s, or 3.5 s if talking.
- **Shares:** they come out at 3, 2.5, 2.5, 2, 1.5, 1.25, 0.75 and 0.5%, 14% in all. They sit after the existing 11% for the cap, bucket hat and sunglasses, whose chances are unchanged. An unowned hat's share stays unused.
- **Per frame:** no new work. The hat is picked once when the face appears, and each look's picture is drawn once and kept.
- **Room:** all eight hats fit inside the larger sprite, and faces keep their size and place.

VERDICT: FIX 1
