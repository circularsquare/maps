**T-3572 review.** I read the diff, the tree and the plan, and ran nothing. One fault to fix.

**1. A currency picked while a game is opening is saved but not shown.** `app/src/workers/clock.worker.ts:1208-1212`, with `clockSaveOpen.ts:419`, `clockMain.ts:894` and `clockClient.ts:273-277, 1227-1229`
- Settings stays usable during a load, because the loading card lets clicks through. The pick waits in the worker's queue until the open finishes.
- Example: a yen game is opening and the player picks euros.
  - The page shows euros at once.
  - The open then ends, and `restart` sends the saved yen, so the page goes back to yen.
  - The queued pick then runs. The worker stores euros and marks the game edited, but never tells the page.
- **What the player sees:** money and the Settings row say yen all session, while the save and the account copy say euros. The next open, on any device, shows euros.
- The same happens if the pick is queued behind an account copy being swapped in (`slots.ts:452-458`) or a rebuild after a crash (`clockPanic.ts:339`).
- **Fix:** end the worker's `currency` handler with `send({ kind: "currency", code: cs.currency })`. The worker then always has the last word, with no extra state.

**Checked and clear**
- **(1) Saves:**
  - A save without the field takes the browser's currency at its next write. An unknown code stays in the save until the player picks.
  - Slots, downloads and backups all use the one `header()`.
  - An older build refuses a newer save (`headerUnread`, `saveFile.ts:418`) and leaves its slot untouched. The field is always written, so this applies to every new save, unlike drawings. `docs/architecture.md:1030` allows that without raising the save level.
- **(2) Game and browser:** opening a game sets only `gameCurrency`. Only a pick changes the browser's own. New games clear it on both start paths.
- **(3) None carried:** `readChecked` strips it for both `forShare` and `copyFromShare`. Real networks drop it through `!fresh`. New sandbox and tutorial games start with none, then store the browser's at their first save, as planned.
- **(4) Edits:** opening never calls `markEdited`. A different pick does, so it reaches the slot and the account. In a view, or in a tab that can't write the slot, a pick counts as an unsaved change, as the schematic's cities do.
- **(5) Order:** `init` carries the browser's currency before any write. A crash rebuild keeps `cs.currency`, and undo doesn't touch it. Only the queued pick above goes wrong.
- **(6) Money shown:** every place I found goes through `format.ts` and `shownCurrency`, including the saves list and the feedback report. The diagram and its exports show no money.

**Simpler model?** No. Storing the code only once picked would drop `browserCurrency`, but a player who never picks would still see yen on the phone, which is the bug being fixed. Two values with one helper is about the least that works.

VERDICT: FIX 1
