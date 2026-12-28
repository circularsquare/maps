# T-6581 plan: a line's fares and money history stay with it through a reload

Settled 12-27 after a check (notes/T-6581-check.md). A first plan, a 5-minute game run before each release, failed its check: four of the six old bugs are already caught
every night, and comparing a quick local result after an edit with a whole one after a reload can fail for harmless reasons.

**What still has no test:** on saving, lines close the number gap a deleted line leaves. A line's fare multiple and its money history must move with it
(`savedLineRecords`, `workers/clockEdits.ts:151`). It went wrong in 0.4.7 (T-5634, T-6286). Nothing depends on days passing (`checks/ledger-changes`
covers keeping books over 1,100 days), so no days are played. Anita asked for "a smaller version of a long run", 12-14.

## The test
`app/src/workers/lineFaresSave.test.ts`, about a second, run nightly by `app-tests.mjs`. It loads the real `TrackApi` WASM as `clockPanic.test.ts` does.
1. A small network with four lines, multiples on 2, 3 and 4, money history on each.
2. Delete line 1, copy line 3 (the copy is at 1.00x), change a multiple and undo it.
3. Save (`savedLineRecords`, `encodeSave`, `a.save()`), load (`TrackApi.load`, `decodeSave`, `loadFares`, `loadLineDays`).
4. Each line, matched by name, has its own multiple and history as before the save. A new line made after the load starts at 1.00x with no history.

**Proof:** write the records under the old numbers for one run (the 0.4.7 fault). The test must fail and name the line. Then take it out.

If an existing test already loads and saves lines this way, extend that one.

## Deletes
`STATE.ridersVsDemand` in `checks/lib/reads.mjs`; `kindIn`, `lineCountry` and `lineSeconds` on `window.tw`, which only it read, with any import left unused.

## Not a player's business
No text, no changelog item, no rule row, no edit time, no derived state.

## Production files
- `trainworld/app/src/workers/lineFaresSave.test.ts`
- `trainworld/checks/lib/reads.mjs#ridersVsDemand`
- `trainworld/app/src/main.ts`

VERDICT: simplest
