# T-8565 plan: a new game no longer shares a card with another game's old versions

From `T-8565-diagnosis.md` (cause, cases and what can be lost). Nothing in the save format, on the server or in any text changes.

**Rule: a save with no origin only joins a save from before origins.** A save is from before when it has no origin, or its origin is its
own account id or a slot key (`autosave`, `slot-...`), which is what `stampAll` gave old games. A game started since has a random origin.

1. `assignOrigins` in `versions.ts` is the one place: `named` and `kin` are filtered by that test, written once as a small function. An
   old copy whose parent is gone, renamed or replaced keeps a card of its own, with the other old copies of the same base name.
2. The slot-key test is `isSlotKey`, today private in `saveFile.ts`. It moves to `versions.ts` and `saveFile.ts` imports it from there (the
   other way round makes an import cycle). No second pattern.
3. `versions.test.ts`, small: a new game named like three old copies (two cards); old copies beside their old parent, stored with its own
   id or with a slot key (one card, as now); old copies without any parent (one card); a parent whose account id changed (two cards).
4. `architecture.md` "Versions of one game": the rule in one sentence.

Not in: parting cards already mixed and stored (the diagnosis says why no automatic repair), and `newGameName`.

Done when: the four cases pass, the first fails on today's code, and one game run shows two cards for a new "Tokyo" beside old account
copies (slots set up as in the diagnosis), with the delete question of the new card counting only its own copies.

Accepted (check, points 1 to 3): an old parent whose account id changed since fails the test, so its unmarked copies get a card of their
own, and that answer is stored. Nothing vanishes, and two cards are safer to delete than one.

## Production files
- trainworld/app/src/workers/saveFile.ts
- trainworld/app/src/workers/versions.ts
- trainworld/docs/architecture.md

## Estimate
25 minutes for Sonnet.
