# T-8733 plan: a network is drawn whole or not at all, and a failed one is counted

Written 2027-01-02 from landing 1 of `notes/stray-lines-plan.md`, which it replaces, and the reading for Amberley's report (Discord, 01-02).
Read in the code on master; nothing was run. The one throw we know is mended (T-8752). This is for the next one, whatever it is.

**Invariant: what is on the graphics card (strokes, their simplified copies, the trains' tables) is all of one network, or there is none.**

## Why

`NetworkRenderer.setNetwork` sets `this.net` first, then the strokes, then the simplified copies, then the trains' tables (`uploadTrainTables`). A throw at
the copies leaves old copies over new arrays (the straight lines) and **the last network's train tables under the new network's trips**. The
next edit is then written over that, and only for the lines it names, so wrong trains can stay until a refresh. That fits Amberley's "every
train is just broken" and "gone after a refresh". It was not reproduced.

**Order alone can't do it.** The trains' tables name rows of the places texture, which is uploaded with the strokes, so either may be the one
that is missing. Building a second set beside the first would need the graphics memory twice on every edit. So: on a throw, drop all of it and draw once more.

## What changes

1. `renderer.ts#setNetwork`: `netIn(n)` stays here, outside the `try`, as it must run once per network. The rest of the body moves unchanged to
   `takeNetwork(n, touched)`, called in a `try`.
   - **First throw:** note it (3), `forgetDrawn`, then `takeNetwork` once more.
   - **Second throw:** `forgetDrawn`, `this.net = null` (the map draws nothing, as before the first network), and throw on. `pageFailed` counts that one.
     The next edit's network then finds no last one and is uploaded whole. The merge needs nothing: `clockClient.ts` keeps its own last network.
2. `renderer.ts#forgetDrawn` (new), for a graphics context that lives:
   - the two stroke sets from before the call and the two there now: `dropLodOf`, then every `del()` of their `res` (twice is harmless); `track`, `lines` to null;
   - `dropTexture` for every name in `tex`; `sampleSlots`, `bendSlots`, `phaseSlots`, `fullKey` to null;
   - **the train guard forgets its network** (its `net` is private: one small method, `forget`). **This one goes wrong quietly:** `TrainGuard.setNetwork` returns at once for the network it already has, so after a throw inside it
     the second try would skip it and leave it half made.
   - It is not `restore`'s list: that one forgets without freeing, as its context is gone. Don't share them.
   - It frees before the second try uploads, so a phone never holds both.
3. `game/networkFailed.ts` (new), as `modelStopped.ts` is: one signal with the first error that stopped a network, and how many there were.
   `crashCount.ts#startCrashCount` gets one effect of its own: `report("network", thrownLine("network not drawn", err))`. At most one a page, as the others.
   It stays apart from `modelLine`, which T-8732 changes: land after T-8732 and keep both sides.
4. Two numbers, kept on the renderer: `strokesOf` and `trainsOf`, the `serial` of the network each was last finished for. Set as the last step of the copies' part of `takeNetwork`
   and of `uploadTrainTables`; both null in `forgetDrawn`.
   `overlay.ts#report` gets one part, before the picture's: `drawn from network 41, trains from 41`, and after a failure also
   `, not drawn 2 times (<the count's line>)`. Two unlike numbers in a player's report would prove the invariant wrong. Nothing in the game acts on them.

**Left out of the old landing 1:** `strayJoins`, its test file and its part of the report. Stray lines after a throw can't stay any more, and the count tells us of the throw. What that
gives up: if stray lines ever come from a cause that throws nothing, a report doesn't say so by itself. It would show equal numbers and no failure, which points there too.

## Readers (grep, 2027-01-02)

- `setNetwork`: main.ts:514, main.ts:1170, `renderer.ts#restore`, ui/StartLogo.tsx:45. All keep the name. Each goes on to its own next steps, which bring widths and fill.
- `renderer.net` can be null today, before the first network. Its readers outside `map/` (main.ts:391, game/pieceAhead.ts) must pass that as they do then: check each.
- `dropTexture`: renderer.ts, rendererTrains.ts. `dropLodOf`: renderer.ts, rendererStrokes.ts. `thrownLine`: crashCount.ts, diagnostics.ts.
- `overlay.report`: ui/FeedbackPanel.tsx, and `checks/t7650-lost-strokes.mjs`, whose pattern matches the line's tail from `strokes` on. Put the new part before `strokes`, or change the pattern.

## Tests

`checks/t7650-lost-strokes.mjs`, its small New York game with the copies forced, zoomed out, `?patch=check` on. Edit: `toggleStop` on a line's last stop, then undo.
Four edits, each with one stand-in method that throws:
1. `guard.setNetwork`, once, after it has taken the network. 2. `lodOf.get`, once. 3. `putTexture`, once, for the trains' `meta`. 4. `lodOf.get`, for both tries; then an edit without any fault.

After 1, 2, 3 and the last edit: both numbers are the network's `serial`, the painted pixels equal those with the whole buffers, `checkTrains` and `checkStrokes` are silent, and there is no WebGL error.
Right after the second throw of 4: nothing is drawn, and nothing else throws. In all: one `network` line.
**Show 2 failing before the change:** without it `trainsOf` stays at the last network's number (add the two numbers first).
`crashCount.test.ts` takes the new line. About 25 s more in the check.

## The rest

- **What the player will see:** an edit whose drawing fails comes out right at once. No text, no button. Changelog: none. **Not asked for:** nothing.
- **Privacy:** the line is of the kind the page's "Failure counts" already describes. The numbers go only in a report the player sends.
- **Edit time:** a `try` and two assignments; no scan, nothing kept longer. **Derived state:** the two numbers, set where the work ends, read only by the report.
- **Track rules:** 0 added, 0 removed. **Goals:** none less true. **Saves:** untouched. **Deletes:** nothing is replaced in the code.
- **Docs:** `docs/architecture.md`, "Patches" (the invariant, one sentence) and the failure counts beside `thrownLine`.

## Production files

- trainworld/app/src/map/renderer.ts#setNetwork#takeNetwork#forgetDrawn (the last two new)
- trainworld/app/src/map/rendererTrains.ts#uploadTrainTables
- trainworld/app/src/map/trainGuard.ts#TrainGuard (setNetwork, and the new forget right behind it)
- trainworld/app/src/map/overlay.ts#report
- trainworld/app/src/game/networkFailed.ts (new file)
- trainworld/app/src/game/crashCount.ts#startCrashCount
- trainworld/app/src/game/crashCount.test.ts
- trainworld/checks/t7650-lost-strokes.mjs
- trainworld/docs/architecture.md

## Done

`npm run check --prefix trainworld/app`; `npm run test:ts --prefix trainworld/app src/game/crashCount.test.ts`; `node trainworld/checks/t7650-lost-strokes.mjs <own Vite>`, on master first.
Budget row: App logic. The t7650 run is its one game run.

**Builder:** Astra, with Neon's check after. About 60 minutes: some 50 lines in the app, 50 in the check. **Order:** after T-8732.

VERDICT: simplest

## After the plan check (orchestrator, 01-02 05:00; these win over the text above)
Check: notes/T-8733-check.md, passed with fixes: the model stays. Its section 6 is the list to work from, with the places.
- **`forgetDrawn` means everything**: also `this.res` and `this.aheadRes` with their VAO fields, `oneWayTrack` (it skips a network it already has, as the guard does), and in `TrainGuard.forget()` the fields `kept`, `platData`, `baysFor`. The old strokes and lines are taken hold of before `takeNetwork`, so a throw in between can free them too. General rule for the builder: whatever in the renderer remembers "I already have this network" is forgotten there; grep for such skips and name them in the report.
- **A second throw leaves a clean map, not a frozen one**: with no network the overlay clears its canvas and `mainCache` and hides the bubbles; it is invalidated before the error goes on. `report()` gives its new line with no network too. On a first load the game must still leave its blank state (`gameStateIn`), so that the player can go on.
- After a double throw an edit that brings no network (service only) draws nothing new: accepted, the next track edit brings all. Say so in the docs line.
- The signal may sit in crashCount.ts beside `pageFailed` in place of a file of its own, if that is less code.
- Tests: run `t7650-lost-strokes.mjs` on master first and report its result; the double throw case expects exactly its one page error.
- The task's Goal is reworded (no `strayJoins`).
