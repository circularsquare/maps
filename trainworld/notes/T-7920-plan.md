# T-7920: one page holds one game's trip figures

Written 12-26 by reading master at 679264239. Nothing was run. It replaces notes/T-7920.md, whose two checks passed a bigger plan
for a case players don't have (next section).

## First: a player can't open a save over another without a reload

Since T-1196 every way of changing games loads a new page (docs/architecture.md, "Switching games reloads the page"). In the code:

- Open, New game, Open a file, Open as a copy and Calculate trips go through `switchNow`, and a shared copy through `openView`
  (workers/clockSaves.ts). Both end in `location.replace`. A save that fails to open goes to the start menu, also a new page.
- The only messages that replace the game in place are `import` and `newGame` posted to the clock worker. Nothing in the app
  posts them. Our tools do: `importSave` in checks/lib.mjs, play.mjs by default (`--via post`), perf_bench, edit_bench, fps_bench.

So for a player the second save is already the first game of its page: it shows from its first state, and no figure of the other save
is in memory. 0.5.2's blank map never happens to them. It happens only in our own runs, which open the save over a blank game.

**What a player can hit is the clock worker's repair after a panic.** It reopens the same game in the same page, and a save numbers
lines from 0 without gaps. If a line was deleted since the game was opened, the lines after it get new numbers. Then:

- line panels, lists and platforms show each old number's riders and fares under a different line, until the first new figures;
- `resendFigures` sends those same riders to the clock worker, so the trains carry another line's riders;
- transfers asked for before the repair can arrive after it, with old line numbers.

The clock is held until the new figures, so no fares are booked wrongly. It is rare (a panic and a deleted line) and mends itself.

## The rule

**The figures in hand belong to one numbering of one game. When a network comes in under a new numbering, they are kept if it is
the network they were worked out for, and otherwise emptied at that moment, along with the solve that made them.** This is decided in
one place, `submitNetwork`, which already compares the two networks. Readers check nothing. Our tools' opens in place follow it too.

## Steps

1. **`DemandClient.submitNetwork`** remembers the `numberedAt` of the last network it took. When that has moved, and the network is neither
   `lastKey`'s nor that of the kept result already shown (`early.shown`, same key), it calls a new `forgetFigures()`, before the
   `this.failed` return. That one function, in one batch: empties `pub.days`; `cur = null`; `versionBeforeGame = version`; clears `cityVersion`,
   `marketVersion`, `pushed` and `settled`. This is the state of a first open.
   With `cur` null, `receive` (demandClientSolve.ts) already drops every later answer of the old solve.
   A side switch leaves `numberedAt` alone, so its figures stay on screen as today even though its network differs.
2. **Work of the old solve that is already queued**: `inOrder` in demandClientPublish.ts skips a solve with `version <= versionBeforeGame`,
   and the same test follows the wait in `daysOf`. No publisher gets a check of its own.
3. **Clock worker feeds** (clockFeeds.ts, demandFeed.ts). At "loaded", `resendFigures()` runs only with `msg.sameNumbers`. After a repair the
   feeds wait for `figuresKept` (the same network came back) or for new figures. The riders effect reads `figuresKept` too, and
   `forgetSent` also sets `xferAsked = null`.
4. **`riders` and `transfers` carry `game`** and join the list clock.worker.ts drops when the number is another game's (`edit`, `demandFeed`,
   `trafficWidths` today). For transfers it is the game at the time of asking. **Never without step 3**: riders posted before "loaded" carry the
   number before it and would now be dropped, so the riders effect must send them again when `figuresKept` moves.
5. **Take out the second-game code** (next section), and point its readers back at `demandView` and `demandByDay`.
6. **Docs**: demand-runtime.md, the lines from "On a game change, the map waits for demand", become the rule above.

## What goes

- `map/gameDemand.ts`, whole. Readers: commuterView.ts, demandViews.ts, and T-7922's new cellLegs.ts.
- 0.5.2's blank-map rule: the `gameLoadSeq.peek() <= 1` test in `gameStateIn`, `viewFiguresIn`, and in demandClient.ts the effect that
  calls it with `figSeq` and `figDays`. `mapBlank` stays: it blanks the map until the game's first state.

`figuresKept` stays, with one meaning: "the figures in hand were accepted for this network". T-7922's own reset on `numberedAt` stays.
T-7919's step 2 then needs no guard for a second game.

## Kept on purpose

The same network back after a repair (figures and running solve), a kept result whose own network arrives, city and market packs,
map tiles, gray bubbles. Also what is kept per city (attractions, airports, trip lengths): after a repair the cities are the same.

## Before and after, for a player

- Opening any save: no change. Trains do carry riders while kept figures show (T-7942, two openings played): riders the page posts before
  "loaded" wait in the clock worker's queue until the save is open, so its `clear_riders` comes first and they stay.
- After a repair with the numbering unchanged: the bubbles no longer blink off and on.
- After a repair that renumbered lines: line figures are empty until the new ones, where today they are under the wrong lines.

## What could go quietly wrong

- **Figures emptied with nothing coming to replace them.** The worst one: a network equal to `lastKey` starts no new solve. So `forgetFigures`
  runs only on the path that goes on to `send`, or with demand failed, and never on the `key === lastKey` path.
- A side switch or an ordinary edit emptying the figures. The test is that `numberedAt` moved, not that a load is on.
- A feed that waits for good after a repair, which would leave the income figures blank. The `figuresKept` bump must come after the new world.
- **Our own timings move.** Runs that post `import` will show the map at the save's first state, as players see it, not at its first
  figures. A "map shown" time from before this can't be compared with one from after. Final trips are not affected.

## Proof

- `demandKept.test.ts`, one block on its `page()`: numbering moved and same network (figures kept, `figuresKept` up); moved and another network
  (figures empty, a late round of the old solve writes nothing); moved and the shown kept result's network (kept); not moved and
  another network, as in a side switch (figures stay).
- Expected results that change:
  - demandKept.test.ts, last block: a second game "stays off the map while its figures are not in" -> shows from its state.
  - cityBubbles.test.ts, same-city load block: "The new game asked for the old game's bubbles", "A second game inherited kept figures" and
    "Figures drawn before anything said they are this game's" go, since what is in hand before the network arrives is this game's. "Another
    network's kept figures" stays, with a `dropEarly` that empties.
- Typecheck, and one game run in one tab on a dev server, since `debugPanic` is left out of builds. No benchmark:
  1. player-typical through play.mjs, to final. Delete a line that isn't the last one; wait for final.
  2. `tw.client.debugPanic('now')`. Until the new figures no line shows riders or fares; then each line has its own again, by name.
  3. Post a second save over it with `importSave`. No figure of the first appears in the top bar, a line panel, a hover or on trains, and
     gray then colored bubbles come before the final.
  4. Open player-typical from the Saves panel, then twice more by a page load on its slot: only the third finds the kept figures ahead of the
     network. Trains must show riders within about 1.5 s of the clock starting, as on master.

## Left out

- The bigger plan's rest (a mark checked on every read, `numberedAt` in its own file, clearing the query caches, focus pool, trip lengths and
  airport stores): needed only if two different games ever share a page. Then go back to notes/T-7920.md.
- The moment between "loaded" and its network, when old numbers can still show after a repair. The network follows directly.

Save format: no change. Player text: none. Changelog: none.

## Production files

- `trainworld/app/src/workers/demandClient.ts#submitNetwork` (and new `#forgetFigures`)
- `trainworld/app/src/workers/demandClientPublish.ts#inOrder`, `#daysOf`
- `trainworld/app/src/workers/clockClient.ts#receiveMessage`, `trainworld/app/src/workers/clock.worker.ts#*`, `trainworld/app/src/workers/protocolEdits.ts#*`
- `trainworld/app/src/game/clockFeeds.ts#attachClockFeeds`, `trainworld/app/src/game/demandFeed.ts#attachDemandFeed`
- `trainworld/app/src/game/loading.ts#gameStateIn`, `#viewFiguresIn` (deleted)
- `trainworld/app/src/map/gameDemand.ts` (deleted)
- `trainworld/app/src/map/commuterView.ts#*`, `trainworld/app/src/map/demandViews.ts#*`, `trainworld/app/src/map/cellLegs.ts#*` (imports)
- `trainworld/app/src/workers/demandKept.test.ts#*`, `trainworld/app/src/game/cityBubbles.test.ts#*`, `trainworld/docs/demand-runtime.md`

One landing, after T-7922. Opus or Astra: few lines, but a wrong condition fails without a sound. Under an hour, the game run included.
P3 by what a player gains; its use now is that it removes code T-7919 and T-7922 would otherwise build around.
