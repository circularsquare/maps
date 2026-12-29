## Hats for riders

Zoom in on a busy station and watch the riders disembark. One of them has cat ears. The next one has a little conductor’s hat. Even the tired ones get to wear them.

**Where you buy them**

Open Finances and expand “Hats for riders” at the bottom. Each hat has a picture of a rider wearing it and a price. You can see all the hats from the start.

Click a hat to see it on a happy, tired and sad rider. Buy it once and riders in every city in that game can wear it.

**What you can buy**

| Hat | Price |
|---|---:|
| Cat ears | $15B |
| Flower crown | $25B |
| Bunny ears | $40B |
| Conductor’s hat | $60B |
| Cowboy hat | $90B |
| Frog hat | $120B |
| Wizard hat | $200B |
| Gold crown | $400B |

**Why these prices**

I measured the big save with 103 cities and 336 lines. It has $858B in cash and earned an average of $3.40B per day over its last seven complete days, after running costs and upkeep.

Cat ears cost about four days of profit. The gold crown costs about 118 days. Buying everything costs $950B, a little more than that player has saved up.

**Who wears them**

About one in four of the little faces that rise from platforms wears a hat you bought. Each hat you have turned on is equally likely. The other faces look as they do now.

You can turn individual hats off and back on for free. In sandbox games you can use them all for free.

Riders keep their expressions. You can still tell when they’ve waited too long or the last train was full. Hats have no effect on trips, fares or points.

**What it costs to draw**

Even on the busiest map there are at most 36 faces at once. About nine would wear your hats. The game already draws hats as part of the face, so there needn’t be any more pictures drawn each frame. It would keep a few more pictures in memory. I haven’t measured how much.

**What the game says**

* “Hats for riders”
* “Buy cat ears for $15B?”
* “Buy” and “Cancel”
* “Not enough money”
* “Show cat ears”
* “Riders in all cities can wear these.”

**The smallest version I’d ship**

Just cat ears for $15B, with a picture, a purchase button and a way to turn them off. Seeing a whole trainful of tired riders disembark with the occasional pair of pink ears is already fun.

**Ask Anita:** Do you want to start with cat ears alone or all eight hats?

--- for the orchestrator

**Simplicity review: PASS.** Store the purchased hats and whether each is enabled once per save. Pick a hat when a face is born. No rider identities, city assignments, station ownership or repair after network edits.

**Evidence**

* `trainworld/TASKS.md:256-258` gives Anita’s idea and goal. It names no notes. `trainworld/notes/T-6600-plan.md:155` records that the design needs her approval.
* `trainworld/checks/player-saves.json:8-13` and `trainworld/notes/T-7590.md:22` identify the big save.
* Read `artifacts/trainworld/perfbench/saves/player-big.save` directly. Ledger days 2299 through 2305 average $3,398.49M profit. Day 2305 alone earned $2,945.08M. Cash was $858,169.41M. Binary save, so no source line numbers.
* `trainworld/app/src/game/loan.ts:50-61` defines the seven complete days and profit calculation.
* `trainworld/notes/T-7995.md:252-255` independently reports $2,942.4M for its big save run. The small difference from the saved day is immaterial for pricing. I’m unsure of its precise cause.
* `trainworld/docs/ui-map.md:874-893` and `trainworld/app/src/map/stationLife.ts:273-276,296-305` establish the zoom, display setting and face counts.
* `trainworld/app/src/map/faces.ts:18-20,33-35,92-107,122-141,184-191,303,501,578-584` already supports random accessories, 64 pixel pictures, cached appearances and a single draw per face. Keep the existing free caps, bucket hats and sunglasses.
* `trainworld/app/src/i18n/messages/en.json:894,2335` confirms “Finances” and “Faces”. Wording follows `trainworld/docs/text-style.md:23-30,59-63,89-91,130-141`.

**Landing 1, 90 minutes.** Cat ears, preview, purchase, display and persistence.

* `trainworld/app/src/ui/MoneyTab.tsx:372-377,467` for the shop below loans.
* `trainworld/app/src/workers/clock.worker.ts:626` and `trainworld/app/src/workers/protocolEdits.ts:539` for the money action. Validate ownership and available cash together. Charge once. Keep purchases separate from operating profit.
* `trainworld/app/src/workers/saveFile.ts:145-158,403` and `trainworld/app/src/workers/clockSaveOpen.ts:43,356` for persistence. One optional table keyed by hat, with each owned hat either on or off. Missing means unowned. Old saves start empty.
* `trainworld/app/src/map/faces.ts:122-141,163-191,303` for selection and art. Use the existing picture cache. Check purchase, insufficient cash, repeat clicks, reload and Faces off.

**Landing 2, 75 minutes.** Add the other seven drawings and prices in the same shop. Check all eight at actual map size, especially speech bubbles and tired faces. No second save change.

The estimates are provisional. No files changed, game runs or benchmarks performed.
