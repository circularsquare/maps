# T-5266 · Rider hats in the achievement shop

**Call made mid-build, 12-29 12:08 (orchestrator, to t5266):** Both reviews are done: Neon PASS, Opus FIX 1 (notes/T-5266-review.md on master). Mend: 1) a double click on Buy buys and at once returns the hat; ignore the later clicks of a multi click (e.detail > 1), as TopBar.tsx and LinesTab.tsx do. 2) The bubble's tail uses the taller place only when the face wears one of the eight bought hats; every other face keeps today's gap between head and bubble. Then the rest of your list: typecheck, the full app tests, gates, i18n and the save checks. Pictures: try your own game once; if it can't claim cores, don't try again and don't work around it: leave a probe in scratch/t5266 that opens a game with enough points, saves the shop (light and dark) and each hat worn by riders on the map, and say how to run it; a helper runs it. Report in a few lines.

**Call made mid-build, 12-29 14:28 (orchestrator, to t5266):** Our game look passed (shop, all eight hats, save and reload, sandbox; t1826-saves.mjs passes, so your timeout was load). Two fixes from the Opus review, then it lands. 1: the shop's pictures use toDataURL (AchievementsView.tsx:82), which privacy browsers fill with noise: draw them on a canvas that is on the page, through a ref, and change achievements.css:12,17 to match. 2: the picture store in faces.ts has no limit: empty it past about 500 entries. Typecheck, the app tests you touched, gates, one screenshot of the shop. No Rust run. Report in 8 lines, Fate: done.

**Call made mid-build, 12-29 14:34 (orchestrator, to t5266):** Anita on the hats: 'hats look good lol. maybe the cowboy is a bit pointy / long at the ends. compare to a reference photo maybe.' So change the cowboy hat only: look at a photo of a real one from the front (a web page is enough; save nothing), then make the brim's ends shorter and rounder, curling up at the sides, and the crown in proportion. One enlarged picture, old beside new, at C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t5266/cowboy-before-after.png, and name it in the report.

## Calls after the check (12-29), these win over the text below

1. **Room for tall hats.** The face sprite (`map/faces.ts`, SPRITE, its centre and scale, the speech bubble's offset) grows enough that none of the eight drawings is cut off and the bubble's tail clears the tallest. A face without a hat keeps its size and place on screen.
2. **A level file**, `sim/save-levels/T-5266.level`, so that a build without the shop never drops `bought` quietly. On load the list is cleaned: known item keys only, each once.
3. **Buying and returning count as a player's edit** (`markEdited()`), so the unsaved warning and the account copy follow. The worker ignores both in a sandbox game.
4. Shares are Anita's (12-29): 3, 2.5, 2.5, 2, 1.5, 1.25, 0.75 and 0.5%, 14% of riders with all eight. The existing accessories keep theirs.
5. **Checks:** a unit test beside `game/shop.ts`, the one existing save check nearest to a header field, and one game run. Comments cite "Achievements" in `docs/ui-windows.md` and "Faces" in `docs/ui-map.md`.
6. English only at the build; translations after Anita has seen the strings.

**Simplicity first.** Is the list of bought items the simplest model that works? Yes. Achievements already record what a game earned. The only new fact is what the player chose to buy. Save that once. Work out both counters from those two lists. Nothing needs repairing after a network edit.

Anita’s 12-29 decision takes precedence over `trainworld/notes/T-5266-first-design.md:7–36` and `trainworld/notes/T-5266-points.md:57–73`. Her answer is recorded in `trainworld/notes/asks-log.jsonl:3632`.

## Points and prices

I read the achievement records directly from `artifacts/trainworld/perfbench/saves/player-typical.save` and `artifacts/trainworld/perfbench/saves/player-big.save`, the two binary files named in `trainworld/checks/player-saves.json:2–13`. The binary files have no line numbers.

| Game | Recorded steps | Old points | Proposed points | What they buy |
|---|---:|---:|---:|---|
| Typical, 50 lines | 8 | 12 | **40** | Cat ears and both 15-point hats, or a wizard hat |
| Big, 336 lines | 17 | 38 | **123** | The six cheapest hats for 115, or the crown, wizard and frog for 120 |

I started with 3, 5, 10, 15, 15, 20, 20, 25, 25, 30 for the old values 1 through 10. That gave 35 and 118. I raised Money train from 10 to 15 so the typical game can afford three hats. Both saves earned it.

| Recorded awards | Typical | Big |
|---|---:|---:|
| 3 points each | 5 | 6 |
| 5 points each | 2 | 4 |
| 10 points each | 0 | 4 |
| 15 points each | 1 | 3 |
| **Total** | **40** | **123** |

These are two real examples. I’m unsure how representative they are of everyone who plays.

### Full award table

Each tier pays separately. Keep the existing achievement names, rules and hidden status. Sources are `trainworld/notes/T-5266-points.md:9–43`, `trainworld/app/src/game/achievements.ts:49–55,113–121,160–187` and `trainworld/app/src/game/crossings.ts:24–55`.

| Achievement | Points |
|---|---:|
| Cities served · 2, 10, 25, 100 | 3, 10, 15, 25 |
| Trips per day · 1M, 10M, 100M, 300M, 1B | 3, 10, 20, 25, 30 |
| Busiest station · 500k, 1M, 2M, 5M | 5, 15, 20, 25 |
| Busiest line · 500k, 1M, 3M, 10M | 3, 5, 15, 25 |
| Over the border, Bullet train, City circles | 3 each |
| Bicontinental, Sea crossing | 5 each |
| Transit city, Grounded | 10 each |
| Money train, Bus city, Tram city, Water city, Sleeper | 15 each |
| Longest road, String of pearls, Transfers world, Yacht, trainsfan | 15 each |
| Transit paradise | 20 |
| **Hidden achievements** | |
| Trans-Andean | 10 |
| All Japan, Orient Express, The Ghan | 15 each |
| Transcontinental, Trans-Siberian, Cape to Cairo, Silk Road | 20 each |
| Renfe, Trenitalia, Taiwan Railways, Australian National | 15 each |
| Turkish State Railways, LTA, Trenes Argentinos, Keretapi Tanah Melayu | 15 each |
| British Rail, Deutsche Bahn, Korail, Kereta Api Indonesia | 15 each |
| Ferrocarriles Mexicanos, Rede Ferroviaria Federal, Russian Railways, Vietnam Railways, Philippine National Railways | 15 each |
| Japan Railways, Amtrak | 20 each |
| China Railway, Indian Railways, Grand Tour | 25 each |
| Fehmarn Belt, Øresund, Gotthard Pass, Brenner Pass | 3 each |
| Strait of Messina, Bosporus, Kanmon Strait, Seto Inland Sea | 3 each |
| Strait of Dover, Helsinki–Tallinn, Irish Sea, Strait of Gibraltar | 5 each |
| Strait of Hormuz, Bab el-Mandeb, Tsugaru Strait, Qiongzhou Strait | 5 each |
| Sunda Strait, Strait of Malacca, Palk Strait, Cook Strait | 5 each |
| Korea Strait, Bohai Strait, Taiwan Strait, Bass Strait, Straits of Florida, Darién Gap | 10 each |
| **91 steps** | **1,112** |

### Shop and riders

Cities → Achievements. Put Total points beside the medal count and a collapsible Achievement shop immediately above the achievement list. Show Unspent points inside it. Keep the leaderboard separate. Add the award value to each existing achievement hover, including empty medals. Preserve the existing Show all behavior.

Show all eight pictures, names, prices and Buy or Return buttons. Selecting a picture previews happy, tired and sad riders. Disable unaffordable purchases. No confirmation, since every purchase can be returned. No individual hide switch. Return the hat to stop using it and buy it again whenever wanted.

| Hat | Price | Share of all new faces when owned |
|---|---:|---:|
| Cat ears | 10 | 3% |
| Flower crown | 15 | 2.5% |
| Bunny ears | 15 | 2.5% |
| Conductor’s hat | 20 | 2% |
| Cowboy hat | 25 | 1.5% |
| Frog hat | 30 | 1.25% |
| Wizard hat | 40 | 0.75% |
| Gold crown | 50 | 0.5% |
| **All eight** | **205** | **14%** |

These are the proposed shares in `trainworld/notes/asks-log.jsonl:3623` converted to fixed chances. Anita liked the drawings at line 3630. I’m unsure whether she explicitly approved the shares.

Use the existing accessory roll when a face is born. Give each hat its fixed chance, leaving unowned chances unused. Keep the existing cap, bucket hat and sunglasses chances. Buying another hat never makes a favorite rarer. Existing faces finish normally. All cities use the same list. Faces off still hides everything.

## Save and purchase rules

- One optional `bought?: string[]` in the save header. Omit it when empty. Stable item keys and prices live in one shared shop table. Hat drawing and chance belong to the hat entries. Future items use the same purchase and return rules.
- Total is the sum of current values of recorded achievement keys. Unspent is `max(0, total − sum of current prices of distinct owned items)`. No cash, saved balance, transaction history or account collection.
- The clock worker accepts Buy or Return with an item key. Check the current ownership and available points there, change the list once, mark the save dirty and publish the new state. Repeated requests for an already satisfied action do nothing.
- **Later changes.** Revalue existing achievements and purchases at current rates. Keep every purchase even if costs exceed total. Show zero until earning or returning enough covers the difference. Returning removes the current price from spending. Keep published values stable where possible. An exact historic refund would require more saved facts.
- **Sandbox.** No earnings, shop or free hats. **Modded.** Earn and spend exactly what the existing local award rules allow. Worldwide reporting remains separate. `trainworld/app/src/game/achievements.ts:704–719`, `trainworld/app/src/game/achievementCounts.ts:39–40`.
- **Copy.** Carry achievements and purchases into the copy. Subsequent choices are independent. A fresh game made from a network clears both. `trainworld/app/src/game/sharedSave.ts:129–163`, `trainworld/app/src/workers/clockSaveOpen.ts:356,489`.
- **Older save.** Empty purchases, immediate credit for recorded awards. Existing quiet catch-up handles missing achievements. `trainworld/docs/ui-windows.md:97–101`.
- **Older build.** Its normal loader refuses an unfamiliar header field and preserves the save. No level increase needed. An older Community reader can discard the field when making its own copy. An empty purchase list adds no compatibility barrier. `trainworld/docs/architecture.md:978–989`, `trainworld/app/src/game/sharedSave.ts:114–118`.
- **Undo and redo.** Network edits leave earned achievements and purchases alone. Return undoes a purchase. Buy repeats it. Neither touches network history. `trainworld/app/src/workers/clock.worker.ts:713–721,814–817,1039–1048`.

## Production files

- `trainworld/app/src/game/shop.ts`
- `trainworld/app/src/game/achievements.ts`
- `trainworld/app/src/game/sharedSave.ts`
- `trainworld/app/src/workers/saveFile.ts`
- `trainworld/app/src/workers/clockState.ts`
- `trainworld/app/src/workers/clockSaveOpen.ts`
- `trainworld/app/src/workers/protocolEdits.ts`
- `trainworld/app/src/workers/protocolState.ts`
- `trainworld/app/src/workers/clockClient.ts`
- `trainworld/app/src/workers/clock.worker.ts`
- `trainworld/app/src/workers/clockMoney.ts`
- `trainworld/app/src/ui/inspector/AchievementsView.tsx`
- `trainworld/app/src/ui/achievements.css`
- `trainworld/app/src/map/riderHats.ts`
- `trainworld/app/src/map/faces.ts`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/sim/save-levels/T-5266.level`

## What changes in each file

Paths below are relative to `trainworld/app/src/`. New files have no existing line numbers.

| File and lines | Change |
|---|---|
| `game/shop.ts` (new), `game/achievements.ts:49–55,160–187,695–700` | Shared worker-safe award values by existing step key, item prices, totals and purchase rules. Check coverage against `STEP_KEYS`. |
| `workers/saveFile.ts:211–213,400–415`, `game/sharedSave.ts:54–74,114–118` | Optional list, known header field and shared-file shape check. |
| `workers/clockState.ts:340`, `workers/clockSaveOpen.ts:43,356,403,489` | Hold, write, load and clear ownership alongside achievements. |
| `workers/protocolEdits.ts:515–517`, `workers/clockClient.ts:287–289`, `workers/clock.worker.ts:1039–1048` | One shop message with explicit buy or return action. |
| `workers/protocolState.ts:149–150`, `workers/clockMoney.ts:254` | Publish ownership with achievements. |
| `ui/inspector/AchievementsView.tsx:26–30,52–58,72–95`, `ui/achievements.css:3–8` | Counters, shop, previews, buttons and award hovers. Keep the existing entrance in `ui/Achievements.tsx:58–69`. |
| `map/riderHats.ts` (new), `map/faces.ts:91–107,122–141,163–191,303,501` | Port the eight drawings from `artifacts/trainworld/scratch/t5266/hats.js:1–200`. Reuse the sprite cache and respect each drawing’s hair setting. |
| `i18n/messages/en.json:153–232`, `i18n/context.json:171–172` | English messages and translator notes. |

## Exact player text

All proposed keys below are new. Format counts in code. Wording follows `trainworld/docs/text-style.md:9–37,43–49,89–91,130–141`.

| Key | Where | Old | Proposed | Why |
|---|---|---|---|---|
| `shop.title` | Section | New | Achievement shop | Anita’s words |
| `shop.total` | Counter | New | Total points | Short label |
| `shop.totalTip` | Total hover | New | Points earned in this game | Scope |
| `shop.unspent` | Counter | New | Unspent points | Anita’s words |
| `shop.unspentTip` | Balance hover | New | Points left to spend in this game | Scope |
| `shop.points` | Price and award hover | New | `{n, plural, one {# point} other {# points}}` | Existing plural pattern |
| `shop.buy` | Button | New | Buy | Action |
| `shop.return` | Button | New | Return | Action |
| `shop.short` | Disabled Buy hover | New | Not enough points | State |
| `shop.preview` | Picture hover | New | Riders in all cities can wear this hat. | Scope |
| `shop.returnTip` | Return hover | New | Return this hat to get the points back. | Consequence |
| `shop.cat` | Item | New | Cat ears | Drawing name |
| `shop.flower` | Item | New | Flower crown | Drawing name |
| `shop.bunny` | Item | New | Bunny ears | Drawing name |
| `shop.conductor` | Item | New | Conductor’s hat | Drawing name |
| `shop.cowboy` | Item | New | Cowboy hat | Drawing name |
| `shop.frog` | Item | New | Frog hat | Drawing name |
| `shop.wizard` | Item | New | Wizard hat | Drawing name |
| `shop.crown` | Item | New | Gold crown | Drawing name |
| T-5266 | Changelog | New | you can spend achievement points on hats for riders and return them for points | Present tense, lowercase |

## Landings and done when

**One landing, two lines of work.** `achievements` owns the values, purchases, save and shop. `map-look` owns the drawings and face selection (`trainworld/LINES.md:66,73`). Estimate 300–400 added production lines plus about 200 already drawn, before translations. Ship all eight together.

**Tests.** Check all 91 keys, both measured totals, exact-price purchases, insufficient points, repeated clicks, returns, repricing below zero, copies, fresh games, older headers and sandbox/modded rules. Check fixed chances with controlled rolls. Exercise the applicable existing save checks. No new standing check.

**Done when** `npm run check` in `trainworld/app` passes and one current-build game run demonstrates buying, returning, saving, reopening, network undo/redo, unchanged cash and hats on moving faces. Inspect all previews, speech bubbles and Faces off in that run. No benchmarks. `trainworld/CLAUDE.md:114–125,132–139`.

Update `trainworld/docs/ui-windows.md:75–101`, `trainworld/docs/ui-map.md:874–893` and `trainworld/docs/architecture.md:978–989`. Add `trainworld/wiki/achievement-shop.md`, link it from `trainworld/wiki/index.md:5–12` and rebuild `wiki/read/` following `trainworld/wiki/RULES.md:3–22`. Record the changelog item under `trainworld/docs/changelog-style.md:8–16`. Review English before translations.

Read-only review complete. No files changed, game runs or benchmarks performed.

VERDICT: PASS — save only the bought item keys, calculate both counters from current values, and choose hats when faces are born.
