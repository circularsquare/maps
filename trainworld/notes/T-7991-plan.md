# T-7991: monorail cars are counted as their own in the app

New modes, landing 10 (monorail). After T-7927. Written 12-27 by reading T-7927's tree (1146c2fbe), nothing run, not checked yet.

**What is wrong.** The simulation keeps monorail cars apart (`FLEET_ROWS` 8, US$3M each), buys and charges them rightly, and the save holds them. The money state the page gets leaves that count out, so the page reads the ordinary cars' for a monorail line (game/fleets.ts `RAIL_FLEETS`, 8: "cars"). A player on the next rules sees: a schedule step priced at US$2.5M a car where US$3M is charged, or "uses spare cars" where cars are bought; and no row for monorail cars in the Money tab. Nothing in published play, which has no monorail.

**The rule: the page gets every pool's counts as the simulation lists them, by fleet number, and a pool is one row of one table.** Today a new pool needs two new fields named by hand in three files, which is how the monorail's was missed. The cable car's (T-7883, number 9) would be next.

## Steps

1. protocolState.ts: `fleets: number[]` and `fleetsNeeded: number[]`, by fleet number, in place of the 16 fields `fleet`, `carsNeeded`, `fleetFast` ... `tramsNeeded`. clockMoney.ts `moneyState()` sends `[...a.fleets()]` and `[...a.fleet_needed()]`. `tramPrice` goes too: fleets.ts reads the row.
2. game/fleets.ts: each row of `TABLE` holds its fleet number, its mode and its price; `fleetStock` reads the two lists by that number. New row `monorailCars`: 8, mode "train", `TRAIN_TYPES.monorail.carPrice`; in `FLEETS` after `tramCars`. `RAIL_FLEETS` says 8: "monorailCars", and its comment about the missing count goes. It stays a full record, so the typecheck asks for a line when a type brings a new pool.
3. game/boats.ts:28-33 and game/buses.ts:22-25 (`boatStock`, `busStock`) take their counts from the lists by fleet number.
4. ui/MoneyTab.tsx: :49 and :407 (buses or boats owned or needed) and `artHeld` ask `fleetStock`; `fleetCostTip` gets `monorailCars`, its running cost from the monorail's row.
5. Not touched: the save's header (`FLEET_FIELDS` in saveFile.ts has all nine already) and demandCache.ts, which reads the header.

Derived state: none new, two lists in place of 16 numbers. Edit time: the same two calls.

## Strings for Anita's review

- `moneyTab.fleetName`: new option "Monorail cars"
- `moneyTab.monorailCarTip` (new): "A monorail car costs {price}. Running costs {rule}. Monorail lines use only these." (the tram car's sentence)

Changelog: none, it is 0.6's text.

## Test and run

- One case in a new game/fleets.test.ts: with 5 ordinary cars spare and no monorail cars, a monorail line's stock is 0 owned at US$3M; and every fleet number the simulation lists has a row (`FLEET_FIELDS.length` against the table).
- Typecheck, which finds every reader of the old fields. Test files that build a money state follow.
- One game run on `?channel=next`: build a monorail line, raise its trains by one: the price in the hover is what the cash drops by, and the Money tab has the row. One screenshot of the Money tab. Then a typical save in published play: the Money tab as on master.
- Budget row: App logic. No Rust change, no benchmark.

## Production files

- `trainworld/app/src/workers/protocolState.ts#*`
- `trainworld/app/src/workers/clockMoney.ts#moneyState`
- `trainworld/app/src/game/fleets.ts#*`
- `trainworld/app/src/game/fleets.test.ts` (new)
- `trainworld/app/src/game/boats.ts#boatStock`
- `trainworld/app/src/game/buses.ts#busStock`
- `trainworld/app/src/ui/MoneyTab.tsx#*`
- `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`

About 90 lines, 35 minutes, Sonnet. Beside T-7928 and T-7930; T-7984 shares only the two text files.

**Done when** a monorail line's schedule hover names the price that is charged, the Money tab counts monorail cars in a row of their own, and published play reads as on master.

## Fixes from the check (T-7991-check.md, 12-27; they win over the text above)

1. The fleet numbers stand once, in `FLEET_ROWS` (game/fleets.ts). boats.ts and buses.ts keep no numbers of their own: `boatStock` and `busStock` go through `fleetStock`, or fleets.ts exports one function for each. Don't leave a second map in either file.
2. `game/fleets.test.ts` cites the heading "Trains and lines" in docs/track-and-service.md at its top (or the section on car pools there, if it has one of its own by then).
3. Dropping `tramPrice` also drops the `TRAIN_TYPES` import it needed in clockMoney.ts.
4. Order: doesn't wait for the long trips switch after all. Tree t7790 changes other lines of en.json and context.json (marketTrip.*, purposes.*); leave those lines and their neighbours alone. It lands before T-7930, which adds the boats' keys to fleets.ts after it.
5. A string with one option per kind (`moneyTab.fleetName` and the like) needs the new option in all 15 other languages too, or checks/i18n.mjs refuses them: run it.
