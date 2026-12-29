# Profit coloring: no freeze at each trip result

Final, 12-29. The coordinator gives it its number. Small, and after T-8335, T-8310 and T-8312: worth doing because it is one file.

## Cause

Each time trip results arrive, `demandByDay` changes, and with it `stretchMoney` (game/stretchMoney.ts): the money of every stretch of track in the network, 55-138 ms a time on her save, a few 212. While results stream in that is many times a second.

Measured in replays of her save in Profit, trips calculating: 22 times in 3.5 s, 39 in 12 s, 27 in 5.7 s. In the pan it was 73% of the time in long gaps. Placing track alone does not set it off (4 pieces, 1 run, and that one came from a result).

In her recording, results arriving fill 56 gaps, 9.9 s of 233.7 (4%), 30 of them in the eleventh minute, half of them less than 1.7 s apart. **Inferred:** that these are `stretchMoney`. The recorder stores neither the function nor the coloring. Profit fits her account and the recording, and each took 137 ms of script on average, more than `stretchMoney` alone, so part of it stays.

## What a player notices

In the Profit coloring on a big save, while trips are being calculated: a stutter several times a second becomes one short one every 3 s at most, and one when the results stop. The colors follow up to 3 s late. In the other colorings nothing changes.

## Rule

A picture of the whole network is worked out again when its inputs have settled, not at each partial result.

## Change

In game/stretchMoney.ts, about 15 lines: `stretchMoney` reads a held copy of `demandView` in place of the live one. The held copy takes the new view
- at once: when it was null or the new one is null, and when the day shown changes;
- otherwise after 0.5 s with no newer view, or 3 s after the first one waiting.

Fares, the network and train counts still count at once, as now. The hover reads the same `stretchMoney`, so tag and color agree. Nothing runs outside Profit: `stretchMoney` is worked out only when read.

Not chosen: slicing the function (340 lines, one pass over shared sums), or moving it to a worker (it needs the whole page world).

## What could break, as a player would see it

- Colors and the tag's figures up to 3 s behind the line's own panel while results come in.
- Loading another save must drop the held view: the null case does that. The test covers it.

## Tests

- New `trainworld/app/src/game/stretchMoney.test.ts`, on the held view alone, with a hand-driven clock: 20 views 0.1 s apart give one update by 3 s and one after they stop; null passes at once in both ways; a change of day passes at once.
- Command: `node trainworld/checks/ts-test.mjs <tree>/trainworld/app/src/game/stretchMoney.test.ts`, and the typecheck.
- One game run in Profit while trips calculate: count the calls of `stretchMoneyOf` against the results published. `edit-work.mjs` is not needed, the worker is untouched.

## Done when

In that run `stretchMoneyOf` runs at most once per 3 s plus once after the last result, and the colors at the end equal master's.

## From the plan check (wins over the text above)

- The test: `npm run test:ts --prefix trainworld/app src/game/stretchMoney.test.ts`; its comment cites docs/ui-map.md "Track display".
- The game run: the big save in checks/player-saves.json. If the repeated counting does not show on master in 2 runs, stop and report.

## Production files

trainworld/app/src/game/stretchMoney.ts
