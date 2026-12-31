# T-8586 plan: half of maglev's running cost follows the country's income

Written 12-31 against master 0fb6be5de. Read only; nothing was built or run in the game. Figures: `load` in a scratch script that copies the
rules of `income.ts`, `fareDefault.ts` (`startNodesAt`) and `fareCurve.ts` (`breakEvenLoad`). The builder checks them in the Modes window.

Anita, 12-31: "uh... the cost can just be raised right? i think we can maybe partly scale it? but have roughly half be fixed? idk". This replaces
her 12-24 "hm special casing maglev is a bit awkward but sure" (all of it fixed; notes/T-7581.md, decisions table).

## 1. The rule

**Half of a maglev's running cost is the same in every country, and the other half follows the country's income as other trains' does.**

- Factor on the list price (US$10 a train-km plus US$5 a car-km): `0.5 + 0.5 x runScale(country)`. US 1, Japan 0.815, China 0.695, India 0.585.
- **One source:** a number on the type's row in `params.rs`, `run_fixed`, "the share of its running cost that is the same in every country":
  0.5 for maglev, 0 for the other eleven. It replaces the yes/no `run_world_prices`. It is generated into `trackSpecs.ts` as `runFixed`.
- **One reader:** `lineRunFactorOf` (income.ts) returns `fixed + (1 - fixed) x runFactorOf(shares, countryOf)`. For a line across a border this is the
  same as halving country by country, because the mean is linear. With 0 it gives `runFactorOf`'s own figure to the bit, so no other train moves.
- Nothing simpler: keeping the yes/no and writing 0.5 in `income.ts` is a line shorter, but a column called "world prices" would then mean "half world
  prices". Fixing the train-km part and scaling the car-km part is not half (10 against 50 on a 10-car train).
- Track rules: none added or removed. Goals: none touched.

## Every reader today

| Reader (file:line on master) | What it feeds | Change |
|---|---|---|
| `workers/clockMoney.ts:145` `regionLines` | the money really charged, by region; divides wear by the same factor, so wear per km stays | none, through `lineRunFactorOf` |
| `game/regionMoney.ts:44` `lineRunFactor` | the page's factor for a line | none, same |
| `game/profitEstimate.ts:44` | profit in the line panel, Lines tab, edit note | none, through `lineRunFactor` |
| `game/stretchMoney.ts:96` | the Profit track display (its cache key holds the factor) | none, same |
| `ui/inspector/LineInspector.tsx:416` | train length hover, "Running costs on this line: 0.70x" | none. It now appears for maglev outside the US, since the factor is no longer 1 |
| `game/pointsRules.ts:169` `coverLine` | points: fares over running cost, at most 1 | none, same |
| `game/modeFigures.ts:138` | Modes window, Load to break even | none, same |
| `game/modeFigures.ts:55, 70, 177` | the hover on maglev's Running cost in the Modes window | reads `runFixed`; new text |
| `sim/src/app_tables.rs:94` | writes `trackSpecs.ts` | writes `runFixed` |
| `game/moneyRules.test.ts:239` | the test | new figure |
| `debugProbes.ts:100` | `lineRunFactor` for checks | none |

Prices before the country's factor, unchanged: the Money tab's maglev car hover (`MoneyTab.tsx:255`), the Running cost column. The Rust side only stores the
column: `line_run_rates` gives list prices and knows no countries. `runningCost.ts` `wearShare` uses list prices on both sides and doesn't change.

## 2. Load to break even at the starting fare

Trips of 200 km, 10 cars, a new game's fares with the 1.25x maglev (and high speed) fare, no upkeep, as the Modes window counts it.

| Country | Fare, 200 km | Maglev today | **Half** | Fully scaled | High speed today |
|---|---|---|---|---|---|
| Luxembourg | $66.39 | 18% | **21%** | 23% | 11% |
| US | $52.50 | 23% | **23%** | 23% | 11% |
| Germany | $43.24 | 28% | **25%** | 23% | 11% |
| Korea | $33.90 | 35% | **29%** | 22% | 11% |
| Japan | $32.58 | 37% | **30%** | 23% | 11% |
| China | $20.72 | 58% | **40%** | 23% | 11% |
| Brazil | $18.07 | 66% | **44%** | 23% | 11% |
| Indonesia | $12.76 | 94% | **58%** | 23% | 11% |
| India | $9.14 | 131% | **77%** | 22% | 11% |
| Kenya | $8.67 | 138% | **80%** | 22% | 11% |
| Nigeria | $7.23 | 166% | **95%** | 23% | 11% |

- Japan, China and India were given as 36, 57 and 134% in the question to her. Those divided the US's figure by the scale; these use the round fares the
  game charges. The Modes window shows 10 and 100 km trips: at 100 km, half gives US 22, Japan 29, China 38, India 74, Nigeria 90%.
- **Half leaves no country over 100%** (today 74 of 239 are). Nigeria's 95% is the ceiling: 37 countries sit at the game's income floor. But 76 countries still
  need more than 60%, so a maglev there makes money only when it is really busy.
- **Raising the fare** (Money tab, maglev fare, 1.25x to at most 5x) to break even at 60% full:

| | Half | Today |
|---|---|---|
| China | no raise needed | no raise needed |
| Brazil | no raise needed | 1.39x, $18 to $20 |
| India | 1.62x, $9.14 to $11.70 | 2.81x, to $20 |
| Nigeria | 2.01x, $7.23 to $11.40 | 3.57x, to $20 |

  A raise loses riders: in India $2.56 more weighs about 26 minutes on a 200 km trip, and today's $10.86 more about 110 minutes. So "just raise the fare"
  works at half and hardly works today.
- **Richer than the US** (10 countries: Monaco, Liechtenstein, Luxembourg, Bermuda, Ireland, Switzerland, Cayman Islands, Iceland, Singapore, Norway): the scaled half goes above
  the list price, so maglev costs 2 to 14% more there than today (Monaco 40%, Liechtenstein 28%). Other trains already do this in full (Luxembourg 1.28x). Fares
  there are higher too, so the load stays under the US's. No cap: a cap would be a second rule for a load of 21 against 18%.

**What argues against half** (for the orchestrator to weigh; the plan builds half, as she said):
- Fully scaled is one rule for every train, removes the exception, its hover and its wiki sentence, and maglev still needs twice high speed's load everywhere.
- For half: her words; her 12-24 doubt that maglev's cost is mostly wages; and "start it really bad / really expensive and buff it later maybe".
- If she changes her mind, it is one number in one row (0 is fully scaled, and then the hover goes too). 0.6 fixed puts 40 countries over 100%; 0.4 gives India 66%.

## 3. Saves, points and prices

- **Saves:** nothing to convert. Maglev is new in 0.6, so no player has a line. The factor isn't saved: a test save on 8800 with a maglev charges the new rate from
  loading on, and its past days keep what they were charged.
- **Credit price:** the game has none. "Credit" is not a word in the game, the docs' money sections or the wiki, and line 3042 is what trains pay towards
  upkeep. The two nearest things follow by themselves: **points** (a maglev line whose fares don't cover its running cost earns part of its points, so in poorer
  countries it earns more than today) and the **loan** limit, which reads the profit of past days.
- **Upkeep:** unchanged, maglev's US$10 a km towards track too.
- **Forecasts:** riders don't react to running costs, so trips and riders don't move.

## 4. Texts

| Where | Old | New |
|---|---|---|
| Modes window, hover on maglev's Running cost | The same in every country | Only half scales with country's income |
| wiki, train-length-and-cars | Maglev is the exception: it costs the same everywhere. | Maglev is the exception: only half its cost goes down this way, and the other half is the same everywhere. |
| docs, ui-building.md, the Modes window | Maglev's running cost stays the same worldwide. | Half of maglev's running cost does; the other half is the same worldwide. |
| docs, track-and-service.md, Running cost | Maglev trains pay US$10 per train-km plus US$5 per car-km worldwide. | Maglev trains pay US$10 per train-km plus US$5 per car-km. |
| same, next paragraph | **Other running costs follow the country** | **Running costs follow the country**; and after the scale's figures: "Half of maglev's follows (`run_fixed`, params.rs): China 0.70x, India 0.59x." |

- The hover copies the words of the globe's own hover, "Scales with country's income". It is the only string a player reads that changes, and it needs her look. It
  replaces item 18 in `notes/new-text-2026-12-30.md`, which she is reviewing now ("The same in every country").
- The key's meaning changes, so it gets a new name, `modesSheet.halfScales`, with a note in `context.json`. The old one goes with `l10n.mjs drop modesSheet.worldPrices`, which takes its 15 translations
  out too. The new string needs translating before the cut, with `sideSwitch.ask`.
- **Changelog: none.** No item states maglev's cost by country (checked `changelog/next.json`; one item's note says "maglev doesn't change", about the 50 cents, still true).

## What the player will see

In countries poorer than the US a maglev line costs less to run (China 30% less, India 41% less) and its Load to break even in the Modes window drops. The
train length hover on such a line adds "Running costs on this line: 0.70x", as other trains' does.

## Not asked for

- The Money tab's Running trains hover says "Running costs in Mexico: 0.39x", which is not maglev's factor. That is so today too. Left alone.

## 5. The change

1. `params.rs`: the column on `TrainSpec` and its twelve rows; a comment saying what the share is. `app_tables.rs`: the field's name. Then
   `agent_cargo.py test write_track_specs --ignored` writes `trackSpecs.ts`.
2. `income.ts` `lineRunFactorOf`: the formula above, with a doc comment saying the rule; the comment over `RUN_E` says maglev's half.
3. `modeFigures.ts`: `trainRow` and `busRow` carry `runFixed`; the Running cost cell shows the hover where it is over 0.
4. The strings and texts in section 4, then `wiki_build.py`.

**Expected result that changes, approved by this plan:** `moneyRules.test.ts`, maglev in India: old 1, new 0.585 (within 1e-9), message "half of maglev's
running cost uses local prices". The train case beside it keeps its exact comparison. No Rust figure changes; `track_specs_file_is_current` passes once the file is
written again. A search of `checks/` and the other tests found no maglev running cost.

- **Edit time:** one multiplication more a line. No scan, cache or save work. **Derived state:** none new. **Stops and waypoints:** not touched.
- **Done when:** the Rust table test, `moneyRules.test.ts`, the typecheck and `checks/i18n.mjs` pass (but for `sideSwitch.ask`, red on master), and one screenshot of the Modes
  window's cost table with the Money tab on India shows maglev at about 74% for 100 km trips, high speed as on master. No benchmark, no figure diff.
- **Estimate:** 25 minutes in the tree, most of it the Rust test and the WASM for the typecheck (like T-8506 and T-8182), one landing. Builder: Claude Sonnet or Gemini Neon.

## Deletes

- `run_world_prices` / `runWorldPrices` (params.rs, app_tables.rs, trackSpecs.ts, modeFigures.ts, income.ts)
- `modesSheet.worldPrices` in `en.json`, `context.json` and the 15 languages' `messages/` and `sources/`

## Production files

- trainworld/sim/src/track/params.rs#TrainSpec#TRAIN#HIGH_SPEED#TRAM#MONORAIL#METRO#INTERCITY#SMALL_BOAT#MEDIUM_BOAT#LARGE_BOAT#RUBBER_TYRED#CABIN#MAGLEV
- trainworld/sim/src/app_tables.rs#render_ts
- trainworld/app/src/game/trackSpecs.ts#TRAIN_TYPES
- trainworld/app/src/game/income.ts#runScale#lineRunFactorOf
- trainworld/app/src/game/modeFigures.ts#trainRow#busRow#modeFigures
- trainworld/app/src/game/moneyRules.test.ts#*
- trainworld/app/src/i18n/messages/en.json
- trainworld/app/src/i18n/context.json
- trainworld/app/src/i18n/messages/ar.json
- trainworld/app/src/i18n/messages/ca.json
- trainworld/app/src/i18n/messages/de.json
- trainworld/app/src/i18n/messages/es.json
- trainworld/app/src/i18n/messages/fr.json
- trainworld/app/src/i18n/messages/id.json
- trainworld/app/src/i18n/messages/it.json
- trainworld/app/src/i18n/messages/ja.json
- trainworld/app/src/i18n/messages/ko.json
- trainworld/app/src/i18n/messages/pl.json
- trainworld/app/src/i18n/messages/pt.json
- trainworld/app/src/i18n/messages/ru.json
- trainworld/app/src/i18n/messages/tr.json
- trainworld/app/src/i18n/messages/zh-Hans.json
- trainworld/app/src/i18n/messages/zh-TW.json
- trainworld/app/src/i18n/sources/ar.json
- trainworld/app/src/i18n/sources/ca.json
- trainworld/app/src/i18n/sources/de.json
- trainworld/app/src/i18n/sources/es.json
- trainworld/app/src/i18n/sources/fr.json
- trainworld/app/src/i18n/sources/id.json
- trainworld/app/src/i18n/sources/it.json
- trainworld/app/src/i18n/sources/ja.json
- trainworld/app/src/i18n/sources/ko.json
- trainworld/app/src/i18n/sources/pl.json
- trainworld/app/src/i18n/sources/pt.json
- trainworld/app/src/i18n/sources/ru.json
- trainworld/app/src/i18n/sources/tr.json
- trainworld/app/src/i18n/sources/zh-Hans.json
- trainworld/app/src/i18n/sources/zh-TW.json
- trainworld/docs/track-and-service.md
- trainworld/docs/ui-building.md
- trainworld/wiki/train-length-and-cars.md
- trainworld/wiki/read/train-length-and-cars.md

VERDICT: simplest for half. Fully scaled would be simpler still (it deletes the column), but it isn't what she said.
