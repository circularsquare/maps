# Is there room to raise running costs or upkeep? (12-28)

**Call made mid-build, 12-28 21:24 (orchestrator, to t8182):** Opus's review: PASS, no findings. Now the last steps. (1) Rebase the tree onto master (agent-tree.mjs rebase). (2) The changelog, two items without a dollar sign: 'trains cost 50 cents more per car-km to run', area fares, note 'maglev doesn't change', task T-8182; and 'monorail cars hold 130 riders', task T-8137, only if the monorail is already named in a changelog of a released version, else none (new modes come as one item). If changelog.py is refused again, don't try another spelling: name it in the report. (3) agent_cargo.py test --full, the WASM, npm --prefix trainworld/app run check, app tests, gates. The computer is full: the full run waits for its cores, let it. Report the counts and end with Fate: done.

**Checked 12-28 (notes/T-8182-check.md, Check 1, pass with four fixes): its item 6 is part of this plan.** T-8137 (a monorail car holds 130 riders, notes/T-8137-plan.md) goes in the same run: both change `params.rs` and the generated tables once.

Anita, 12-28: "im wondering if theres room to increase running cost or upkeep slightly tho since i feel like theyre maybe a bit unrealistically low.
[...] im wondering if it took any like unprofitable saves (or really cloes to unprofitable ones) and turned them to profitable."
Worked out from T-8004's saved runs (six player games; A = 0.5's rules, C = 0.6's), no game run: `artifacts/trainworld/scratch/t7581/running-costs/settings.py`.
Riders don't react to costs, so only money moves. Domestic long trips are a sixth low in C (T-8086).

**Lines at a loss** (Italy, US, Lisbon, Asia, typical, big):

| Setting | Each save | All | Network profit against C |
|---|---|---|---|
| 0.5 (A) | 0, 0, 15, 8, 10, 67 | 100 | |
| 0.6 now (C) | 0, 0, 15, 8, 9, 23 | 55 | |
| $0.50 more a car-km, all trains | 0, 0, 15, 9, 10, 29 | 63 | -4% to -9% |
| $1 more a car-km | 0, 0, 15, 10, 11, 33 | 69 | -7% to -17% |
| running costs +20% | 0, 0, 21, 10, 10, 35 | 76 | -4% to -15% |
| running costs +50% | 1, 0, 27, 11, 14, 50 | 103 | -9% to -38% |
| $2 more a train-km | 0, 0, 15, 8, 10, 36 | 69 | -2% to -7% |
| wear $100 a train-km (from $50) | 0, 0, 15, 8, 9, 27 | 59 | -1% to -2% |

- No whole save was at a loss in A. Lines were: 44 of the big save's came out of it, all but two in Egypt, Palestine, Lebanon and Jordan. For 42 of the 44 upkeep
  following the country's income is enough by itself (0.26 to 0.32 there). In the other five saves the count went from 33 to 32.
- 20 lines were within 10% of their fares above zero in A; 18 of them earn more in C.
- Against real: running and upkeep together come to $3.70 to $4.80 a car-km at US prices ($7.50 in the big save, whose trains are 3 cars), and
  about $2.60 on the typical save at Japan's prices. Real: $3.50 to $6 for cheap operators, Tokyo Metro 5.9, New York 11 (research/running-costs.md).

**Decided:** $0.50 more a car-km for every train type but maglev (train, intercity and tram $2.50, metro and high speed as they compare today: $3 and $3.50, monorail
$2.50, rubber-tired metro $4). By the car, because quiet lines run short trains: 12% more on 2 cars, 20% on 8. Not flat upkeep, which quiet lines pay most.
Metro stays $0.50 above Train (hers, 12-28). Maglev, cabins, buses and boats stay. **Anita, 12-28: "ok we can try 50 cent per car km iguess."**

## Plan
**The rule:** every train type but maglev pays $0.50 more a car-km. The train-km part, wear, country prices, cabins, boats, buses and maglev stay.
1. `sim/src/track/params.rs`, `run_car_km`: train, intercity, tram, monorail 2 to 2.5; metro 2.5 to 3; high speed 3 to 3.5; rubber-tired metro 3.5 to 4. Everything
   else reads these rows (`money.rs` `run_costs`, `runningCost.ts` `wearShare`, the hovers in `format.ts`). `trackSpecs.ts` is generated.
2. **Expected results that change, approved by this plan:** `blueprint_tests.rs:599` (4, 2.5); the rows of `fleet_tests.rs:604`; money totals in other tests that follow
   from the new rate, each listed old and new. `moneyRules.test.ts:219` states its own rate and stays.
3. Docs: `docs/track-and-service.md` 1165, 2772 to 2777 (a 4-car train $14 a train-km, 9 cars $26.50, 12 cars $34; high speed $5 and $3.50) and 3153; the tables in
   docs that give metro, tram, monorail or rubber-tired metro's rate; the wiki pages that give a rate.
4. Changelog, one raw item: "trains cost $0.50 more per car-km to run". Its note says maglev doesn't change. Strings: the hovers show the new figures, no wording changes.
5. Check: Rust tests, typecheck, one screenshot of the train length hover. Then the profit of the typical and the big save against the table above (typical
   about -6%, big about -4%), by the way T-8004 ran them.

**Old games:** the new rate applies from loading on, as with any price change. **Done when** the figures above show in the game and the two saves land within 1 point.
**Order:** `params.rs` is also in T-8181. Whichever is second rebases.
