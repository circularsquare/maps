# Is there room to raise running costs or upkeep? (12-28)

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

**Proposal:** $0.50 more a car-km for every train type but maglev (train, intercity and tram $2.50, metro and high speed as they compare today: $3 and $3.50, monorail
$2.50, rubber-tired metro $4). By the car, because quiet lines run short trains: 12% more on 2 cars, 20% on 8. Not flat upkeep, which quiet lines pay most.
Metro stays $0.50 above Train (hers, 12-28). Maglev, cabins, buses and boats stay. Not decided: waits for her.
