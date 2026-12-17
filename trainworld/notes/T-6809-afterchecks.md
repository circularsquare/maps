# T-6809 after-checks (12-17)

Run: rebuildq t6809-ph-plan then t6809-ph-rebuild, batch 20261217-092114: 12 of 12 rows shipped, 0 parked; ceb-ph
solved at 5 km; the run's own freeze passed (108 s, the T-6802 refresh step working), freeze 20261217-103605, master
synced 15048db67.

## Fit board, PH (before = the live row of 12-17 12:31 UTC, with cut)
| | with cut | 5 km no cut | change |
|---|---|---|---|
| trips per person | 2.576 | 2.567 | -0.3% (flat, as planned) |
| far share | 0.176 | 0.146 | plan said 0.13-0.14; above the 0.132 miss line, not held |
| between per 100 | 3.81 | 2.94 | -23% (plan said 2.2-2.7) |

Neither of the plan's surprises: between did not rise, far stayed above 0.132. Accepted by the freeze (reach 5, packs
reach 5).

## Plan section 6
- admin_totals shipped PH: 108.85M in the packs against 109.03M in the units; 562 of 563 units of 50,000+ within
  0.80-1.25x, median 1.00x; lowest Indanan (Sulu) 0.79x.
- zone_origins: PHL rows at 3 km (Sibalom) and 0 km (Calbayog), none over 25 km.
- state_gaps PHL: 1 unit in no row, 0 with 1,000+ people outside packs.
- Airports (air.py for PH): no PH rows in airport_passengers.csv, so no staff ratio; jobs within 3 km are the cities
  around them (Manila NAIA 243,553, Cebu 118,774, Clark 92,625, Davao 74,249).
