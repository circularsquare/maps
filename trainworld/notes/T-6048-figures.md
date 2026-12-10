# T-6048 figures: Japan's resort towns in a day's trips (szo, osa)

Before: the market packs in data/work/pre-T6048 (before the 13:22 market-only join) with market-rows.json at
e1fab8a3e. After: data/packs at 14:05 with market-rows.json at 49f0368bc. Registry and attractions are the same
in both. The only market-file changes are `tw_beta` (29 packs) and `air_direct` (one more far airport, 9573).

## Method
Pack totals: `trip_bands --json --day <day>` (resident one-way trips a day, every kind), built from the main
tree's sim (13:02) into a scratch target. Zones: a scratch tool on the sim crate calling the game's own
`selection_all_day` for each zone's 600 m sites (all five periods), the market composed as trip_bands composes
it. A third run, the after files with `tw_beta` taken out, splits tourism from everything else.

## Shizuoka pack (szo): Atami is zone 202 (cell [10, 2])

| day | pack before | pack after | change | tourism / other | pack's longer trips |
|---|---|---|---|---|---|
| weekday | 7,095,671 | 7,095,671 | 0 | 0 / 0 | 317,731 -> 317,731 |
| Saturday | 5,756,376 | 5,798,278 | +0.73% | +41,902 / 0 | 575,970 -> 617,872 (+7.3%) |
| Sunday | 4,687,713 | 4,724,408 | +0.78% | +36,695 / 0 | 504,400 -> 541,095 (+7.3%) |
| average | 6,560,349 | 6,571,577 | +0.17% | +11,228 / 0 | 381,289 -> 392,517 (+2.9%) |

Atami's zone, longer trips starting there / ending there:

| day | starts | ends |
|---|---|---|
| weekday | 871 -> 871 | 6,311 -> 6,311 |
| Saturday | 2,318 -> 2,340 (+0.9%) | 16,438 -> 16,503 (+0.4%) |
| Sunday | 2,030 -> 2,049 (+0.9%) | 14,395 -> 14,452 (+0.4%) |
| average | 1,243 -> 1,249 (+0.5%) | 8,913 -> 8,930 (+0.2%) |

Top 3 zones by change (longer trips starting + ending), Saturday; Sunday is the same in percent:
- 155, cell [8, 0], about Izu-Nagaoka: 7,806 -> 11,597 (+48.6%)
- 179, cell [10, -1], Ito: 7,479 -> 11,102 (+48.4%)
- 157, cell [8, 1], north of 155: 6,634 -> 9,516 (+43.5%)

On the average day the same three gain +19.4%, +19.3% and +17.4%.

## Osaka pack (osa): Kinosaki Onsen is zone 454 (cell [-11, 17])

| day | pack before | pack after | change | tourism / other | pack's longer trips |
|---|---|---|---|---|---|
| weekday | 34,123,586 | 34,123,586 | 0 | 0 / 0 | 1,541,351 -> 1,541,351 |
| Saturday | 29,571,560 | 29,601,716 | +0.10% | +30,156 / 0 | 3,123,693 -> 3,153,848 (+0.97%) |
| Sunday | 24,490,606 | 24,517,015 | +0.11% | +26,409 / 0 | 2,735,541 -> 2,761,950 (+0.97%) |
| average | 32,097,158 | 32,105,238 | +0.03% | +8,081 / 0 | 1,937,998 -> 1,946,079 (+0.42%) |

Kinosaki's zone, longer trips starting there / ending there:

| day | starts | ends |
|---|---|---|
| weekday | 158 -> 158 | 1,212 -> 1,212 |
| Saturday | 287 -> 425 (+48%) | 2,166 -> 3,200 (+48%) |
| Sunday | 251 -> 372 (+48%) | 1,897 -> 2,802 (+48%) |
| average | 190 -> 227 (+19%) | 1,446 -> 1,723 (+19%) |

Top 3 zones by change, Saturday (Sunday is the same in percent):
- 463, cell [-5, 15], Amanohashidate: 3,911 -> 5,756 (+47.2%)
- 411, cell [-10, 14], Izushi: 2,731 -> 4,027 (+47.4%)
- 454, Kinosaki: 2,453 -> 3,624 (+47.7%)

## What looks odd
- **Atami barely moves.** Its zone was already at full touristiness from its attractions. The scale is
  logarithmic from 3 to 30 visits a resident a year and capped at 1. The resort figure puts Atami at
  4.5 million visits a year over about 21,900 residents, 207 a resident, so the added visits change nothing.
  Its +0.4-0.9% comes from the far ends getting more touristy. The zones that do move in szo are Izu zones that
  had no attraction before.
- **Kinosaki is the other way around.** Its zone gains 48% on weekend days, and the Osaka pack gains 0.1%.
- **Most resort zones go from touristiness 0 to 1 in one step.** Every resort zone checked (szo 202, 155, 179;
  osa 454, 463, 411) has 130-380 resort visits a resident, far over the cap of 30. So the town's size makes
  little difference: Kinosaki (1.5 million a year) and Atami (4.5 million) both end at 1. At 1 a zone's weekend
  longer trips are +48% (T-5958's tilt).
- **The other market changes moved nothing.** The rewritten market rows and the one added airport left every
  figure here exactly as it was. All of the change is the resort visits.
- **A weekday is exactly unchanged** in both packs, for the pack and for every zone.
- The pack totals count residents' trips only. Visitors from other packs arriving at a resort show in the zone
  "ends" figures, not in the pack total.

Scratch: C:\Users\anita\AppData\Local\Temp\claude\s\856827311656\scratchpad\h6048\ (zonetool/, tb_all.py,
zones_all.py, analyse.py, out/).
