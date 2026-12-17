# T-6793 after-checks (12-17)

Run: rebuildq t6793-kr-rebuild, batch 20261217-055522: 24 of 24 KR rows shipped, 0 parked, solve at 5 km. Its own
freeze timed out (30 min step limit) re-measuring about 40 stale fit rows (T-6802); frozen by hand as 20261217-075509
(28 min, nearly all of it trip_bands, China alone about 20 min), master synced e18cb4a45.

## Fit board, KR (before = "With cut, 12-17", reach 10)
| | with cut | 5 km no cut | change |
|---|---|---|---|
| trips per person | 1.877 | 1.862 | -0.8% (flat, as planned) |
| far share | 0.301 | 0.199 | in the planned 0.18-0.21 |
| between per 100 | 3.236 | 1.891 | -42% (plan expected 2.2-2.6) |

Between fell further than the plan's 20-30% but in the direction it named, and lands 1.28x the census's 1.48
(commuters only, hand comparison), closer than the plan's 1.5-1.8x. Not one of the plan's surprises (between up, far
under 0.15). Accepted by the freeze (accepted = live, chosen, reach 5, packs reach 5).

## Plan section 6
- admin_totals shipped KR: 51.79M in packs against 51.82M; 165 of 165 units of 50,000+ within 0.80-1.25x, median 1.00x
  (0.99-1.01).
- Airports (air.py with KR): ICN 94,190 jobs within 3 km (target near 94,000); GMP 60,818 (Gangseo's town around it);
  airport_passengers.csv has no KR passenger rows, so no staff ratio.
- zone_origins: no KOR row listed. state_gaps KOR: Poseung-eup 4,270, Daebu-dong 1,153 as planned, plus Hansan-myeon
  1,878 (its move was dropped at prep: it split Tongyeong).
- split_zones geo,too,mop,iks,sne: 0 material; geo's one land piece 2.8 km2, 0.51 km off.
- Mean commute (t6293/kr/mean_km.py): straight 7.3 km, route about 9.5 km, against the Korea Herald's 9.2.
- Jeju: its commute rows all go to its own two places (Jeju-si, Seogwipo); none to the mainland.
- t4876-seo is gone from the queue.
