# Weekends and holidays

People don't go to the same places every day. A Saturday, a Sunday and a holiday each have their own demand, worked out from a weekday's.

| Trips against a weekday | Saturday | Sunday |
|---|---|---|
| Commutes | 37% | 24% |
| Errands and shopping | 139% | 105% |
| Visits, outings and attractions | 154% | 167% |
| School | 11% | 6% |
| University | 30% | 14% |
| Airport | 92% | 111% |
| Medical | 30% | 18% |
| Trips between cities | 140% | 130% |

More of the weekend's long trips go to touristy places, ones with many attraction visits for their people ([between cities](between-cities.md)).

**Which days.** A line follows the country of its first stop. Most countries rest on Saturday and Sunday. In much of the Middle East, Friday runs as the Sunday and Saturday stays the Saturday. Most public holidays run as a Sunday, so a bank holiday in England empties London's offices and leaves New York's alone.

**Trains.** Weekends and public holidays can run their own trains ([scheduling](scheduling.md)). The number of weekend riders doesn't change with them, so fewer trains are more crowded.

**Long holidays.** Spring Festival, Golden Week, Christmas and other long runs of days off empty the cities.

- **Going out.** Just before it starts, trips between cities are almost twice as many as on a weekday. Most go from the bigger place to the smaller one, up to 70% of a pair's trips. Touristy places pull harder still, up to 90%.
- **Away.** Local outings are 70% of a Sunday's, since many people have gone. Attractions get 1.5 times a Sunday's visits.
- **Coming back.** At the end of it, the same rush runs the other way.

So a line from a big city out to the country fills one way first, and the other way a few days later.

Exact rule: `docs/demand-rules.md` "Calendar" for the rates, `docs/demand-market.md` "A superholiday's lean and the zone pairs" for the holiday rush, `docs/world.md` "Calendar" for which days. The table has a row for commutes, each everyday trip and trips between cities.
In the code: **main** `sim/src/demand/days.rs` `day_rate`, `tour_tilt`, `RUSH_LONGER` `sim/src/demand/purpose.rs` `TABLE` `sim/src/demand/intercity/costs.rs` `LEAN`, `LEAN_MAX` `app/src/game/holidays.ts`
