# Weekends and holidays

People don't go to the same places every day. A Saturday, a Sunday and a holiday each have their own demand, worked out from a weekday's.

| Trips against a weekday | Saturday | Sunday |
|---|---|---|
| Commutes | {{sim/src/demand/purpose.rs:WORK_ROW.day_rate[0]*100|0}}% | {{sim/src/demand/purpose.rs:WORK_ROW.day_rate[1]*100|0}}% |
| Errands and shopping | {{sim/src/demand/purpose.rs:ERRANDS_ROW.day_rate[0]*100|0}}% | {{sim/src/demand/purpose.rs:ERRANDS_ROW.day_rate[1]*100|0}}% |
| Visits, outings and attractions | {{sim/src/demand/purpose.rs:SOCIAL_ROW.day_rate[0]*100|0}}% | {{sim/src/demand/purpose.rs:SOCIAL_ROW.day_rate[1]*100|0}}% |
| School | {{sim/src/demand/purpose.rs:SCHOOL_ROW.day_rate[0]*100|0}}% | {{sim/src/demand/purpose.rs:SCHOOL_ROW.day_rate[1]*100|0}}% |
| University | {{sim/src/demand/purpose.rs:UNIVERSITY_ROW.day_rate[0]*100|0}}% | {{sim/src/demand/purpose.rs:UNIVERSITY_ROW.day_rate[1]*100|0}}% |
| Airport | {{sim/src/demand/purpose.rs:AIRPORT_ROW.day_rate[0]*100|0}}% | {{sim/src/demand/purpose.rs:AIRPORT_ROW.day_rate[1]*100|0}}% |
| Medical | {{sim/src/demand/purpose.rs:MEDICAL_ROW.day_rate[0]*100|0}}% | {{sim/src/demand/purpose.rs:MEDICAL_ROW.day_rate[1]*100|0}}% |
| Trips between cities | {{sim/src/demand/purpose.rs:LONGER_ROW.day_rate[0]*100|0}}% | {{sim/src/demand/purpose.rs:LONGER_ROW.day_rate[1]*100|0}}% |

More of the weekend's long trips go to touristy places, ones with many attraction visits for their people ([[between-cities]]).

**Which days.** A line follows the country of its first stop. Most countries rest on Saturday and Sunday. In much of the Middle East, Friday runs as the Sunday and Saturday stays the Saturday. Most public holidays run as a Sunday, so a bank holiday in England empties London's offices and leaves New York's alone.

**Trains.** Weekends and public holidays can run their own trains ([[scheduling]]). The number of weekend riders doesn't change with them, so fewer trains are more crowded.

**Long holidays.** Spring Festival, Golden Week, Christmas and other long runs of days off empty the cities.

- **Going out.** Just before it starts, trips between cities are {{sim/src/demand/days.rs:RUSH_LONGER|0}} times as many as on a weekday. Most go from the bigger place to the smaller one, up to {{sim/src/demand/intercity/costs.rs:(1+LEAN)/2*100|0}}% of a pair's trips. Touristy places pull harder still, up to {{sim/src/demand/intercity/costs.rs:(1+LEAN_MAX)/2*100|0}}%.
- **Away.** Local outings are {{sim/src/demand/purpose.rs:OUTING.away*100|0}}% of a Sunday's, since many people have gone. Attractions get {{sim/src/demand/purpose.rs:ATTRACTIONS_ROW.away}} times a Sunday's visits.
- **Coming back.** At the end of it, the same rush runs the other way.

So a line from a big city out to the country fills one way first, and the other way a few days later.

Exact rule: `docs/demand-timing.md` "Time of day" for the rates, `docs/demand-market.md` "A superholiday's lean and the zone pairs" for the holiday rush, `docs/world.md` "Calendar" for which days. The table has a row for commutes, each everyday trip and trips between cities.
In the code: **main** `sim/src/demand/days.rs` `day_rate`, `tour_tilt`, `RUSH_LONGER` `sim/src/demand/purpose.rs` `TABLE` `sim/src/demand/intercity/costs.rs` `LEAN`, `LEAN_MAX` `app/src/game/holidays.ts`
