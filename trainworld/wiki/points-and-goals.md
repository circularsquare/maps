# Points and goals

Each region gets a score for how good its network is, and goals to reach.

**Points.** A region's points are what its network earns on a typical weekday, worked out from the trips riders want now. They change as soon as you change your network, and weekends, holidays and the clock never move them. They are never a running total, so a region whose network gets worse loses points. A rail trip earns {{app/src/game/points.ts:POINTS_PER_TRIP|0}} and each passenger-km earns {{app/src/game/points.ts:POINTS_PER_KM|0}}. They unlock nothing yet.

A trip is a rider's whole rail journey, however many lines it uses, and counts in the region it starts in. Passenger-km count where riders get on. A region whose riders all board in another region's stations scores no trips.

Each line's points also depend on how much of its running cost its fares pay on that weekday. A line whose fares pay half its running cost gets half its points, and one whose fares pay all of it or more gets them all. Upkeep is not counted. A trip that changes lines gets its points from each line it rides, so a free feeder bus costs the paying line it feeds nothing. A line with free fares gets no points.

**Goals.** A region's goal is the share of the trips within it that go by train: its own trips, the long ones between its far-apart parts too, but not the ones to other places. The share is measured on the average day, so switching the day you are viewing earns nothing. Each goal is kept once it is reached, even if the share falls back again. The first one is the star. To see every region's best goal on a world map, open Achievements and click the globe for Region achievements. The higher the goal you reach, the darker the region looks in the light theme and the lighter it looks in the dark theme.

Outside sandbox games you also earn [[achievement-shop|achievement points]] for each goal in each region.

| Transit share | Achievement points |
|---|---|
| {{app/src/game/goalRules.ts:GOAL_SHARES[0]|0}}% | {{app/src/game/goalRules.ts:GOAL_POINTS[0]|0}} |
| {{app/src/game/goalRules.ts:GOAL_SHARES[1]|0}}% | {{app/src/game/goalRules.ts:GOAL_POINTS[1]|0}} |
| {{app/src/game/goalRules.ts:GOAL_SHARES[2]|0}}% | {{app/src/game/goalRules.ts:GOAL_POINTS[2]|0}} |
| {{app/src/game/goalRules.ts:GOAL_SHARES[3]|0}}% | {{app/src/game/goalRules.ts:GOAL_POINTS[3]|0}} |
| {{app/src/game/goalRules.ts:GOAL_SHARES[4]|0}}% | {{app/src/game/goalRules.ts:GOAL_POINTS[4]|0}} |

Big regions give more. A region with over {{app/src/game/big-regions.json:double.overMillions|0}}M trips a day within it gives double these points, and one with over {{app/src/game/big-regions.json:triple.overMillions|0}}M gives triple. Hover a region on the Region achievements map to see how many it has given.

**Where the money goes.** The Money tab also keeps fares, running costs and rides for each region, and the regions add up to the whole network. Fares are split by where riders board and by the km they ride, each stretch between two stops going half to each stop's region. Running cost is shared by route km. Construction goes to the regions the new track or stations are in.

Money is settled as the game runs, not once an hour, so cash moves smoothly. A day runs midnight to midnight in the start zone's local time.

Exact rule: `docs/track-and-service.md` "Regions, points and stars" for points and stars and the regional split of money, "Fares and the ledgers" for how a day and an hour settle.
In the code: **main** `app/src/game/points.ts` `POINTS_PER_TRIP`, `railTripsByRegion`, `pointsScore` `app/src/game/goalRules.ts` `GOAL_SHARES`, `GOAL_POINTS` `app/src/game/pointsRules.ts` `coverFor`, `covered` `app/src/game/regionMoney.ts` `lineShares`
