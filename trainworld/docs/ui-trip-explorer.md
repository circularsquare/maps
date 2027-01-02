[Back to the spec](../SPEC.md) · Interface: [panels](ui-panels.md) · [windows](ui-windows.md) · [inspectors](ui-inspectors.md) · **trip explorer** ·
[the network on the map](ui-map.md) · [demand views](ui-demand-views.md) · [building](ui-building.md)

# 8. Interface: the trip explorer

[`map/tripView.ts`, `ui/inspector/TripInspector.tsx`, `ui/inspector/MarketTrip.tsx`, `game/trip.ts`; the model's side
in [demand-views.md](demand-views.md) "The trip explorer"]

The trips between two places as the view it was opened from counts them, homes at the start to destinations at the end,
and how the demand model's people would make one of them. The panel's title is "Trip" with no line under it naming the
ends: the map marks them.

## Opening it

- **Starting it**: the T key from any tab (tapping two demand bubbles also opens it) turns on the trip tool (a
  crosshair; a second press or Esc leaves it). Clicks alternate between start and end, a third starting a new trip; the
  hint at the bottom left says which is next. A non-station click in the viewed zone on an empty or zero-demand spot
  snaps to the nearest non-zero-demand cell within 1 km.
- **Stations as ends**: a click on a station takes the station's own cell as that end (the title's hover then says a
  station end stands for the homes or places right around it). Its own cell, because the model's subzones group cells
  by nearest station, so the trip mostly boards there.
- **From a selection**: with a bubble selection, a click on a far-end bubble opens the trip for that pair, homes to
  destinations. The selection's end is its busiest cell under the purpose filter, the far end the clicked bubble's cell
  with most of the selection's trips. The inspector then has a Back button to that selection.
- **Between groups**: a Shift+drag box over far-end bubbles ([ui-demand-views.md](ui-demand-views.md)) opens the trip
  between the selection and every far bubble in the box. The headline is exact over both groups, as for one bubble.
  Below it is an average over up to 3 x 3 cell pairs (`GROUP_SAMPLE_SIDE`): the busiest cell of each of the 3 near
  bubbles with most trip legs, to the busiest cell of each of the 3 far bubbles with most trips with the selection, each
  pair weighted by the near bubble's legs times the far bubble's trips (`averageTrips`). By transit is then the
  Effective time (the weighted mean over the pairs the train is offered for) and Busiest routes: the routes merged by
  their lines and last station, each pair's weighted by its train chance, the five biggest with their share of the train
  trips and the rest as Other routes; no single route's legs, fare or time. By car, By walking and Transit by period are
  the weighted means. The map draws the busiest routes, each pair's walks from its own cells.
- The trip is a selection: it stays after the tool is left, until Esc or an empty click, and while selected panning does
  not change the focused zone. It is asked again at each published round, and when the purpose filter or the day changes.
  In a zone no station reaches (open bare) the aux worker's no-rail copy answers, every period at once. A trip with an
  end in another zone opens the focused zone's market pack, as a bubble selection does.
- **Station names** in the route's rows are links: a click centres the map on the station, at zoom 12 or closer, and
  keeps the trip selected.

## The headline

- **The headline follows the view**: under the purpose filter and the day shown, the trips a day between the two places
  and their distance (its hover the exact count and, under All purposes, each purpose's), then a bar and rows of their
  shares by transit, walking and driving. Opened from a far-end bubble the places are the selection and every cell of
  that bubble, the same sums as the bubble's hover (`tripMix`, `flows`), so the two agree; from the trip tool, the
  start's cell as homes and the end's cell. The walk row shows when walking the whole way takes under 30 minutes, or
  whatever it takes when walking has a share. When the view counts no trips between them, the headline is the
  representative trip's chances in the period shown.
- **Between two land parts** (`apart`, slot 47 of `DemandApi.trip`): when the two cells are on land parts no road joins,
  the headline's Walk and Drive rows go (the far end's cells count them as Not traveling) and a **Not traveling** row and
  bar part follow Transit, in the Not traveling grey. By car and By walking each say there is no road in place of their
  rows; Transit by period's hovers give "not traveling" in place of drive and walk. A sampled rider's By car (the train
  inspector's Random rider) reads "none".
- **Whole trips**: counted shares are rounded to what whole trips allow: the trip count rounded (at least 1; under half
  a trip the line reads "Under 1 trip") is dealt among the modes by largest remainder (`wholePeople`), and each share is
  its trips over that count, so 1 trip at 30% transit and 70% drive shows 100% drive. The bar, the rows and the market
  view's modes (over the day's trips, and each Transit by period row over its period's) are rounded so; the rows' hovers
  add the model's own share. The route shares under By transit are dealt the same way among the train trips the headline
  counts (the market's: the period's train trips), the routes too small to list taking a leftover rider only after every
  listed route, and routes no one takes at that count left out; with no counted train trips they stay the model's. The
  representative trip's own chances (Transit by period, a trip the view counts none of) are not rounded.

## The representative trip

Everything below the headline is one trip read by the model: under All purposes the purpose with most of the trips
between the two places (work when none), else the filter's (school and university: the kind with more trips between the
two areas); a commute through `DemandApi.trip`, an everyday purpose through `EverydayApi.trip`. Its period is the one
with most of that purpose's trips, until a "Transit by period" row is clicked; a new pair of places starts from the
busiest again. "By transit" names the purpose and period at its right, its hover saying why those. The trip is the two
places' own (each one's walk to its stations); where the map's bubbles count it differently, grouped with the homes and
places near each end, the period rows' hovers add that count, and the first walk's hover the group's walk when it is a
minute or more apart.

- **By transit**, the main route as rows: the walk to the first station, each line ridden with its chip and the station
  it goes to, each change and walk, the walk from the last station; each row's minutes its wait and ride; a ride access
  reads "Drive to" with its drive minutes; the hovers give real minutes only. Then:
  - the **fare**, with any transfer fares (none on a change inside a fare zone run), its hover the base fare and the
    transfer fare paid at each change;
  - **Car**, on a route that starts with a drive to the station: the car's cost per trip and per km on the road to the
    station plus any paid parking there;
  - where full trains add anything, **Crowding** (the rides' perceived minutes beyond their real ones) and **Waiting for
    a train with room** (minutes waited after full trains);
  - **Time** (real minutes; its hover the sum) and **Effective time** (below).
- **Routes**: one sentence gives the share of the trip's transit users on the main route, the same trains from other
  platforms or walks added, then up to four "Other routes" with their shares and a "Smaller routes" row with what is left. **A click
  on an other route opens it** under its row, one at a time, a second click closing it (`openRoute`): its legs as the
  main route's rows, Fare, Time, Effective time (the route's own sum, with no choice of routes) and "Against the main
  route", the two own sums' difference in minutes, its hover each term's difference. The opened route stays open through new rounds and
  periods while the trip is the same.
- **By car**: **Drive** with its road km in the label (real minutes; its hover the straight line, the road length and the
  average speed), **Parking** (minutes, with the price of parking and any congestion charge counted as minutes), **Car
  ownership** (dollars) and Effective time. When the car counts for more than those parts, the hover includes
  the extra minutes as "driven by a parent" for school or "airport parking or drop-off" for the airport.
- **By walking**: one Effective time row, its hover holding the real minutes of walking the whole way; over 10 km the
  whole walking section is left out.
- **Transit by period**: a row a period with the representative trip's chance of transit, a click showing that period.
- Every row and bar segment has a hover with its figure and what it is made of.

### Effective time

The minutes the model weighs against the other methods. Its hover is only the equation, the first route's terms in the
rows' order, each real amount times its weight, and it always adds up to the row (`routeTerms`, `pairCost` in
`game/trip.ts`; the terms are the worker's perceived minutes):

- the wait for a train with room is its own term after the wait, the transfer fares a term after the fare where the
  route changes and one is set, two changes or more written "changes 2 × 2";
- a drive to the station is its parts: starting the drive, the drive, parking at the station, parking at home and the
  car's dollars, or the drop-off where that is cheaper than parking. A start where nobody lives pays no parking at home,
  here or by car all the way;
- **first train to come** (bus, tram, boat or ride by the route's vehicles): the station pair's cost less the route's
  sum, plus or minus, since the pair's strategy is the expected cost over whichever useful departure comes first;
- **choice of routes**: the model's logsum over every station pair people use less that pair's cost, never a plus.

The last two show from 0.05 min, each with one plain line under the equation saying what it is.

### No trip found

- **No answer yet**: while trips are calculating anywhere (the quiet recalculation after edits too) an empty answer
  isn't counted: the trip is asked again once they are done. With nothing calculating it is asked 3 more times, 3 s
  apart (`RETRIES`, `RETRY_MS` in `map/tripView.ts`), then the panel says the trip could not be worked out.
- **No train route on the map**: once answered, when the period shown has no train route (or there is no answer), a
  dotted straight line in map ink on a casing joins the two ends, so the pair still shows. Its hover says whether another
  period has one, then the straight-line km and the road km. The road km is the trip's car road, the Drive row's, and is
  left out where no car goes and where the answer is the market's average over whole places or over a place and an area:
  that road is the places', not these two points'. The same two points give the same road km whichever zone is focused.
- **Why no train is offered**, in By transit: no station within a walk or a drive of the start, none within a walk of the
  end, no service in the period, or the way to and from the trains over `pair_walk_max` (80 felt minutes together), named
  by what holds it back: on a trip under `ride_min_km` (5 km) that the start's station is too far to walk to and the trip
  too short to drive to one; with no station within a drive, that; else the bigger end, the end's or the start's. Its
  hover gives the two ends' felt minutes and the limit. Where every station pair takes longer than walking there, it says
  walking is quicker, with both real minutes (the quickest pair's, `DemandApi.trip` slot 44): nobody takes transit when
  it takes longer than walking.
- **When the headline counts train trips anyway** (at least 0.5% of them; the headline counts the homes and places
  around the two points. The commuters' far end goes only to cells within the walk limit of the selection's nearest end,
  but an everyday purpose's riders, a far subzone with no cell in reach and the walking rule's station pairs can still
  land train riders on cells the cells' own trip gives none), a trip whose walks are too long or whose station pairs all
  take longer than walking there shows the route read with those limits lifted (`DemandApi.trip` slot 46): one line
  saying trips from nearby take this route, its hover the felt minutes and the limit (or the two real times), then the
  route's rows, fare, time and effective time as usual; its chances and Transit by period stay the trip's own.
- **The best route always shows**, here and between cities, on the map too, whenever any path exists: with nobody riding,
  the one route they would favor most, at share 0. One value says whether it is ridden (`routeRidden` in
  `map/tripView.ts`: before any rounding to whole trips, transit has at least 0.5% of the trips the headline counts,
  every shown purpose together, and the route has riders in the shown period (all of them where only the areas around
  the two points ride, never the points themselves: `withRiders` in `game/ridden.ts`); between cities, 0.5% of the
  period's longer trips, commutes or outings), and every note, percent and hover about it reads that. Not ridden, one
  reason stands: why the train isn't offered, above it, else under it that nobody takes this route at this time of day,
  or `marketTrip.cutOff` where none of the period's trips has another way. No percent, share of users or other routes
  then. The texts that say there is no route are only for ends no path joins.

## Between zones

[`IntercityApi::market_trip` in `sim/src/demand/intercity/market_trip.rs`] The regional market's trips between two ends.

### Which ends

- With a bubble selection, a click on an inter-city bubble (a whole place zoomed out, a 6 km area up close) opens the
  trip between the selection and it.
- So does a trip tool trip with an end outside the focused zone's cells. Each end belongs to the place clicked: that of
  the zone it is in, else the one whose centre is nearest within 60 km. No place, or the same one at both ends, is no
  answer. The trips worked out so far only decide how closely the places are answered. With one end inside, its cell
  (homes for the start, destinations for the end) goes to the other place's 6 km area with trips with it nearest that
  end, within 6 km, else to that place whole. Where the cell has no trips with that place, and when both ends are
  outside, the two places answer: as the ends' own 6 km areas (the open area of each place nearest its end within 6 km)
  when the pair has a road answer, so the trips and the Drive row are these two points' whichever zone is focused, else
  whole. A city centre where few people live has almost no longer trips of its own, so there the two places answer.
- Every other pair of ends (the table in notes/T-885.md): a Shift box over inter-city bubbles takes them as one far end
  (each asked, then merged: `mergeMarketPeriods`, trips added, times trip weighted, the five biggest routes kept); a zone
  selected in the city view, then another zone's bubble (or a Shift box over several) is the market between the two
  places, every 6 km area pair counted whole (`market_trip_between`); a zone selected, then bubbles of the focused zone
  zoomed in, is the market between them and that zone.

### What it counts

- Every 6 km area pair between the two ends, the selection's areas weighted as the bubbles weigh them, each pair's
  choice worked out as the solve does (every pair rail can serve, sampled or not), added up by its trips; and the
  commutes between zones and everyday outings between them, so the total is the inter-city bubble's count.
- Every kind is in legs, there and back, between two places or from a selection: a long trip, which the market holds one
  way, counts twice (`LONG_LEGS` in `game/purposes.ts`). From a selection, only the trips of the residents of the end
  they start at.
- With Holidays or Long trips selected, the explorer excludes commutes and everyday outings and counts that part of
  the long trips alone, naming it (`longKind`: "holidays and long trips" for both, "holiday trips" for holidays alone).
  Before the first line runs, for two clicks in the same city, or when the pair has no long trips, it shows "No trips in
  this scope". A positive count below half a trip still reads "Under one long trip".
- **A whole pair's counts**: between two whole places, with or without stations, the panel and the zone pair's hover ask
  the workers first, so all three kinds are in them. Where the workers have no answer worked out (none, or every period's
  far end not open, `workedOut` in `game/trip.ts`; for the panel, none counts only where the pair has no train in play,
  else it asks again), both take the map's own figures for the pair (`rowKinds` in `game/corridorFigures.ts`; the panel
  waits for the current result's, `pairKindsNow`). The market rows give the panel the rest (`rowsAnswer` in
  `game/marketRule.ts`, a mirror of the sim's place-pair rule held to it by `checks/t1148-market-rule.mjs`: the long
  trips' split by the corridor's, with the car centre to centre), and By transit says there is no route
  where there are stations.
- **Between places with no station**: two whole places (the city view's path) where either end, or every far place, has
  no stop (a station or a bus stop) within 40 km of its zone's box (`stationNear`; past the market's 15 km drive to a
  station) have no train in play: By transit names the place with no station near and the bar has no Transit.
- **A zone not open in the game**: rail is not worked out when a place's zone at either end is not open. From a
  selection's cells or to a 6 km area the panel then shows only the distance and By car from the two places' centres
  (the model's car rules for that pair, without the Drive row, or that no road joins the two ends), and no trip
  counts, bar or Transit by period. With no distance between the centres known, By car isn't shown.

### The panel

In order:

- The trips a day and the distance; with commutes or everyday outings the count is all three added up, the hover giving
  each. The distance is always the length of the line the map draws between the two ends. The Drive row, and the road
  km on that line, show only when the figures are the two ends' own areas' (`ownRoad` in `game/trip.ts`).
- Where the two ends have commutes between zones, **Commutes** with its legs a day and a bar and rows by transit and car
  (`CPair`'s choice in the solve; from a selection the commuters living there, or working there, between two places both
  ways).
- Where they have everyday outings across a zone line, **Everyday trips** with its legs a day and a bar and rows by
  transit, walking and car (errands, visits, school and medical trips as the market chooses them, the walkers rail takes
  out; between two places both ways, from a selection the outings of its homes, or arriving at its activities), the block
  absent while no network reaches the market.
- The long trips' bar and rows by Transit, Plane and Car, under their own head with their legs when a block above shows
  ("Other long trips", "Other" since commutes are long trips too).
- In every bar, no Transit when no period offers rail, and Not traveling only where there are any. Every section is a
  part of the header's count.
- **By transit** (the period with most trips; with commutes or outings beside them, the period with most trips of every
  kind) with the main route of the inter-city riders. Short commutes across a zone line otherwise outnumber them and
  would show as the cities' route; only when no inter-city trip goes by train are the routes the commutes' and outings'
  riders, headed by the period alone. "To" and "From" a station carry the areas' felt minutes to and from the stations,
  muted, since the market knows no single walk. Then:
  - Fare and Time (station to station).
  - **Trips possible by transit**: the share of the trips on pairs with a station in reach at both ends.
  - **Effective time**: the main route's own sum, its hover that route's equation.
  - **Effective time, all zones**: the pairs' felt cost, averaged over the pairs the train serves by all their trips, not
    their riders, and over their income groups. This is the one the choice uses.
  - **Car on the same trips** (or Plane, or Car or plane where the plane has 0.5% of the trips or more): the other ways
    as the choice weighs them together, the reference minus ln(rest) over the scale, over the same pairs and riders, so
    the train's share reads as its share of the trips possible by transit times that share. The row goes where the ends
    have neither car nor plane.
  - The main route's share and up to four other routes. Routes under 0.5% of the riders are left out, but while any rail
    rider is counted the biggest route stays, so riders spread thin over many station pairs still show their trip.
  - The routes' first ride waits the planned time the market costs it at, the least of half the headway, 5 minutes plus a
    sixth of it, and 30 (`plannedFirstWait` in `game/trip.ts`), in the rows, the equation, Time and the other routes'
    hovers.
- **By car**: Drive with its road km in the label, Running costs (each person's dollars), Parking, any Channel crossing
  or Ferry to Hokkaido (each person's fare and its minutes) and Effective time, whose hover is the sum. The drive's
  minutes and road km are the sim's, trip weighted over the 6 km area pairs with each area's own detour around water, the
  rest follows by the rule (`carPartsOf` in `game/marketRule.ts`), parking the rest.
- **By plane** where the pair flies (one far place): the drives to and from the airports, 135 minutes at them, the wait
  until the flight, the flight, the fare and the effective time, from the market rows.
- The car's and the plane's money is at the travellers' mean minutes a dollar (`travelWeight`, the sim's
  `Place::trip_w`: the fare weight times the income groups' factors by their trips, so the longer trips' lower weight on
  money), as the choice weighs it.
- **Transit by period**, only when rail is in play.

The routes are drawn on the map as a local trip's, from the selection's busiest cell to the far end's centre.

## On the map

A veil of the land colour at 60%; the start an open ring and the end a filled disc; the main route over the veil in its
lines' colours along their track (straight between stations only when the drawn network no longer matches the solve's),
with a dark casing and the boarding and leaving stations bigger; walks dashed (following a station complex's platforms,
passages and building floors when stored, straight elsewhere); other routes thinner and
faint under it, except an opened one, drawn at full strength a little thinner than the main route, on top of it, with its
stations marked. The main route's boarding, change and last stations are named beside their dots, a name that would
overlap one already drawn left out. Hovering a ride gives line, stations, stops, minutes after the wait, crowding's
effect and the route's share; a walk its distance and minutes; a station what the route does there.
