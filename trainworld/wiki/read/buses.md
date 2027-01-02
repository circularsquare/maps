# Buses

The walk to the station is what loses most trips in the suburbs ([walking to stations](walking-to-stations.md)). A bus shortens it.

**Who can use it.** Anyone within 500 m of the route. They walk to the route and about 100 m along it to a stop.

**How fast.** A bus moves at 85% of a car's speed on the same road, and never under 25 km/h while moving. Each stop costs it 28 seconds, or 40 for a Double decker. It also takes local streets for the 500 m before and after a stop, and for 2 km at each end of the line. In a dense centre, with a stop every 400 m, that comes to about 17 km/h. [BRT](brt.md) is faster.

**How it feels.** A minute aboard counts 1.1, and the wait counts at least 2 minutes however often the bus comes. There is no extra cost to board.

**What it costs riders.** A trip by bus and train pays one base fare, and the bus part of the trip pays the bus multiplier ([fares](fares.md)). A trip by bus alone counts as a trip on your network, like any other.

**How many fit.** A Standard bus is full at 70 riders, and people start to mind the crowd at about 40. An Articulated bus takes 120 and a Double decker 130. Double deckers work best on busy lines with few stops, because they wait longer at each one. When it's full, people wait or go another way, as with [full trains](full-trains.md).

Exact rule: `docs/demand-rules.md` "Mode choice" for riders, `docs/track-and-service.md` "6.7 Bus lines" for routes, stops and prices. The same for commutes, everyday trips and trips between cities.
In the code: **main** `sim/src/demand/kernel/access.rs` `BUS_REACH_M`, `BUS_WALK_EXTRA_M` `sim/src/demand/network.rs` `BUS_RIDE_WEIGHT`, `BUS_MIN_WAIT_MIN`, `BUS_CROWD_START` `sim/src/track/streets.rs` `bus_kmh`, `BUS_STOP_S` `sim/src/track/bus.rs` `STREET_STOP_M`, `BusSize`
