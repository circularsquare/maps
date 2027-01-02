# Buses

The walk to the station is what loses most trips in the suburbs ([[walking-to-stations]]). A bus shortens it.

**Who can use it.** Anyone within {{sim/src/demand/kernel/access.rs:BUS_REACH_M|0}} m of the route. They walk to the route and about {{sim/src/demand/kernel/access.rs:BUS_WALK_EXTRA_M|0}} m along it to a stop.

**How fast.** A bus moves at {{sim/src/track/streets.rs:BUS_SHARE*100|0}}% of a car's speed on the same road, and never under {{sim/src/track/streets.rs:BUS_LANE_KMH|0}} km/h while moving. Each stop costs it {{sim/src/track/streets.rs:BUS_STOP_S|0}} seconds, or {{sim/src/track/streets.rs:BUS_STOP_S+DOUBLE_BUS_STOP_EXTRA_S|0}} for a Double decker. It also takes local streets for the {{sim/src/track/streets.rs:BUS_STOP_LOCAL_M|0}} m before and after a stop, and for {{sim/src/track/streets.rs:CAR_LOCAL_M/1000|0}} km at each end of the line. In a dense centre, with a stop every {{sim/src/track/bus.rs:STREET_STOP_M|0}} m, that comes to about {{sim/src/track/streets.rs:3.6*STREET_STOP_M/(3.6*STREET_STOP_M/BUS_LANE_KMH+BUS_STOP_S)|0}} km/h. [[brt|BRT]] is faster.

**How it feels.** A minute aboard counts {{sim/src/demand/network.rs:BUS_RIDE_WEIGHT}}, and the wait counts at least {{sim/src/demand/network.rs:BUS_MIN_WAIT_MIN|0}} minutes however often the bus comes. There is no extra cost to board.

**What it costs riders.** A trip by bus and train pays one base fare, and the bus part of the trip pays the bus multiplier ([[fares]]). A trip by bus alone counts as a trip on your network, like any other.

**How many fit.** A Standard bus is full at {{sim/src/shared/mod.rs:BUS_CRUSH|0}} riders, and people start to mind the crowd at about {{sim/src/demand/network.rs:BUS_CROWD_START*crate::shared::BUS_CRUSH*crate::shared::RATED_PER_CAR/crate::shared::CRUSH_PER_CAR|0}}. An Articulated bus takes {{sim/src/track/params.rs:ART_BUS_CRUSH|0}} and a Double decker {{sim/src/track/params.rs:DOUBLE_BUS_CRUSH|0}}. Double deckers work best on busy lines with few stops, because they wait longer at each one. When it's full, people wait or go another way, as with [[full-trains]].

Exact rule: `docs/demand-rules.md` "Mode choice" for riders, `docs/track-and-service.md` "6.7 Bus lines" for routes, stops and prices. The same for commutes, everyday trips and trips between cities.
In the code: **main** `sim/src/demand/kernel/access.rs` `BUS_REACH_M`, `BUS_WALK_EXTRA_M` `sim/src/demand/network.rs` `BUS_RIDE_WEIGHT`, `BUS_MIN_WAIT_MIN`, `BUS_CROWD_START` `sim/src/track/streets.rs` `bus_kmh`, `BUS_STOP_S` `sim/src/track/bus.rs` `STREET_STOP_M`, `BusSize`
