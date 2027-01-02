# BRT

BRT gives a bus line its own lanes. It's an upgrade on the bus line's panel, built like anything else: click it and the lanes go in the blueprint, then construct them. On the map the stretches getting new lanes are outlined in blueprint blue, and stretches with lanes already there are dashed blue, since they cost nothing. Built lanes get a thin dashed white border.

**Faster in town.** A plain bus crawls in a dense centre, down to 25 km/h. A BRT bus gets 10 km/h more there, and never moves slower than that anywhere on its route.

**Paid only in town.** The lanes go where a plain bus would be slower than that. There they cost $5M a km of road and $21k a km a day. Out of town a BRT route costs what a plain bus route does. You pay when the lanes are constructed. Taking them away gives nothing back.

**Lines share lanes.** Two BRT lines on the same road use the same lanes, whichever way each one runs. The second line pays only for road the first one doesn't cover, and the upkeep of a shared stretch is split between them. A plain bus line on that road stays in traffic.

**Bus stations.** Pick Bus station in the Station tool's bar and click within 50 m of a road to place one beside it. Near a bus line it goes beside the line's route instead. It costs $2M and $1k a day, plus US$2 each time a rider boards or disembarks there. Any bus line can stop there, and waiting there feels like a waiting room. A BRT bus takes 18 seconds at the stop with no dwell, and a plain bus takes 28, like at any stop. A Double decker takes 12 seconds more, with BRT or without. People walk and drive to it from as far as they would to any station, where a plain bus stop only draws people living near the route. That is where most of BRT's riders come from: a line stopping at stations carries three or four times as many.

**Busways.** A busway is a road just for buses, built away from the streets. Pick Busway as the track type and draw it like off-road tram track, with curves, bridges and tunnels, then construct it. It costs two thirds of what off-road tram track does and $35k a km a day on the ground ([upkeep](upkeep.md)). A busway joins only other busways and has no stations on it, so put bus stations beside it. Construct on a bus line also builds the planned busway segments you drew the route along. The bus tool follows busways like any street, and every bus on a built one runs 60 km/h, BRT or not, and faster out of town, like on a motorway, with each stop taking 7 seconds longer to speed up and slow down. A BRT line needs no lanes there. Bus lines share the [upkeep](upkeep.md) of a busway by buses per day. They pay road upkeep only for the rest of the route.

Exact rule: `docs/track-and-service.md` "6.7 Bus lines", its Money, Bus stations and Busways items. Applies to commutes, everyday trips and trips between cities alike.
In the code: **main** `sim/src/track/bus/lanes.rs` `Lanes`, also `sim/src/track/bus.rs` `reach`, `profile_cut`, `Pace`, `sim/src/track/bus/busway.rs` `Busways`, `sim/src/track/net/store.rs` `bus_cost`, `brt_split`, `sim/src/track/wasm/links.rs` `construct_ops`
