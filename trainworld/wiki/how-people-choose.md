# How people choose

Every trip can go on foot, by car, or on your network. Each way gets a cost in [[perceived-minutes]]. Cheaper wins more of the trips, smoothly, with no cliff edge.

**Walking goes first.** A walk's share depends on how many minutes it saves against the car and your network, with no head start. A walk ten minutes cheaper than the other ways takes about {{sim/src/demand/kernel.rs:100/(1+2.718281828**(-10*Params.beta))|0}}% of the trips. Walks over {{sim/src/demand/kernel.rs:WALK_REACH_KM|0}} km aren't on the menu.

**Some people won't walk far.** {{sim/src/demand/kernel.rs:Params.walk_tier * 100|0}}% of people never walk the whole way once it's over {{sim/src/demand/kernel.rs:Params.walk_tier_m|0}} m. They pick between your network and the car, and they'll take a train or bus even when walking would be quicker.

**Then train against car.** What's left is split by how many times cheaper one is than the other, so ten minutes matter a lot on a short trip and hardly at all on a long one. The train's share is one over one plus the cube of its cost over the car's, so equal costs split the trips in half and the share drops fast on either side. If the train costs twice as much as driving, only a small slice of people take it.

Past {{sim/src/demand/kernel.rs:Params.ratio_fade_lo|0}} times as dear, the train fades away, and from {{sim/src/demand/kernel.rs:Params.ratio_fade_hi|0}} times nobody takes it, so a pointless detour line gets nobody. The car fades the same way when it's the dear one.

**Nobody has a soft spot for trains.** Rail and the car are compared on time and money alone.

**Trains never lose to walking.** A train that takes longer than walking there isn't offered at all, counting real minutes on both sides. The people who won't walk far are the exception.

**Islands.** Where no road reaches, the car and the walk are off the table. Your ferry or train takes the trips, unless it costs far more than a drive over a bridge that isn't there. People on such an island can only use stations on it.

## A walk against a drive

Take a trip of one km in the slowest, densest streets, with free parking and no train. The walk is {{sim/src/demand/kernel.rs:1000*Params.walk_detour/Params.walk_mps/60|0}} minutes, and counts {{sim/src/demand/kernel.rs:1000*Params.walk_detour/Params.walk_mps/60*Params.walk_trip_w*1|1}}. The drive is only {{sim/src/demand/kernel.rs:Params.road_detour*60/Params.road_city_kmh|1}} minutes on the road, which count {{sim/src/demand/kernel.rs:Params.road_detour*60/Params.road_city_kmh*Params.w_drive|1}}. Then come {{sim/src/demand/kernel.rs:Params.park_min|0}} for finding a space and {{sim/src/demand/kernel.rs:Params.fare_w*(Params.car_own_usd_trip+Params.car_own_usd_km*Params.road_detour)|1}} for the cost of owning the car, so the drive counts {{sim/src/demand/kernel.rs:(Params.park_min+Params.car_own_usd_trip*Params.fare_w+Params.road_detour*1*(60/Params.road_city_kmh*Params.w_drive+Params.car_own_usd_km*Params.fare_w))|1}}. About {{sim/src/demand/kernel.rs:100/(1+2.718281828**(Params.beta*(1000*Params.walk_detour/Params.walk_mps/60*Params.walk_trip_w*1-(Params.park_min+Params.car_own_usd_trip*Params.fare_w+Params.road_detour*1*(60/Params.road_city_kmh*Params.w_drive+Params.car_own_usd_km*Params.fare_w)))))|0}}% of the people willing to walk do. At half a km it's {{sim/src/demand/kernel.rs:100/(1+2.718281828**(Params.beta*(1000*Params.walk_detour/Params.walk_mps/60*Params.walk_trip_w*0.5-(Params.park_min+Params.car_own_usd_trip*Params.fare_w+Params.road_detour*0.5*(60/Params.road_city_kmh*Params.w_drive+Params.car_own_usd_km*Params.fare_w)))))|0}}%, at two km {{sim/src/demand/kernel.rs:100/(1+2.718281828**(Params.beta*(1000*Params.walk_detour/Params.walk_mps/60*Params.walk_trip_w*2-(Params.park_min+Params.car_own_usd_trip*Params.fare_w+Params.road_detour*2*(60/Params.road_city_kmh*Params.w_drive+Params.car_own_usd_km*Params.fare_w)))))|0}}%, and at three km {{sim/src/demand/kernel.rs:100/(1+2.718281828**(Params.beta*(1000*Params.walk_detour/Params.walk_mps/60*Params.walk_trip_w*3-(Params.park_min+Params.car_own_usd_trip*Params.fare_w+Params.road_detour*3*(60/Params.road_city_kmh*Params.w_drive+Params.car_own_usd_km*Params.fare_w)))))|0}}%.

## A fare against a car

Take a trip of ten km in the US. A new game's fare is US${{app/src/game/fareDefault.ts:START_BASE_US*(1+(START_NODES[1][1]/START_NODES[0][1]-1)*10/NODE_KM[1])|2}}, which counts about {{app/src/game/fareDefault.ts:START_BASE_US*(1+(START_NODES[1][1]/START_NODES[0][1]-1)*10/NODE_KM[1])*FARE_W_REF|0}} minutes. The car's money for ten km of road is US${{sim/src/demand/kernel.rs:Params.car_own_usd_trip+Params.car_own_usd_km*10|2}}, which counts {{sim/src/demand/kernel.rs:(Params.car_own_usd_trip+Params.car_own_usd_km*10)*Params.fare_w|0}}, plus {{sim/src/demand/kernel.rs:Params.park_min|0}} to find a space. Then each side adds its time on the way, and the car adds paid [[parking]] where jobs are dense.

Parts of the cost live in [[walking-to-stations]], [[waiting-and-changing]], [[full-trains]], [[driving]] and [[parking]].

Exact rule: `docs/demand-mode.md` "Cost and the rail-against-car curve" "Walking and land parts". This page is commutes and everyday trips. Between cities the plane joins in and walking is out: `docs/regional.md` "Mode choice".
In the code: **main** `sim/src/demand/kernel.rs` `car_choice`, which calls `ratio_share` for the train against car split; also `walk_trip_cost`, `bound_share` `sim/src/demand/kernel/mode.rs` `mode_choice_part`
