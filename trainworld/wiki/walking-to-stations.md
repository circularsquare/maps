# Walking to stations

A train has to be reached first. For most people that's the hard part.

People walk at about {{sim/src/demand/kernel.rs:Params.walk_mps*3.6|0}} km/h, and streets don't run straight, so the path is about {{sim/src/demand/kernel.rs:Params.walk_detour}} times the straight line. A km on the map takes about {{sim/src/demand/kernel.rs:1000*Params.walk_detour/Params.walk_mps/60|0}} real minutes.

The first {{sim/src/demand/kernel.rs:Params.walk_easy_min|0}} minutes of a walk count {{sim/src/demand/kernel.rs:Params.w_walk}} each. Minutes past that have their own weight, {{sim/src/demand/kernel.rs:Params.w_walk_far}} ([[perceived-minutes]]). The far weight is its own setting, so it can differ from the near one. Far over near comes to {{sim/src/demand/kernel.rs:Params.w_walk_far/Params.w_walk}}. When that is one, the whole walk is its minutes times one weight.

So a km from the station at both ends is {{sim/src/demand/kernel.rs:2*(Params.walk_easy_min*Params.w_walk+(1000*Params.walk_detour/Params.walk_mps/60-Params.walk_easy_min)*Params.w_walk_far)|0}} perceived minutes before the train has moved. More than most short drives cost. This is why rail is hard to win in the suburbs.

Stations more than about {{sim/src/demand/kernel.rs:Params.walk_cutoff_m/1000|0}} km away don't count as walkable. A train isn't offered at all if the two ends of the trip together cost more than {{sim/src/demand/kernel.rs:Params.pair_walk_max|0}} perceived minutes to reach.

**Which station.** With more than one near each end, people lean towards the pair of stations that makes the whole trip cheapest. Of two choices one minute apart, the better one gets {{sim/src/demand/kernel.rs:100/(1+2.718281828**(-1*Params.rel_gamma/(Params.rel_t0+Params.rel_tkm*1.5)))|0}}% of the riders on a trip of a km or two, and {{sim/src/demand/kernel.rs:100/(1+2.718281828**(-1*Params.rel_gamma/Params.rel_tmax))|0}}% on a trip of an hour. Five minutes apart, it's {{sim/src/demand/kernel.rs:100/(1+2.718281828**(-5*Params.rel_gamma/(Params.rel_t0+Params.rel_tkm*1.5)))|0}}% and {{sim/src/demand/kernel.rs:100/(1+2.718281828**(-5*Params.rel_gamma/Params.rel_tmax))|0}}%. On trips longer than that a minute matters less still.

**Riding a bus to the station** beats a long walk: see [[buses]].

**Driving to the station** is another way. It starts at {{sim/src/demand/kernel.rs:Params.p_ride|0}} minutes for the hassle, the drive counts extra, and it's for trips of {{sim/src/demand/kernel.rs:Params.ride_min_km|0}} km or more. A park and ride takes {{sim/src/shared/mod.rs:PARK_RIDE_MIN|0}} minutes off that. Then there's [[parking]] at the station, or a drop-off counted as {{sim/src/demand/kernel.rs:Params.d_drop|0}} minutes if that's cheaper.

Exact rule: `docs/demand-mode.md` "Route choice and getting to the station", `docs/demand-kernel.md` "Access and station-to-station times". Driving to the station happens at the home end. The far end of a trip is a drop-off only. Trips between cities have their own version: `docs/regional.md` "Park-and-ride".
In the code: **main** `sim/src/demand/kernel.rs` `access_cost_min`, also `walk_min`, `rel_gamma` `sim/src/demand/kernel/access.rs` `build_access` `sim/src/demand/kernel/subzones.rs` `access_options`, `ride_fixed`
