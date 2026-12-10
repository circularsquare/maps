# Who travels

People have places to be. Every trip in the game starts as a person who wants to get somewhere, train or no train. Your network changes how they get there: [[how-people-choose]].

**Commutes.** Homes to jobs. Everyone with a job heads to one somewhere nearby, and nearer is likelier. A place full of jobs pulls harder, up to {{sim/src/demand/kernel/gravity.rs:PULL_CAP|0}} times the usual pull for its size. Past that some jobs stay empty, so a desert town with too many jobs on paper doesn't drag workers in from far away.

**Errands and visits.** These are mostly short. The chance of going somewhere halves about every {{sim/src/demand/purpose.rs:ERRANDS_ROW.decay_m*ln(2)/1000|1}} km. The corner shop gets its street.

**Into town.** About {{sim/src/demand/everyday.rs:CENTRAL_SHARE*100|0}}% of errands and visits head for the dense middle of the city instead, where the department stores and theatres are. There the chance halves only every {{sim/src/demand/everyday.rs:CENTRAL_DECAY_M*ln(2)/1000|1}} km. Those are the long everyday trips a train can win.

**School, university, the doctor, the airport.** Each has its own reach. School is close, at {{sim/src/demand/purpose.rs:SCHOOL_ROW.decay_m*ln(2)/1000|1}} km to halve. University is farther at {{sim/src/demand/purpose.rs:UNIVERSITY_ROW.decay_m*ln(2)/1000|1}} km, and airports farther still at {{sim/src/demand/purpose.rs:AIRPORT_ROW.decay_m*ln(2)/1000|0}} km. Big airports reach farther again. Past {{sim/src/demand/everyday.rs:AIR_FAR_FROM/1000000|0}} million passengers a year (not counting people changing planes), the reach grows with the passengers, up to {{sim/src/demand/everyday.rs:AIR_FAR_MAX|0}} times as far, and people come from up to {{sim/src/demand/everyday.rs:AIR_REACH_MAX_M/1000|0}} km away. Seoul goes to Incheon.

**Attractions.** Museums, zoos, theme parks, temples and castles draw visitors from across the city. The chance halves every {{sim/src/demand/purpose.rs:ATTRACTIONS_ROW.decay_m*ln(2)/1000|0}} km. There aren't many of these trips, but they are long and all go to one spot, so a station at the door helps.

**Between cities.** Longer trips go by train, car or plane, and neighbouring cities swap some commuters too.

How often people go out comes from each country's travel survey. How far they go is one rule for the whole world. Some of these trips happen more at certain hours: see [[rush-hours]].

Exact rule: `docs/demand-kernel.md` "Gravity between zones" for commutes, `docs/demand-plain.md` "Who travels, and where to" for everyday trips and attractions, `docs/regional.md` "The total travel market" for trips between cities. Each kind has its own rule.
In the code: **main** `sim/src/demand/kernel/gravity.rs` `gravity` for commutes, `PULL_CAP` `sim/src/demand/purpose.rs` `TABLE` for everyday trips' reach and rates `sim/src/demand/everyday.rs` `CENTRAL_SHARE`, `air_far` for big airports
