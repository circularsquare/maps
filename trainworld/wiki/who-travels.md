# Who travels

People have places to be. Every trip in the game starts as a person who wants to get somewhere, train or no train. Your network changes how they get there: [[how-people-choose]].

**Commutes.** Homes to jobs. Everyone with a job heads to one somewhere nearby, and nearer is likelier. A place full of jobs pulls harder, up to {{sim/src/demand/kernel/gravity.rs:PULL_CAP|0}} times the usual pull for its size. Past that some jobs stay empty, so a desert town with too many jobs on paper doesn't drag workers in from far away.

Each country has its own commute reach. The longer it is, the farther people go to work: {{pipeline/borders.json:commute_reach_km.HK}} km in Hong Kong, {{pipeline/borders.json:commute_reach_km.FR}} in France, {{pipeline/borders.json:commute_reach_km.JP}} in Japan, {{pipeline/borders.json:commute_reach_km.IN}} in India, and {{pipeline/borders.json:commute_reach_default_km}} where nothing better is known. Past the reach, jobs lose their pull quickly. On top of that, {{sim/src/demand/joint_solve.rs:LONG_SHARE*100}}% of workers everywhere commute {{sim/src/demand/joint_solve.rs:LONG_KM[0]}} to {{sim/src/demand/joint_solve.rs:LONG_KM[1]}} km to another town. People who work at home don't commute at all, and in some poorer countries that includes many people on their own farm or in their own shop.

**Errands and visits.** These are mostly short. The chance of going somewhere halves about every {{sim/src/demand/purpose.rs:ERRANDS_ROW.decay_m*ln(2)/1000|1}} km. The corner shop gets its street.

**Into town.** About {{sim/src/demand/everyday.rs:CENTRAL_SHARE*100|0}}% of errands and visits head for the dense middle of the city instead, where the department stores and theatres are. There the chance halves only every {{sim/src/demand/everyday.rs:CENTRAL_DECAY_M*ln(2)/1000|1}} km. Those are the long everyday trips a train can win.

**School, university, the doctor, the airport.** Each has its own reach. School is close, at {{sim/src/demand/purpose.rs:SCHOOL_ROW.decay_m*ln(2)/1000|1}} km to halve, and so is the doctor at {{sim/src/demand/purpose.rs:MEDICAL_ROW.decay_m*ln(2)/1000|1}} km. University is farther at {{sim/src/demand/purpose.rs:UNIVERSITY_ROW.decay_m*ln(2)/1000|1}} km, and airports farther still at {{sim/src/demand/purpose.rs:AIRPORT_ROW.decay_m*ln(2)/1000|0}} km. Big airports reach farther again. Past {{sim/src/demand/everyday.rs:AIR_FAR_FROM/1000000|0}} million passengers a year (not counting people changing planes), the reach grows with the passengers, up to {{sim/src/demand/everyday.rs:AIR_FAR_MAX|0}} times as far, and people come from up to {{sim/src/demand/everyday.rs:AIR_REACH_MAX_M/1000|0}} km away. Seoul goes to Incheon. The city end of an airport trip is half residents going home and half visitors going to a hotel or a meeting.

**Attractions.** Museums, zoos, theme parks, temples and castles draw visitors from across the city. The chance halves every {{sim/src/demand/purpose.rs:ATTRACTIONS_ROW.decay_m*ln(2)/1000|0}} km. There aren't many of these trips, but they are long and all go to one spot, so a station at the door helps. Each place has its visitors a year: a published count where there is one, otherwise a share of the outings of the people living nearby and the country's tourists, larger the more its Wikipedia page is read. Half the visits start at home and half where visitors eat and stay.

**Between cities.** Longer trips go by train, car or plane ([[between-cities]]), and neighbouring cities swap some commuters too.

**Zone lines and borders.** Inside a country, commutes and everyday trips cross from one zone to the next as if the line weren't there. A national border cuts them to {{pipeline/borders.json:national_default*100|0}}% in most places. A closed one, like the one between the two Koreas, has no trips across it.

How often people go out comes from each country's travel survey. How far they go is one rule for the whole world. Some of these trips happen more at certain hours: see [[rush-hours]] and [[weekends-and-holidays]].

Exact rule: `docs/demand-rules.md` "Who travels and where to" for commutes and everyday trips, `docs/demand-runtime.md` "Gravity between zones" for how commutes are worked out, `docs/zones.md` "Commutes between zones" for commutes across a zone line, `docs/regional.md` "The total travel market" for trips between cities. Each kind has its own rule.
In the code: **main** `sim/src/demand/kernel/gravity.rs` `gravity` for commutes, `PULL_CAP` `sim/src/demand/joint_solve.rs` `LONG_SHARE`, `LONG_KM` for long commutes `pipeline/borders.json` `commute_reach_km`, `national_default` `sim/src/demand/purpose.rs` `TABLE` for everyday trips' reach and rates `sim/src/demand/everyday.rs` `CENTRAL_SHARE`, `air_far` for big airports
