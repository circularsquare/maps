# Who travels

People have places to be. Every trip in the game starts as a person who wants to get somewhere, train or no train. Your network changes how they get there: [how people choose](how-people-choose.md).

**Commutes.** Homes to jobs. Everyone with a job heads to one somewhere nearby, and nearer is likelier. A place full of jobs pulls harder, up to 20 times the usual pull for its size. Past that some jobs stay empty, so a desert town with too many jobs on paper doesn't drag workers in from far away. They only ride if your network can also bring them back at some time of the day.

Each country has its own commute reach. The longer it is, the farther people go to work: 20 km in Hong Kong, 16 in France, 10 in Japan, 5 in India, and 10 where nothing better is known. Past the reach, jobs lose their pull quickly. On top of that, 1% of workers everywhere commute 50 to 150 km to another town. People who work at home don't commute at all, and in some poorer countries that includes many people on their own farm or in their own shop.

**Errands and visits.** These are mostly short. The chance of going somewhere halves about every 0.7 km. The corner shop gets its street.

**Into town.** About 20% of errands and visits head for the dense middle of the city instead, where the department stores and theatres are. There the chance halves only every 4.2 km. Those are the long everyday trips a train can win.

**School, university, the doctor, the airport.** Each has its own reach. School is close, at 1.0 km to halve, and so is the doctor at 1.4 km. University is farther at 2.4 km, and airports farther still at 14 km. Big airports reach farther again. Past 10 million passengers a year (not counting people changing planes), the reach grows with the passengers, up to 3 times as far, and people come from up to 150 km away. Seoul goes to Incheon. The city end of an airport trip is half residents going home and half visitors going to a hotel or a meeting.

**Attractions.** Museums, zoos, theme parks, temples and castles draw visitors from across the city. The chance halves every 5 km. There aren't many of these trips, but they are long and all go to one spot, so a station at the door helps. Nobody can walk or drive to Alcatraz, so its visitors stay home until you run a ferry or cable car there. Each place has its visitors a year: a published count where there is one, otherwise a share of the outings of the people living nearby and the country's tourists, larger the more its Wikipedia page is read. Half the visits start at home and half where visitors eat and stay.

**Between cities.** Longer trips go by train, car or plane ([between cities](between-cities.md)), and neighbouring cities swap some commuters too.

**Zone lines and borders.** Inside a country, commutes and everyday trips cross from one zone to the next as if the line weren't there. A national border cuts them to 5% in most places. A closed one, like the one between the two Koreas, has no trips across it.

How often people go out comes from each country's travel survey. How far they go is one rule for the whole world. Some of these trips happen more at certain hours: see [rush hours](rush-hours.md) and [weekends and holidays](weekends-and-holidays.md).

Exact rule: `docs/demand-rules.md` "Who travels and where to" for commutes and everyday trips, `docs/demand-runtime.md` "Gravity between zones" for how commutes are worked out, `docs/zones.md` "Commutes between zones" for commutes across a zone line, `docs/demand-rules.md` "Between cities" for trips between cities. Each kind has its own rule.
In the code: **main** `sim/src/demand/kernel/gravity.rs` `gravity` for commutes, `PULL_CAP` `sim/src/demand/joint_solve.rs` `LONG_SHARE`, `LONG_KM` for long commutes `pipeline/borders.json` `commute_reach_km`, `national_default` `sim/src/demand/purpose.rs` `TABLE` for everyday trips' reach and rates `sim/src/demand/everyday.rs` `CENTRAL_SHARE`, `air_far` for big airports
