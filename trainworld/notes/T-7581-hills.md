# Will people ride cable cars, and hills in demand (12-27)

Anita, 12-27: "since cable cars are so slow, will people ever ride them? do we currently slow down car travel through rugged terrain? that might be a way to help with getting some people to choose cable cars."
**Left as it is for now** (hers, 12-27: "we can leave it as is for now i think"). Nothing was run in the game: shares are worked out by hand from the mode choice formula (docs/demand-mode.md 4.3).

**Corrected the same day: this was measured already** (notes/T-7723.md, 12-26, which I had missed). Against a route planner, hills show no gap on drives under 30 km of road, and long hill drives are 1.5 to 2.5 times too fast in the Himalaya and the Andes. So the rows below with cars 1.8 to 2.5 times slower are not backed by data for trips as short as a cable car's: count on the rows without them. Hers, on doing it: "at this pt in time im just not keen on adding another parallel system for solving the same sort of problem", then, told of T-7723: "sure we can do 7723 whenever."

## What the game does with hills today

- **Local drives**: the road's length is routed on OpenStreetMap, so switchbacks count. Its speed goes by density alone, so a hill road is as fast as a flat one. Read from the packs for real cable car lines, road over straight line: La Paz 1.48, Medellin 1.52 and 1.76, Caracas 1.48, Rio 1.39, flat Ecatepec 1.21.
- **Walking**: 6 km/h, straight line x 1.3, round water. No climb at all.
- **Long drives between places** do slow on slopes: `1 + (slope - 3) / 6` off highways (`speeds`, pipeline/market_drives.py).

## Shares, by hand

All of a trip's people; default fare, a cabin every 12 s, 40 s a station, no boarding cost, ownership and parking as shipped. Home and job densities for parking are assumed. "300 m" and "600 m" are the walk at each end.

| Trip | Cable ride | Drive | Cable share, 300 m / 600 m |
|---|---|---|---|
| La Paz red line, 2.2 km | 7 min | 10 min | 53% / 30% |
| the same, cars x1.8 slower | | 17 min | 61% / 35% |
| the same, and walking 10 min longer per 100 m climbed (400 m) | | 17 min | 79% / 60% |
| Medellin line J, 2.7 km | 9 min | 12 min | 58% / 36% |
| the same, cars x2.25 slower | | 28 min | 73% / 49% |
| Small mountain town, 3 km | 10 min | 7 min | 25% / 12% |
| the same, cars x2.5 slower | | 18 min | 54% / 33% |
| 10 km, dense | 34 min | 28 min | 52% / 40% |
| 10 km, spread out | 34 min | 15 min | 18% / 12% |

So: people ride short lines in dense places with no change. Hills matter most in small mountain towns for the car, and on short steep trips for the walk.

## If it becomes a task

- It is demand, so the orchestrator's to place, and Anita's to say yes to: figures change in every hilly city, for all transit.
- One slope per 2 km zone slows its cars; the walk needs the height difference between the two ends. Both together, or a steep trip sends drivers to walking.
- The slope grid of the long drives (`slope60.npy`) reads towers as hills: Manhattan 6.25 degrees, La Paz 7.75. Local use needs the terrain classes' bare earth (`terrain-fine-world`, docs/data-register.md).
- Buses share the car's speeds (`shared/mod.rs`), so they would slow too.
- The walk to a station would climb as well, or a station up a hill is too easy to reach.

## For cable stage 5

The first design gave cable cars no boarding cost, as ferries. As track, a cable station would pay a train's 2 + 2 minutes unless stage 5 says otherwise. My pick is none, as in the 11-27 design (notes/T-4334.md 3.4): it matters on a 7 minute ride.
