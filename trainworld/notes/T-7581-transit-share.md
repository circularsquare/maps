# Transit share after 0.6, and ways to raise it (12-27)

Anita, 12-27: "in general people will see their city transit percentages go down from this update cuz no train actually gets better at catching people. we're lowering mainteannce costs for quiet lines so we are compensating peoples potential profit loss but not their percent of transit trips. do you have any ideas for how we could maybe boost this number?"
Proposals; nothing is decided. No game was run.

## Where the riders go

T-7995's runs (`artifacts/trainworld/scratch/t7995/*-next.json`, `*-new.json`), landing 7's numbers alone, by type and by km between stops (line km over stops less one):

| Lines | Typical save | Big save |
|---|---|---|
| All rides | -2.2% (-176,000) | -3.9% (-2.2M) |
| Train the Metro offer would list (under 2.55 km, 12 cars or fewer) | 36 lines, 6.8M riders, -0.1% | 154 lines, 53.7M, -2.4% |
| Other Train | 10 lines, 0.8M, -2.6% | 53 lines, 10.1M, -2.6% |
| High speed, stops under 6.5 km apart | 2 lines, 2.9M, -8.4% | 22 lines, 5.9M, -19.3% |
| High speed, farther | 1 line, 62,000, -7.4% | 26 lines, 4.4M, -14% |

Line riders are boardings, so they add up to more than rides. Those runs switch no line to Metro.

## Seconds a stop, from the type rows (start to start, stop included)

| Km between stops | Train today | Metro | High speed today | High speed new | Train new |
|---|---|---|---|---|---|
| 0.8 | 90 | 82 | | | 90 |
| 1.3 | 108 | 101 | | | 108 |
| 3 | | | 153 | 191 | 155 |
| 5 | | | 192 | 232 | 206 |
| 8 | | | 240 | 283 | 283 |

So Metro beats today's Train on close stops, and new High speed loses to the new Train under 8 km. By the ratio curve, at a 30% share, Metro brings 2 to 6% more riders on 5 to 15 km trips with stops 0.8 to 1.3 km apart.

## Proposals

1. **The load question also covers High speed lines with close stops** (T-7985 leaves them out): under 8 km to Train, under 2.55 km to Metro. No new system. It gives back most of what those lines lose. They need cars of the other pool, so the price must be in the question, and it must be looked up that these types may run on high-speed track.
2. *(Not needed, 12-28: with the offers taken, rides are 1 to 4% above today in the five saves measured; plan, "All six saves".)* **Boarding 2 + 2 minutes to 1 + 1**, if the share is still down once T-8004 has compared the games: `train_in_min`, `train_out_min`, two numbers, under the next rules. When 2 + 2 went in, 1 + 1 gave about 4% more rail trips than it in New York and in London (notes/T-3888.md "Ways back"). Against it: the same runs had New York's station entries at 2.8 times the counts and London's at 2, and trams gain too.
