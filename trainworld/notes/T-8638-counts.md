# Suburban lines with no known frequency: how many trains they ask for

The starting networks copy real railways from OpenStreetMap. Most suburban lines there have no frequency written down. The game then gives each such line about 7 trains an hour at busy times, whatever else runs on the same track. Where many lines leave one station on one pair of tracks, that comes to far more trains than the tracks can carry, so the game lays extra track that isn't there in real life.

**What is counted.** 465 suburban lines in 32 cities have no known frequency. All figures are trains an hour, one way, at the busiest time. One double track (one track each way) carries about 25 an hour. Each row is taken where that railway is most crowded. Smaller cuts aren't listed. "Run in the last build" is what the lines really got in the newest finished networks.

**The suggested rule.** Lines with no known frequency keep their 7 or so, unless the tracks on the map would get more than three quarters full. Then those lines share what is left equally, and no line drops below 2 an hour (one every 30 minutes). Lines with a known frequency never change.

| City | Railway | Lines without a frequency | Asked today | Run in the last build | Double tracks on the map | They carry | Double tracks planned today | Asked with the rule |
|---|---|---|---|---|---|---|---|---|
| Saint Petersburg | Vitebsky station | 11 | 80 | 85 | 1 | 25 | 6 | 22 |
| Saint Petersburg | Ladozhsky station | 6 | 42 | 22 | 1 | 25 | 3 | 19 |
| Saint Petersburg | Finlyandsky station, east | 6 | 42 | 23 | 1 | 25 | 3 | 19 |
| Saint Petersburg | Moskovsky station | 5 | 31 | 22 | 1 | 26 | 3 | 19 |
| Saint Petersburg | Baltiysky station | 4 | 29 | 24 | 1 | 25 | 2 | 19 |
| Moscow | Paveletsky station | 11 | 71 | 31 | 2 | 50 | 6 | 28 |
| Moscow | Leningradsky station | 9 | 49 | 23 | 2 | 50 | 4 | 31 |
| Moscow | Savyolovsky station | 7 | 49 | 21 | 1 | 25 | 4 | 19 |
| Moscow | Outer ring, west side | 4 | 27 | 24 | 1 | 25 | 2 | 19 |
| Moscow | South from Tsaritsyno | 4 | 25 | 24 | 1 | 25 | 2 | 19 |
| Osaka | Bridge to Kansai Airport | 6 (and 8 trains of other lines) | 40 | 32 | 1 | 25 | 4 | 12 |
| Osaka | Nankai line near Kaizuka | 7 (and 8 trains of other lines) | 26 | 15 | 1 | 26 | 3 | 12 |
| Osaka | Around Nishi-Maizuru | 5 | 31 | 33 | 1 | 25 | 3 | 19 |
| Barcelona | South through Gornal | 8 (and 19 trains of other lines) | 54 | 18 | 1 | 32 | 3 | 16 |
| Rome | South-east through Ciampino | 7 | 31 | 16 | 1 | 25 | 3 | 20 |
| Brussels | Lines S5, S7, S9 and S19 | 4 | 26 | 23 | 1 | 25 | 2 | 19 |
| Lisbon | North from Santa Apolonia station | 5 | 28 | 28 | 1 | 25 | 2 | 19 |
| Melbourne | City centre | 6 (and 50 trains of other lines) | 22 | 9 | 2 | 61 | 5 | 9 |

**Whole cities**, lines without a frequency only:

| City | Lines | Asked today | Run in the last build | Asked with the rule |
|---|---|---|---|---|
| Saint Petersburg | 39 | 272 | 227 | 144 |
| Moscow | 49 | 305 | 217 | 198 |
| Osaka | 118 | 660 | 675 | 599 |
| Barcelona | 12 | 78 | 42 | 40 |
| Melbourne | 17 | 53 | 41 | 33 |
| Rome | 26 | 84 | 67 | 71 |
| Lisbon | 13 | 55 | 60 | 46 |
| Brussels | 13 | 85 | 85 | 78 |
| All 32 cities | 465 | 2,601 | not counted | 2,215 |

- Fukuoka and Madrid lose 1 or 2 trains an hour. The other 22 cities don't change, Berlin, Nagoya and Chicago among them.
- Extra double track planned only because too many trains are asked for: about 580 km in all today (240 km in Saint Petersburg, 190 in Moscow, 90 in Osaka), about 5 km with the rule.
- In most places the trains never fit anyway: Moscow's Paveletsky lines ask for 71 and run 31. There the rule takes away track more than trains. Vitebsky is the big exception: its 85 trains really run, on extra track.
- Taiwan isn't in here. Its lines already have a lower guess of their own, 1 train an hour or less.
