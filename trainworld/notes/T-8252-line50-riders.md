# Helsinki Line 50: "0 riders" (day 121 save)

## Finding

Line 50 (line id 56) does have riders in the solve. No fault found.

`demand_mem --lines` on the packed day 121 network (rail trips 229782, the same total as the report):

| row | city boardings | intercity boardings |
|---|---|---|
| 55 (Line 49) | 220.864 | 0.000 |
| 55:back | 329.345 | 0.000 |
| 56 (Line 50) | 254.787 | 0.000 |
| 56:back | 329.395 | 0.000 |

The file has no header. Its columns are line id, city boardings, intercity boardings (`sim/src/bin/demand_mem.rs:313`).
The last column is 0.000 on every line of this save, so reading it as riders gives 0. That this is what happened is
a guess. A line with two ways packed apart has two rows (`56`, `56:back`).

Run: network `.tw-trees/stack59/trainworld/sim/target/figures-trainsworld-helsinki-day-121.json` (12-29 08:28, read
only), `figures --network ... --rounds 3 --lines ...` built in tree t8232 (its uncommitted edits are under
`sim/src/track/wasm`, not the demand model). Not rerun on a network packed by master before t8065.

## The line

3 stops (Rohu, Toompuiestee, Tallinn Baltic station), hops 0.47 and 0.33 km, 10.57 trains an hour. Packed as two
one-way lines. Line 49 runs between the same stations (0.8 km).

## The save's stored figures

The save was written by v0.4.7.2. No 0.5.2.1 copy is held. `lineDays['56']` has fares on each of days 112-121
(0.032 on day 121), so that game showed riders. Line 49 (`lineDays['55']`) has fares 0 on all ten days.

## Other lines with no fares, 2+ trains

Stored fares of the last three stored days, all 0 with running cost above 0; trains from master's WASM. 41 saves, 1189 running
line entries with 2+ trains and stored days: 11 entries are zero, 3 different lines.

- Helsinki Line 49 (L55): 9 copies, days 106 to 121.
- United Korea day 1737: KTX Cheongnyong-Gyeongbu (L37, 3 trains) and KTX Cheongnyong-Honam (L120, 2 trains). Not
  looked into (stored fares only).
