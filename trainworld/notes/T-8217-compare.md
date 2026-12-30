# T-8217: the capped search against the full one, player-big, 2026-12-29

**The same place and the same trip on all three lines (0% apart). The cap cut in on each of them.** One waypoint per line, the ones compare.patch names; none had to be moved farther.

| Line | Stops | Piece | Round trip before, s | With the waypoint, full / capped, s | Places looked at, full / capped | Winner found as number |
|---|---:|---:|---:|---:|---:|---:|
| 35 | 166 | 4022 | 51,954 | 69,183.6 / 69,183.6 | 330 of 330 / 16 | 7 |
| 89 | 105 | 4011 | 68,445 | 83,231.6 / 83,231.6 | 176 of 208 / 17 | 14 |
| 226 | 117 | 4002 | 38,517 | 58,090.2 / 58,090.2 | 158 of 232 / 16 | 1 |
| Test scene, 51 stops | 51 | 53 | 7,920 | 10,354.6 / 10,354.6 | 100 of 100 / 16 | 1 |

The other two times of day are equal too. Places are those of the last pass; the two short passes before it (up to 60 and 600 s over the least estimate) are the same in both.

What it does not show: on line 89 the winner was number 14 in order and the first good trip number 2, so it came 12 later, with 15 allowed. One waypoint per line cannot say how often the best comes later than that.

Run once in tree t8217 (`t8217_probe`, Bound::On); full output `artifacts/trainworld/scratch/t8370c/t8217-full.log`. The patch is out again: against its master commit the tree differs by the lines of `review/t8217.diff` only.
