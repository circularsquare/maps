# T-8413: why the united Korea save takes over six minutes to open
**Cause.** The save is from 0.4 (level 41) and opening it converts it. The conversion works out the whole round trip of most lines
again, up to 8 real searches per line, and this save's lines run over far more pieces than others' do. It happens once: opening the save made after that takes 6 s.

Measured 12-30 on master, one thread, on a busy computer (times vary by about 10%).
Scripts, logs and the counting patch: `artifacts/trainworld/scratch/t8413/` (`open.mjs`, `calls.mjs`, `prof.mjs`, `instrument.patch`).

## Time of each step (script, agent build: 399 s)
| step | s | what it does |
|---|---|---|
| passing tracks: one edit for 558 stations | 122 | routes lines over the new tracks: 49 s, then moves stopping trains to the outer platforms: 73 s |
| deriving the network | 66 | a return for each line saved without one: 156 searches, 48 s |
| mending old lines (118 lines) | 59 | 546 searches, 32 s |
| passing tracks, station by station | 50 | adds each of 558, then takes all off again (12 s), to make one edit of them |
| service | 43 | train counts worked out new; 3 s at the second opening |
| line repairs (38 lines) | 39 | 144 searches, 21 s |

## The searches
- 1,207 round trip searches, 227 s of the 425 s run that counted them. 101 of them, on 39 lines, take 149 s. Longest: line 61 (70
  calls), 867,000 states, 4.5 s. None ran into the memory limit. Loop lines cost nothing here (36 circle searches, 0 s).
- Exactly the same question asked again: 91 searches, 6 s. So T-8006's "ask each loop search once" is not the cause. What
  repeats is the same line, on a network that changed a little in between (tracks added, then platforms, then crossovers).
- 326 searches find no way, 59 s. 186 of them stop at exactly 20,000 states: the search asks only there whether there is a way at
  all (`NO_WAY_AT`, `net/cycle.rs`).
- Moving trains to the outer platforms searches 77 lines that have no way (24 s). 75 of them were already known to have none; the
  edit's first pass is given that list (`no_route`), `outer_plat_ops` isn't.
- 35 lines are searched twice in that one edit, about 49 s each time. The second trip differs by at most 5 s of travel time.

## Once, and compared with other saves (script)
| save | level | first opening | opened again | lines | pieces of track | pieces on a line's way out, median / most |
|---|---|---|---|---|---|---|
| united Korea | 41 | 399 s | 6.2 s | 161 | 13,845 | 211 / 2,302 |
| game day 324 | 41 | 260 s | 1.9 s (optimised build) | 164 | 4,733 | 52 / 379 |
| player-big | 105 | 6.8 s | not timed | 336 | 7,965 | 17 / 366 |

player-big is fast because it is a newer save: nothing is converted. Among the 0.4 saves the pieces per line decide it, with the
number of stations that had passing tracks (565 and 687). Stops per line are alike in all three (median 15 to 17).

## In the game
The optimised build (12-29, slightly older code) opens it in 265 s in Node, so about four and a half minutes on this computer, before city
data. Not run in the browser. The longest stretches with no news to the page: 79 s (the one edit), 41 s, 35 s. The loading card
gives up after 180 s of silence, or 600 s while it has a bar. I did not check which holds here. If it is 180 s, a computer 2.3
times slower would get the failure screen and could never open the save.

## Simplest fix
1. (Counted later and dropped, [T-8413.md](T-8413.md): edits in newer saves get dearer.) **Ask earlier whether there is a way**: `NO_WAY_AT` from 20,000 to 1,000. One number. Tried: searches without a way 59 to 31 s here,
   21 to 6 s on day 324. The opened network, saved again, is byte for byte the same on both. It also runs in every search of
   the pointer's tools, so `edit-work.mjs` has to show it costs nothing there.
2. **Give `outer_plat_ops` the `no_route` list**: about 5 lines, saves about 12 s more after 1. Not tried.
3. **Send a step per line in the one edit**, so the page hears something: a few lines, no change to the result. Not tried.

Together about 10% off, no more. Risk to routes: 1 and 3 none (1 is only when a proof is asked for). 2 only for a line that gets its first way
from the new passing tracks: none on Korea or day 324, and the mending step after it searches such a line again.

**Tried, not worth it:** sharing the search's distance tables between the lines of the one edit (`HopBounds::scoped`): same bytes,
at most 5 s, within the noise.

**Bigger, not advised now:** route each line once, after all tracks and platforms are in. It could save about 49 s in the one edit and
more in the steps before it, but it can change lines' routes and touches every 0.4 save. The time is spread over six steps, so no
single fix brings this save near 6 s. It is paid once per save, so I would do 1 to 3 and close the task.
