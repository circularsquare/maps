# T-8370: the shape of Anita's Terminal, for the tests

From the track lead, 12-29, read off her save on 8800. Metres along a nearly straight west to east line, right hand running.

- Double track from -1250 to 0. A plain first station on it far west, with a crossover -688 > -774 behind it, so the line has its other turn there.
- At 0 the double becomes 7 tracks, at offsets 24, 14, 10, 0, -4, -14, -18 (north to south) from about 98 m on. In the piece 5 to 98 the north track of the double fans onto the 4 northern ones, the south track onto the 3 southern ones. Default ways: the 3 southern run east, the 4 northern west.
- Terminal, platforms 287 to 407 on all 7. The 7 tracks go on east to 605 and end there, no station.
- One built crossover before the widening: -79 on the south track to -5 on the north track.

**Expected with automatic crossovers on:** each of the 4 northern platforms alone, nothing laid. Each of the 3 southern alone, one crossover at most, the other leg at -5 > -79. All seven in any order, still only that one. The way turns back at the station every time and never goes on past it.

**Second half:** add built crossovers between platform tracks one at a time at 5 > 98, 104 > 204 and 224 > 282 (her save has one or two legs in each). No way is lost, and `line_issue` stays empty after `finalize_line_crossovers`.

On 8800's code (d734932d5) the first click on the northernmost platform lays 5 that nothing uses, and finalize then leaves `LinePath`. The replay on the real save is the track lead's, on the tree's WASM.
