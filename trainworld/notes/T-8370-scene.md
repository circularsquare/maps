# T-8370: the shape of Anita's Terminal, for the tests

From the track lead, 12-29, read off her save on 8800. Metres along a nearly straight west to east line, right hand running.

- Double track from -1250 to 0. **Corrected 12-29:** the nearest station on it is Astoria, plain and built, its middle at -141, between the double's junction at -332 and the crossover at -79. Then Court Square at -623 and Queensbridge at -1041, with a crossover -688 > -774 between them for the line's other turn. (This note first said the next station was far west. With Astoria close, the guard of change 3 switches T-8370 off.)
- At 0 the double becomes 7 tracks, at offsets 24, 14, 10, 0, -4, -14, -18 (north to south) from about 98 m on. In the piece 5 to 98 the north track of the double fans onto the 4 northern ones, the south track onto the 3 southern ones. Default ways: the 3 southern run east, the 4 northern west.
- Terminal, platforms 287 to 407 on all 7. The 7 tracks go on east to 605 and end there, no station.
- One built crossover before the widening: -79 on the south track to -5 on the north track.

**Expected with automatic crossovers on:** each of the 4 northern platforms alone, nothing laid. Each of the 3 southern alone, one crossover at most, the other leg at -5 > -79. All seven in any order, still only that one. The way turns back at the station every time and never goes on past it.

**Second half:** add built crossovers between platform tracks one at a time at 5 > 98, 104 > 204 and 224 > 282 (her save has one or two legs in each). No way is lost, and `line_issue` stays empty after `finalize_line_crossovers`.

On 8800's code (d734932d5) the first click on the northernmost platform lays 5 that nothing uses, and finalize then leaves `LinePath`. The replay on the real save is the track lead's, on the tree's WASM.

## The track lead's replay on landing 6 (5f2b463f9), 12-29 20:57

- **Without the extra throat crossovers, landing 6 is already right:** the 4 northern lay nothing, each of the 3 southern one with its other leg at -5 > -79, all seven in six orders only that one. So the first test is green on landing 6.
- **With the crossovers of the old rule built in the throat** (her save as it is) it is still wrong: the northernmost platform lays one past the station (580 > 479, round trip 990 s), so does the one beside it; the two southernmost run past the station and lose the turn back signs; all seven lit gave round trips up to 2,236 s and the fourth platform on the wrong side. The second test is red until change 1.
- **One more case for the end:** on the throat with those crossovers built, light all seven in the order 6, 0, 3, 1, 5, 2, 4 (0 = north). Every one is lit on the arrival side and nothing is laid.
