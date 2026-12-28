# T-7549: why real network lines "can't turn back at an end" (Sydney, Melbourne, Chicago)

12-27, read only: code, logs and small scripts, no sim run. Scripts and output: artifacts/trainworld/scratch/t8073/ends/ (`causes.py` ->
s.txt, m.txt, c.txt; `refused.py`). **Known** = in a log or the code. **Guess** = fits, not proven.
The first build's model is overwritten by the build after the drops, so no file shows the track these lines failed on.

## Which check says no
Known. 55 of the 56 lines fail as `NoWayBack` with nothing stored for the way back (`net/validate.rs` 672): no round trip was ever found.
The other is Melbourne's "Western Victoria" (`LinePath`). `realsave` asks for the crossovers in `cycle_line` (`wasm/mend.rs`), and it goes wrong in two ways:

1. **Laid, then the whole edit refused: 7 lines** (Melbourne). The log names the fault. The line is left with no crossover and nothing else is tried.
2. **No crossover laid and no refusal: 48 lines, and the `LinePath` one.** `cycle_line` throws the answer away (`let _ = api.lay_line(.., refuse = false, ..)`), and
   the log counts the line under "turnbacks laid". By reading, the check is `turn_fits` -> `turn_room` (`net/propose.rs`, `net/xo_room.rs`):
   no free stretch of about 26 m (1.5 m off the platform, 19.6 m of crossover, 5 m to a node) before the next platform, or within 450 m past a junction.

| End | Lines | What refuses | On what track |
|---|---|---|---|
| Flinders Street 1 | 6 (HBE x4, MDD, CCL) | **Known:** `NodeHeading`: at the node the crossover adds, the track's direction is off by more than 0.003 rad | east or west throat of platform 1; final model has pieces of 22 and 26 m there |
| Flinders Street 3, 4, 5, 6 | 27 | no spot, or cleared by a like line that ran (guess) | 200 m platforms of 10 "stations" within 350 m, final pieces 16 to 58 m between junctions |
| Glen Waverley | 5 | no spot (guess) | "Glen Waverley 1" and "2" are two stations 149 m apart on one track, each with a 200 m platform: they overlap |
| Craigieburn | 4 | no spot (guess) | the same, 155 m apart |
| Berowra | 4 | no spot (guess) | "platform 2", "platform 3" and "Berowra": three stations within 140 m |
| Chicago, in the Loop | 2 | no spot (guess) | Orange at Harold Washington Library (30 to 55 m pieces between junctions), Purple at Clark/Lake |
| Chicago, Howard | 1 | no spot (guess) | the junction stands 90 m from the stop, 30 m past the platform, or nearer |

**Not Linden or Midway**: lines that ran end there from the same next stop in the same direction, with 1,059 and 1,837 m to the next stop.
Most lines have two doubtful ends, so the "Lines" column can't be added up.

## Causes, worst first (56 lines, each counted once)

**A. One place is two or more stations on the same track: about 41 lines (Sydney 8, Melbourne 33). Guess, strong pattern.**
- OSM marks where each platform's trains stop, and names it by platform. Each name becomes a station with a whole platform (200 m), 20 to 180 m from the next.
  No walk for a turn goes past a neighbour's platform (`anchor_obstacle`, `tracks_into`).
- 38 found by the script (35 m sideways of the straight line to the next stop, inside platform + 27 m); Ballan, Sunbury and Broadmeadows 2 added by hand, on curves.
- Control: in Melbourne 35 of the 43 left-out lines have such an end, 48 of the 128 that ran. Sydney 8 of 10 against 14 of 27. So it raises the risk; it does not decide alone.
- Place: `load_osm` (realnet.py), names compared exactly. **T-8094 takes this away.**

**B. The builder leaves too little track at an end, and never checks it: 3 lines (Chicago), and what Flinders Street becomes after T-8094. Guess.**
- `track_model` (realshared.py, `side_off`) puts the junction at half a platform + 30 m, or 0.4 of the way to the next node if that is less (at least 15 m).
  The best case leaves 30 m where 26 is needed. The other case is only counted: "junctions inside a platform's clearance (no room)", 108 in Melbourne, 57 in Sydney, 27 in Chicago.
- **Known fault, no lost line tied to it:** it uses half the platform at a dead end too, where the game's platform reaches the whole way (`platform_reach`). A 200 m platform
  gets its junction at 130 m, inside the platform.

**C. A crossover is laid and the edit refused: 7 lines (Melbourne), but most of the old list, 35 of 51.** Known from the logs.
- Flinders Street 1 (6) and tram 96 at a junction (`PlatformRoom`, 35.9 m).
- The 51 lines of T-7569: hon 5 of 5, tor 3 of 6, ber 6 of 7, mos 5 of 6, osa 7 of 9, mad 1 of 2, sai 8 of 15, fuk 0 of 1. Faults: curve too tight 19, bad angle at a node 9,
  other 7. So "next stop too close" (T-7549.md) is not what the logs say for these.
- Guess: many are faults of the old track, seen again when it is cut. "Curve too tight" is reported at points 11, 15 and 26 of a piece, and a crossover has only a few points.
- Place: realsave.rs 531-543, one `apply` per line, all or nothing.

**D. Real next stop too close: 2 lines** (tram 11, Regent Street, 91 m to the next stop). The old cause 9. Guess.

**Not explained: 3 lines.** Sydney M1 and T4 and one Belgrave line: for both ends, a line that ran has the same last stop, next stop and direction. Probably on another pair of tracks or
platform. It also shows that "a like line ran" is not full proof for Linden and Midway.

## What is on the way
- **T-7751 landing 2: none.** It makes the search ask the placer's own question, so it offers fewer turns. Its 30 test clicks laid the same crossovers as master.
  It adds a spot only where regular meets high speed track, or stops one very wide S from being too tight. It could still help a line where a refused round used up the 32.
- **T-8094: up to 41, cause A.** A place becomes one station, and both directions of a route one line. It doesn't promise these lines, and two risks remain: Flinders Street then has
  all its ending trains at one place, which is cause B, and the 6 at Flinders Street 1 may still be refused (C). Chicago has no platform names, so nothing changes there.

## The rule
**Where a line turns, the builder leaves room for the crossover, by the game's own measure; when a crossover is refused, the next place is tried; and a line lost anyway is named.**

## Smallest fix that covers the cousins
1. **T-8094 as planned**, then build the three cities again. Decide the rest on that count.
2. **`track_model`: one function for the room an end needs** (the game's reach: whole platform at a dead end, half elsewhere, + 26 m + slack). `side_off` uses it on a side where a line
   turns. Where the next node is too near, keep one platform track there and no junction. Covers trams and the Loop where there is any room at all. About 40 lines of Python.
3. **`cycle_line`: on a refusal, leave that turn out and search again**, as `lay_input` does for a turn that doesn't fit, and return why when nothing was laid. If the guess in C holds,
   the better fix is that cutting a piece never reports a fault the whole piece had. Look at that first: one logged case each of `RadiusTooSmall` and `NodeHeading`.
   In the game, T-6898 (a refused turnback shows the wrong issue) is the same refusal.

## The 41 shipped networks on a rebuild
- Today: 51 lines in 8 cities would stop, and `build` would drop them without failing (T-7569.md). `ship` refuses a city that loses service it has, so players keep the old files.
- Step 1 changes Madrid most (447 to 369 stations) and Osaka slightly; it may help Madrid's C-5. No other shipped city changes.
- Step 2 moves junctions in every city, so all 41 need the count of running lines before any is shipped. It may help some of the 16 that have no refusal.
- Step 3 is the one for the 35 refused. It lays nothing new for a line that is not refused.

## The report must count this
`report` (realauto.py 786) divides running lines by the lines **left after the drops**, so Melbourne passes with 43 of 171 gone. Instead:
- Keep the first net's lines: `lines_first`, and `left_out`: [{name, both ends, reason, refused fault}] from each build's log, before the next one overwrites it.
- `routes_lost` = route names in the first net with no running line at the end; `stations_lost` the same. **`pass` is false when `routes_lost` isn't empty**, and PASS_RUNNING is measured on `lines_first`.
- Keep the first build's `*_corridors.json` when lines are dropped (`<city>_first_corridors.json`), so the next diagnosis has the track.

## The run that settles what is open
Chicago alone, first build only: `net`, `geom`, `corridors`, `realsave --shared` into a scratch REALNET_OUT, no `drop`. Read the pieces at Howard, Harold Washington and Clark/Lake.
- Less than 26 m between platform and junction at all three: cause B, do step 2.
- 26 m or more at one: B is wrong there. Print `turn_room`'s answer for that line (needs a Rust build).
- If Linden or Midway has two platform tracks with a junction inside 120 m: they are part of it after all.
Then Melbourne after T-8094: the 41 run = A proven; they stop with no refusal = B at Flinders Street; they are refused = C.
