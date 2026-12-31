# T-8545: free platforms at two-track stations. Recommendation: close, build nothing

Written 12-31 from the code of T-8278 (`.tw-trees/t8278`) and T-8492 (`.tw-trees/t8492`), with scenes run on T-8492's WASM of 04:09 and a count over 36 held saves. Nothing was built, so the changed rule itself was never run.
Paths are under `trainworld/sim/src/track/`, line numbers from t8278.

**The fault is real in the code. At a two-track station it costs a player no trains in any scene I ran, and the fix could make a line's trip up to 60 s longer for nothing.**

## 1. Is it true?

Yes.
- `place_users` (platgoal.rs:256) adds up three things per line: its stops from `line_plats`, the list of platforms at its ends (`RunStop::lit`), and platforms it passes without stopping (`through_places`).
- `line_plats` is filled by `runs_plats` (runs.rs:1625), which keeps a stop only where that side has two or more platforms. On a plain double each side has one.
- So a line that stops at a two-track station, or ends there on one platform, counts nowhere. A line that passes without stopping does count.

`place_users` has one caller, `free_platforms` (wasm/platforms.rs:891), which orders the platforms a new end may take.

## What a player sees

Double track, stations at 1, 8 and 15 km, the new line ending at the middle one. Trains per hour are both lines together, with more trains asked for than fit.

| Scene | Today | With the other line counted |
|---|---|---|
| **Terminal, two lines end there** | both lines get both platforms, 26.7 | the same: a pair is the only choice (`choices(2)` of two tracks), so the count decides nothing |
| **Terminal, automatic crossovers off** | not run at a Terminal | by reading, the same: both platforms where both have a way in and out, else only its own |
| **No Terminal, two lines end there from the same direction** | both on one platform, 15.0 | the other platform has no way in yet, and no crossover is laid for a single platform (`lay_way_out` is for pairs), so it stays |
| **The same, with crossovers both ways already there** | both on one platform, 15.0 | by reading, the new line moves to the other one. Still 15 at most (below) |
| **No Terminal, two lines from opposite directions** | already on a platform each | the same |
| **A line passing through or stopping both ways** | it uses both platforms | both count one, so nothing changes |
| **A line stopping one way only** | the platform it passes counts, the one it stops at doesn't | both count one. It runs past both, so neither is better |

**Why sharing costs nothing without a Terminal:** the station has turning places for half its platform tracks (`turn_places`, capacity.rs:432, rule E7). For two tracks that is one place for every turning line together, whichever platform each stands on. This matches T-8492's plan, which measured the same trains with two lines sharing and apart.

**Clicking the other platform by hand** in the "same direction" scene gave 13.6 an hour, not more: trains ran on to the end of the track to turn, and passed the first platform on the way.

**One case where the count could help on two tracks (by reading only):** another line uses just one of the two platforms, such as a loop set One way. A turn on a platform other lines run through takes 25 s more (`CROSS_TURN_S`), so 13.6 trains an hour in place of 15.0. It also needs crossovers to the other platform already there. New loops start Both ways where the track allows it.

## Three or more tracks

The same gap exists where one direction has a single platform, such as three tracks with the middle one set the other way. There a station has two turning places, so standing apart does matter: 25.6 an hour against 15.0.
- I got both figures from today's code, depending on how the crossovers had come to be there. I did not work out which part of that is the missing count.
- Laid fresh, the second line can't reach another platform, so counting alone changes nothing.
- A control, three tracks with the middle one set the same way as the arriving trains: both platforms are counted today, and two fresh lines still share one (15.0), for want of a crossover.

## Held saves

36 held saves, opened on master's WASM of 12-30. A "shared end" is two or more lines ending on the same platform and side of a station without a Terminal.
- 26 shared ends. In 25 of them that side has one platform, which is this task's case. Many are the same station in successive saves of one player.
- I looked at the tracks in 9 of the saves, covering every game that has one (16 of the 25): **all are on two tracks**, where sharing costs nothing. None is on three or more.

## 2. The simplest model, if it is ever wanted

**Invariant: a line uses the platforms its stored stops name (`RunStop::keys`), plus those it runs past.**

In `place_users`, the two reads (`line_plats`, and `lit` of the last stops) become one: `keys()` of every stop in `line_runs(l)` at the station. `keys()` (runs.rs:298) is the stop's list, or else its one platform. Nothing is stored, and one function gets shorter.

**Why not ask `LineSvc::stop_platform` (T-8527)?** It answers from the worked-out service. `place_users` runs in the middle of an edit, on sketched lines whose service isn't worked out yet, and must count planned lines too. The stored stops are right at that moment.

**Why not drop the filter in `runs_plats`?** `line_plats` means "stops where there was a choice", and its other readers want that:

| Reader of `line_plats` | Why one-platform sides are left out |
|---|---|
| platgoal.rs:243 `plat_uses` | the route search's lean, asked per side. With one platform on a side there is nothing to lean to (`aimed_platform` returns first) |
| platgoal.rs:260 `place_users` | no good reason: a new end chooses among all tracks, whichever side serves them. This is the fault |
| net/store.rs:996 `StopRules::plats` | picks the route check and search hold a line to (`picks_at`, `run_at_picks`). One platform needs no pick |
| wasm/platforms.rs:351, :392, :410, :1156 `station_platforms` | the platform buttons, shown where there is a choice |
| save/migrate_runs.rs:479 | platforms handed on when an old save is converted |
| net/edit.rs:654, :689; net/store.rs:152, :554; runs.rs:1675, :1683 | clearing, creating, checking and filling it |
| tests: wasm/exact_tests.rs:1410, :1446, :1447; wasm/stand_in_tests.rs:88; wasm/stubturn_tests.rs:1097, :1101 | |

## 3. Which lines could move

Never on opening a current save, and never a line standing on its platform while another is edited: `pick_free_platforms` acts only on an end the edit just made (`EditFrom::gave_end`, not picked, no list yet). `second_platforms` (a station gets a Terminal) only adds a platform beside the line's own.
What would move is a new end at a station without a Terminal whose other platform can already be reached. It could take up to 60 s more per round trip (`FREE_PLATFORMS_S`). On two tracks it gets no more trains for that, outside the One way case above.
Old saves whose conversion lays crossovers go through the same choice (`wasm/mend.rs:438`), and so do networks laid fresh.

## 4. Tests whose expected results would change

None that I can name from reading, but not run.
- `wasm/stop_edit_tests.rs:247`, `:248` (the only direct tests of `place_users`) count a line that passes without stopping: unchanged.
- `two_lines_past_a_seven_track_fan` (wasm/crossover_tests.rs) ends its lines at a seven-track station with lists or several platforms a side: should not change.
- A test laying two lines to the same two-track end with crossovers both ways could change. Only `agent_cargo.py test --full` would tell.

## If it is built anyway

- Not before T-8498 (it holds `platforms.rs` and `plats_tests.rs`), T-8278 and T-8492 have landed.
- It should come with a reason to move: skip the choice where standing apart gives no extra turning place. That is one more condition, for a case no held save shows.
- Production files: `trainworld/sim/src/track/platgoal.rs#place_users`, and one case in an existing test. Rule rows: 0 added, 0 removed.
- About 35 minutes, Gemini Neon, with the full Rust tests.

## Deletes

Nothing if closed. If built: the `line_plats` read and the separate `lit` read in `place_users`.

## What the player will see

Nothing changes.

## Not asked for

At a station with three or more tracks and no Terminal, a second line ending there shares the first one's platform even where the count works, because the game lays no crossover for a single free platform. In my scene that was 15.0 trains an hour; clicking the free platform gave 26.4.
It is the same missing piece as point 4 of `T-8492-plan.md`. One of the 26 shared ends in the held saves has a second platform on that side, so I would not file it on its own.

Edit time: no change. Derived state: none. Goals: none further away.

Scripts and output (they go with the session): `C:/Users/anita/AppData/Local/Temp/claude/s/702511702851/scratchpad/t8545/`.

VERDICT: simplest (close without code)
