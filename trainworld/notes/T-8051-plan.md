# T-8051 plan: a line 0.5.2 sent round takes its short way

**No-go: no code. Master already does what the goal asks.** T-7960 (04bc2a9ca, 12-27) routes such a line again when its track is set to both ways.
The task was filed from the 0.5.2.1 trial build, which has T-7906 but not T-7960 (plan-0.5.2.1.md leaves it out).

**Differs from her words, so say it when closing:** her 12-25 decision (DECISIONS.md, "when the detour work is done", point 2) covers saved lines too.
Opening the save still doesn't mend this kind. Section 2 says why I'd leave it.

## What I ran
Read-only: both saves opened in Node with WASM that was already built, in memory, nothing written. No build, no game.
Line L, from station 7 (Q) to station 8 (N), metres run / shortest:

| Step | r0521 (0.5.2.1) | t7997 (master 48a8c1507) | t8011 | t8024 |
|---|---|---|---|---|
| Save opened, track 1 still one way | 5,092 / 1,673 | same | same | same |
| Track 1 (pieces 2 and 3) set to both ways | still 5,092 | **no detour** | no detour | no detour |
| Then one way again | still 5,092 | **no detour**: the way back stops at the station's other track (node 9) | no detour | no detour |
| Undone twice | as opened | as opened | as opened | as opened |

On r0521 and t7997 only: `oneway2-052.save` (three lines) gives the same for the first two rows. Setting only track 2 (pieces 4 and 5) to both ways mends
nothing: the stop is on track 1.
Not run: the same clicks in the game's own panel, and taking the stop off and adding it back (the task says that works).

## 1. What keeps the line on the detour
- **Stored:** both runs stop at the same node, track 1 (8), on the same side, plus the path and return routed for that. No pin, waypoint or exact mark.
  The way back passes the station, turns, and comes in the one way track 1 allows.
- **After a load:** `move_unserved_one_way` (`runs.rs`) moves a stop only where one run's stored side no longer fits its platform. Here both sides fit, because
  0.5.2 stored them after routing round. So nothing is moved, and the route is valid.
- **After both ways, on 0.5.2.1:** the line still runs and its stops are fine, so nothing asks for a new route. On master, `lines_shortened` (`impact.rs`)
  sees that the opened track is on a shorter way for a line with a detour, and `rederive_ops` routes it.
- **Can the game tell who chose it?** Only partly. It can tell that the player marked nothing: `routed_by_game` (`wasm/mend.rs`) checks for exact, waypoints,
  picked platforms, one-way stops and removed crossovers. It can't tell that 0.5.2 made it: nothing in the save says so, and a player whose own
  one-way track leaves only the long way stores the same thing.

## 2. The rule
**An edit that opens a shorter way for a line on a detour moves the line onto it.** That is R32 as it stands ("give a shorter way"), with R21 (quickest round
trip) and R44 (a stop only where its platform serves that way). Rows added, changed, removed: 0.
- **"Much longer" is already one definition:** `detour_limit` (`net/detour.rs`), over 1.5 times as far and over 2 km extra, and slower. The warning, the load
  and the edit all use it.
- **Mending on load, looked at and left out:**
  - The step exists (`relay_detours`) for saves below level 116. 0.5.2 saves at 118. Raising that number is not enough: I opened both saves as level 115
    and the detour stayed. By reading, that step routes the stops as stored and never moves one to the station's other track.
  - It would need a second case in `move_unserved_one_way` (both runs on one side, one of them on a detour, another track of the station free), deciding
    which run moves, and a save level so it runs once. My guess is 20 to 30 lines, a held-saves run, and about 60 minutes with Opus.
  - It moves stops in saves on a guess about who chose the route, for a fault that could only be made while 0.5.2 was live. Her rule on rare leftovers
    (main fix landed, no player hit it) says stop here.

## 3. How many players
Not known, and no sign of any. 0.5.2 went live 12-26 15:35; handoff.md has 398 plays by 17:05 that day and 7 crash rows, all refused graphics. A detour
leaves no crash row, so those counts can't show it. I found no player report of it in the notes. It needs a station over two separate
single tracks, a normal line through it, and one track then made one way. The window for new cases closes when 0.5.2.1 is out.

## 4. Stops and waypoints
Stops only. A waypoint stands on the track the player clicked (R25), and a stretch with a waypoint on it is never called a detour, so a waypoint
that sends a line round is the player's choice and stays. Nothing to build for either.

**Waits for nothing.** T-8011 (`t8011`) puts a line's runs behind one type (`circuit`) in `runs.rs`, `impact.rs` and `load.rs`; its built WASM gives the same results
above, and so does t8024's. T-8017 and T-8050 change the same lists later: `a_line_on_a_detour_takes_a_shorter_way` (`impact_tests.rs`, track "turned back")
guards the rule through both. If the load mend is ever wanted, it goes after T-8050, or it is written three times.

## 5. The warning
Today, in the line panel: "Trains go 5.1 km from Q to N, which are 1.7 km apart by track." It says what is wrong and not what to do. No ring is drawn here,
since no single junction is to blame.
- **I'd leave it.** Her decision of 12-25, point 3, asks for a "what to try" only where one crossover would fix it. The advice that works here is wrong for most
  other detours, and telling them apart needs new code.
- **Draft, if wanted anyway** (new, same shape as "Try: build a crossover next to the station"): "Try: remove {station} from the line and add it back"

## What the player will see
- **0.5.2.1:** the line opens with the detour and the warning. Removing the stop and adding it back cures it; both ways doesn't.
- **The next update from master:** it still opens so. Setting the track to both ways cures it, and it stays cured if the track is made one way again.

## Not asked for
None.

## Edit time and derived state
No change to either.

## Readers
Nothing is moved or shared, so there is no table.

## Deletes
None.

## Done
Close T-8051 by hand with the reason: "T-7960 mends it on an edit there; opening alone doesn't, on purpose". No new test, changelog item or doc change: T-7960's
changelog item ("a line on a long detour takes a shorter way when you build one") and docs/track-and-service.md "Long detours" cover it.
Minutes: 0. Builder: none.

The two blocks below are empty because nothing is built.

## Production files

## Test files

VERDICT: simplest
