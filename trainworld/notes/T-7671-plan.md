# T-7671 plan: a turn beyond a line's last stop is that end's turn, whether trains stop there before or after it

Cause: notes/T-7671.md. Revised 12-24 after notes/T-7671-check.md; each of its claims used here was read in the code. Nothing was built or run, and Dale X's save was not looked at, so that his line is in this state is inferred.

## Rule

**A reversal on track beyond a line's last stop is that end's own turn, whether trains stop there before or after turning. An end has one own turn.**

At an own turn's end riders disembark, trains stand one turnaround at the platform, and the place where they reverse gets no limit or stand of its own. Every other reversal keeps its limit and its turnaround.

**"Beyond", read in one place.** One function, `turn_beyond` in `net/validate.rs`, looks at the path between two passes of the last stop's station: trains leave the station by one side, reverse, and come back in by that same side, passing no other listed stop. `own_platform_again` already compares sides this way (`home_side`, `back_home`).

- Stop first, then turn: the stretch is the start of the next run, from leaving the stop to first coming back through it.
- Turn first, then stop: the stretch is the end of the arriving run, from its last pass through the station to its stop there.

| Line | Way out | Way home | Riders at C |
|---|---|---|---|
| A, B, switchback X, C (loop) | X comes before trains ever reach C, so it is not beyond: keeps its limit and turnaround | as today (see "Left as it is") | as today |
| A, B, X, C, tail Y, stop then turn | X keeps its limit | Y is C's own turn, as today. X keeps its limit | disembark, as today |
| A, B, X, C, tail Y, turn then stop | X keeps its limit. **Y is C's own turn (new)** | **X keeps its limit (new)**: today it is taken as C's turn, being the first reversal after C | **disembark (new)** |

If trains turn beyond the stop both before and after it, the turn after is the end's own, as today, and the one before keeps its limit.

**Left as it is:** the first reversal after a stop counts as that end's turn today even when it isn't beyond it (row 1, X on the way home). Changing that would add a turnaround to lines whose trains come home by track that bypasses the station. It is a separate question; this plan changes it only where the end has a real own turn (row 3).

## Why this way

- Riding on was built for loops where trains never reverse (T-6537, T-6632, T-6855; Anita 12-14: "yep they should definitely be able to stay on past the station"). Those lines have no reversal beyond the stop, so nothing changes for them.
- `carries_on` (`service/build.rs` 555) only looks for a turn **after** the stop. That is the hole.
- Rejected: only letting riders off (about 4 lines). Trains would stand two turnarounds, 150 s more at the defaults. Also rejected: charging route choice one turnaround. Skipping the arrival platform would become the cheaper route, so lines would start doing it by themselves.

## 1. Riders: changes (about 40 lines of Rust)

1. `net/validate.rs`: `turn_beyond`, and `own_turns` for an open line's two runs together. It starts from what `open_end_turns` answers now, then at each end without a real turn after the stop looks for the last `Bare` reversal beyond it on the arriving run. If there is one, that becomes free and a first reversal after the stop that isn't beyond stops being free. It answers, per run, the reversals that stand nothing, and per end, whether it has an own turn. A last stop that lends its turn (`turnless`) is skipped: it has its own rule.
2. `service/build.rs` `rail_line`: calls it once before both `build_run` calls and passes the answer in, for open lines with both runs. `carries_on[r]` then reads the end's answer in place of `left_start` / `left_end`. Loops keep `end_turns_on`.
3. `price_visits` (tests only, `net/cycle.rs`) reads the same function, so `check_visits` still compares like with like.
4. **No new `Turn` kind, and `TurnCosts`, `run_turns` and the router stay as they are**, so no route's price moves. This also answers the check's point about a kind that is free in one place and charged in another.

Demand, loads, the train panel and the map read `carries_on`, so they need no change. Nothing is saved.

Not cured: if the only stop is on a platform set to boarding only, demand still has no way off there. Nobody rides past the end any more, but nobody travels to that station by that line either.

Tests, two in `wasm/balloon_tests.rs`: (a) `teardrop_tail`, turn then stop: `carries_on` false, 120 s more turnaround adds 120 s to the round trip, no limit at the tail end; (b) row 3 of the table: X limited both ways, Y not. `t5695` (all 4 cases), `t6537` and `t6855` keep their expected results.

## 2. The alert

`capacity.rs` knows the node of every turn, so it says which kind it is: `Tag::Terminus` also records that the node is no station (`push_turn`), and `wire_kind` answers a new number, 15, for it (3 stays "turn at a station"). The app gets one new entry, `KINDS[15]` in `game/capacityKinds.ts`: "near" a place, name and title reused from turning, and three new strings. No distance is measured anywhere.

- `TroubleList.tsx`: the capacity rows need no change, since 15 isn't in `AT_STATION`. Line 109 asks for kind 15 when the key starts with `end:`, which is the node from `turn_limits`.
- `LineInspector.tsx` 136 uses `fullTip`, which takes the kind's **help** sentence. It needs no change once the kind has one.

| String | Now at a track end | New |
|---|---|---|
| Issues list, last line (`trackEndFix`) | Try: build a terminal / tram: Try: turn some trams at another stop | Try: change the route so trains don't reverse here / ...so trams don't reverse here |
| Line panel hover, last sentence (`trackEndHelp`) | A terminal lets trains turn here twice as often. / tram: Turn some trams at another stop, or run fewer trams here. | Change the route so trains don't reverse here. / ...so trams don't reverse here. |
| Line panel hover, first sentence (`trackEndCause`) | Each train turning back here holds a platform for its turnaround. / tram: Each tram turning back here holds a stop for its turnaround. | Each train reversing here holds the track for its turnaround. / Each tram reversing here holds the track for its turnaround. |

"Reversing here limits 1 to 15 trains per hour" stays.

## 3. The doc sentence

`docs/track-and-service.md` 2176. Old: "Riders still disembark at each open end." New: "Riders stay on there (T-6632, T-6855). A reversal on track beyond an end's stop is that end's turn, whether trains stop before or after it, so everyone disembarks."

## 4. Do figures change

- **Yes, on lines that turn beyond the last stop and only then stop.** Riders no longer stay on, and the round trip gets one stop's time shorter (30 s at the default). In row 3 it gets a turnaround longer at X as well.
- **The station then takes 15 trains an hour, with or without a Terminal.** Trains leave it forward, so `end_turn` gives no second platform (`turn_end.rs` 412) and `capacity.rs` 509 counts the one they arrive on. My earlier "30 with a Terminal" was wrong. A busy line gets a "Turning at" the station alert there, as lines that stop first and then turn already do. Without the upgrade it says "Try: build a terminal", which would not help them (existing fault, follow-up in the report).
- Two tail tracks don't give 30 in the game's model either: a place that is no station counts one turning place (`turn_places`), however many tracks. No task from that.
- **The count.** From `C:\Users\anita\projects\maps`, about 2 cores, reads only, on the WASM in `app/`:

  `node artifacts/trainworld/scratch/t7671/count7671.mjs C:/Users/anita/projects/maps/trainworld/app artifacts/trainworld/perfbench/saves/player-typical.save artifacts/trainworld/perfbench/saves/player-big.save`

  It prints each line and end where riders stay aboard after a turn beyond the last stop, and a total per save. Look at each hit (its top comment says what can be a false one). I checked its syntax only. I expect few or none: the router avoids this route unless a platform is picked.

## 5. Track rules, order, budget

- R28 (`carries_on`), R95 and R100, with E7 and E30 for the 15 an hour. **No wording changes.** The new tests' names go in R28's test column. One DECISIONS.md line: route choice still charges a turn made before the stop on top of the end's own, on purpose.
- Two landings: parts 1 and 3, then part 2. Part 1: the full Rust suite once, and one figure diff at landing. Part 2: Rust tests, typecheck, one screenshot.
- One expected result changes with part 2, for your OK: `sim/src/track/tests.rs` 1546 and 1549 expect kind 3 at a bare track end; they become 15.
- Not checked: whether another test expects kind 3 at a track end, and lines whose tail track bypasses the station (not seen as beyond, so they stay as today).

## What the player will see

- Trains empty at the last stop also when they turn on a tail track first, and the alert at the end of that tail track goes away. The station itself still turns 15 trains an hour.
- Where trains reverse partway at a track end, the alert says to change the route, and no longer asks for an upgrade that can't be built there.
