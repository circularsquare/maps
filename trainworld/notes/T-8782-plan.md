# T-8782 plan: trains that turn past their last station wait on the tail track

Track lead, 2027-01-01, read from master 5fed04d52. Nothing was built, run or counted. Why: the last section of `notes/T-7911.md`.
The two ways to hold it were compared by Neon from the code (`artifacts/trainworld/scratch/track-lead/tail/models.md`); I took B. I have read only part of the places it names, so step 1's own plan goes through them first.

**Set aside by Anita, 2027-01-01:** "lets first do anything thats like clearly a fix. a waypoint that acts kinda like a station / can be on multiple tracks seems like a new feature tbh that we can file and talk about later". Nothing here starts before that talk, the count in step 0 included. It would also make round trips of these lines about 30 s longer.

## The rule

**A train that turns back past its last station waits out its turnaround where it reverses, on any free tail track it can get into and out of.**
At the station it only makes a stop. 24 words; it replaces part of E7 and the first reversal clause behind R28. R95 loses the cases where trains turn past the station. Rows added 0, perhaps 1 removed.

## The model

**A run ends where its train reverses.** Today a run always ends at its last station. A turn past it lies at the start of the next run, and is patched there: the turnaround is stood at
the station instead (`Turn::RunEnd`, `own_turns`, `turn_before_stop`), a second stand is added on the way back (`end_back`, `own_platform_again`), and riders' trips count the turn.
With the run ending on the tail, the last station is an ordinary stop of both runs, and the tail is a run end like any other: one that no rider uses. What picks a free platform at a Terminal
today (`end_turn`, `turn_ways`, `assignBays`) then picks a free tail track.
- **The line's stored path stays station to station.** `build_run` moves the piece of the next run before its reversal onto the end of this one. Saves, router, stop lists and demand's stop rows don't change.
  Buses already have running before the first stop and after the last (`build_bus`).
- **Places:** the built tracks at the turning spot, long enough for the train, that `turn_ways` finds a way in and out of over crossovers that are there. None is laid. No Terminal needed.
  A waypoint on a tail track keeps the line to that one. 240 s a turn over the places: 15 an hour on one track, 30 on two.
- **Why not leave the run as it is** and pick a tail track inside a trip: it needs a second copy of the bay picking, the shader's ways and the guard's holds for the middle of a trip, and keeps every patch above.

## Steps

0. **Count** (read only, no change for players, about 60 minutes). A throwaway Rust test that loads the held saves and the two player saves as `mend_tests.rs` does: ends with `EndWhy::Past` or an own turn past the
   station; built tracks at the spot with a way in and out; spots shared by two lines; for each line, trains an hour now and under the rule, and trains needed for its headway with one more stop.
   **Go on** if lines that gain clearly outnumber lines that lose. Lines that lose (two sharing one tail track from a Terminal's two platforms) are listed for me by name.
1. **The run ends on the tail** (sim, about 240 minutes): `service/build.rs`, `validate.rs`, `cycle.rs` price, `capacity.rs`, readers that take a run's last node for a station. One place a tail. Deletes below.
2. **All tail tracks** (sim, about 180 minutes): `turn_ways` and `end_turn` from a spot with no station; `build_nodes` and `spacing.rs` group by piece and spot.
3. **Drawn there** (app, about 120 minutes): `runrows.rs` sends the tail's places, `terminalEnds` reads them. The line's alert says the turn is full at the tail, and no longer names a platform.

Steps 1 to 3 reach players together: 1 alone gives a line nothing and can take trains from two lines sharing a tail. Each has its own full plan after step 0.

## Deletes, in step 1

`Run::end_back`, `own_platform_again`, `home_side`, `back_home`, `own_turns`, `turn_before_stop`, `turn_beyond`, the turn past the end in `carries_on`, T-8157's second stand, and `EndWhy::Past` with its two texts (step 3).

## Known hard spots

- **A shunt has no node.** A run ending in one needs its leg's length at that end, and its place is named by piece and switch. Two lines with trains of different length use the same spot.
- **A crossover before the last station, none past it:** the tail's second track can only be reached through the station. Counts only if the train can take it from its own platform.
- **The first departure** is then later than the run's start: the line panel, the timetable chart and trip times must read the first stop's time. It also takes the turn out of riders' trips, which is right, and changes demand slightly.
- **Through tracks beside the tail** (both of Qiufen's pictures: a pocket track between two main tracks). Another free track is offered only if no line runs through on it: a train must never wait out its
  turnaround on a main track because the pocket is full. Where the router itself turns the train on a main track, a waypoint on the pocket moves it, as today.
- **Exact lines** have no second stand today. They now stop where the player put stops, which is what they ask for.
- **Waypoints and stops:** a waypoint past the end still sends trains there; nothing else about either changes.
- Loops stay as they are. An end loop has no reversal.

## Edit time

`turn_ways` once per such end, as at a Terminal. No search of the network. Counted with `edit-work.mjs` in each step.

Estimate for all: about 600 minutes over four landings, after the count. Builder: Opus for 1 and 2. Not a one-night change.

## Dummy platforms, and a waypoint that is a bit like a station (01-01)

Asked by Qiufen ("Dummy platforms", Discord suggestions, 1588731797548572754 on) and Demi (1588721653024686193, 1588740224693833899). Demi: "I wish it was possible to designate those tracks as where the train should
stop and wait rather than on the final station". Anita, 22:02: "so like a waypoint thats kinda like a station". Not a yes.

- **Every layout they drew is this plan's case:** a line whose trains go past its last station and turn on a pocket or tail track. Qiufen's first picture is a local ending at a four-track station with the pocket just past it, the
  second a branch doing the same, Demi's is Potapovo's tail. A short turn service is a line of its own here, so its pocket is past its own last station too.
- **A waypoint past the last stop already sends trains there** (`turn_at_waypoints`); they only wait in the wrong place. With step 1 they wait out there. So the waypoint becomes what she describes, with no new object:
  no width, no price, no riders, an ordinary stop at the station. Without a waypoint the game picks the track.
- **What it doesn't give:** (a) choosing several tracks but not all: a waypoint is one track, and two waypoints mean trains visit both. It would need a waypoint that holds a list of tracks, as a stop holds platforms: about
  180 minutes after step 2, a guess. (b) A turn on plain track with no branch or track end (R27). (c) Waiting partway without turning. (d) A mark on the map or a row in the stop list saying that trains turn here.
  Nobody has drawn (b) or (c). (a) and (d) wait for a player who still misses them, and for her word.
- **No dummy platform type:** it would be a second way to say the same thing, with its own place in the station, in the order platforms are given out and in the stop list.

VERDICT: simplest
