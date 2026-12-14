# T-5456 L1 plan: turning room is counted by platform, not by station

Read only, 2026-12-14, against master 694901340. No build, test or game was run: code was read, and saves were read with a small script (pins, Terminals and train counts). Sim paths are
under `trainworld/sim/src/track/`. Design: notes/T-5456-platforms.md section 2, "Counting a set". **A bug fix; it can start now.**

## The fault
`capacity.rs` `build_nodes` puts every train turning at a station on one resource, whatever platform it turns on. A turn on a platform the player picked has one place (E30). So two lines on
two different picked platforms of a Terminal share one platform's room: 15 trains an hour between them, where each platform can turn 15.

## Model and invariant
> **One turning resource per different set of platforms used at a station. A turning train loads every set its own set lies inside. A set has as many places as it has platforms, except the
> whole station without a Terminal, which has half (E7, unchanged).**

- A picked turn's set is its one platform. An unpicked turn's set is the whole station.
- The whole station's resource is always there when anything turns, so two picked platforms on plain double track still turn 15 together.
- A picked set that has the same trains as the whole station and at least as many places adds nothing and isn't made. So every station with no picks, or one picked line alone on plain double
  track, has the one resource it has today, to the bit.

| Station | Turning there | Today | After |
|---|---|---|---|
| Terminal, 2 platforms | one picked line | 15 | 15 |
| Terminal, 2 platforms | two lines, a platform each | 15 together | 15 each |
| Terminal, 2 platforms | two lines on the same platform | 15 together | 15 together |
| Terminal, 2 platforms | one picked, one unpicked | the picked line counts as 4 minutes of one pool, the other as 2 | picked 15 at most, 30 together |
| Plain double | two lines, a platform each | 15 together | 15 together |
| Plain, 4 platforms | two lines, a platform each | 15 together | 15 each, 30 together |

**Nothing simpler works.** Keeping one resource and giving a picked turn the station's places would let one line turn 30 on one platform. One resource per platform alone can't hold an
unpicked turn, which uses whichever is free.

**Second fault, same loop.** `build_nodes` divides a line's turns at one station by how many it has there. That is right for a reversal partway, made once each way (T-4178), and wrong for two
runs that both end there. Divide partway turns only. Nothing shows it today; two-way end loops (L3) need it.

## What the player will see
Lines that end on different picked platforms of one Terminal stop holding each other's trains out. Their panels show more trains running, shorter waits and more riders, and the "Turning is
full" mark goes from stations that weren't full. A line that shares a Terminal with a picked line can also run a few more. Nothing else moves. No new control and no new text.
Changelog, one `--fix` item, draft: "fixed lines ending on different platforms of one terminal holding each other's trains out".

## Which figures move, and where it shows worst
- **Her NYC save: none expected.** `T-007-real-nyc.save` has no exact lines and no picked platforms (none of the blocks that store them are in the file). The figure diff should be identical;
  any change is a bug in this landing.
- **Her Tallinn** (`C:\Users\anita\projects\maps\artifacts\trainworld\scratch\t6473\fetched\trainsworld-helsinki-day-121.save`): four Terminals have it: Vana-Tartu mnt and Suurekivi poik
  (Lines 59 and 61, two different picked platforms), Tallinn Baltic station and Rohu (Line 49 picked, Line 50 not). Those lines have 1 or 2 trains, so waits may move a little and no trains come back.
- **Worst: several exact lines, each on its own platform of one busy Terminal.** A player's Sao Paulo
  (`C:\Users\anita\projects\maps\artifacts\trainworld\feedback\discord\bug-reports\1581669589178388552-2-trainsworld-sao-paulo-day-1546.save`) has it at **Rua General Caldwell**: Line 6, Line 7
  and Local on three different platforms with 12, 13 and 13 trains at rush hour, all sharing 15 turns an hour. After: 45. Palmeiras-Barra Funda there has five lines, three of them picked.
- Figures that move at such a station: trains an hour, held trains, waits, riders, fares, the full mark. The orchestrator runs the NYC diff and one on this Sao Paulo save at landing.

## Changes
1. **`capacity.rs`**
   - `TermUse` carries the platform set (the picked platform's track, or the whole station) and whether the turn is partway, in place of `spreads` and a ready hold. `turn_at` fills them; a picked turn whose
     track can't be told counts as the whole station with one place, as now.
   - `build_nodes`, the turning part: per station, the sets used; per set, its users, each with the hold for that set's places, plus `CROSS_TURN_S` by today's test (a turn of the whole station at a
     Terminal, or a turn whose own track another line uses). Partway turns halve.
   - Places come from one function, `turn_places`, which stays the only writer of E7 and E30.
2. **Nothing else in the sim.** `LineSvc::end_places`, `terminal_alt_ends`, `line_run_rows` and the app's `terminalBays.ts` ask about one line's own end, and that answer doesn't change.
3. **Docs:** `docs/track-rules.md` E30 (the picked platform has its own room; E7's whole-station room still holds over all), `docs/track-and-service.md` "turning at a station", `wiki/line-capacity.md`
   "Turning" (one sentence: lines ending on different platforms of a terminal each get that platform's room).

## Readers of the turning resource
| Reader | At | Effect |
|---|---|---|
| `Capacity::turn_limits` | capacity.rs:281 | Already loops over every turning resource at any station. Takes the tightest |
| `Capacity::spots`, `update` | capacity/places.rs:61, capacity.rs:1907 | By station, so all of a station's sets are dropped and built together |
| `one_stream` | capacity.rs:1746 | By kind, no change |
| `wire_kind` (stays 3) | capacity.rs:175; wasm/crowding.rs:63; wasm/service.rs:436, 446, 509, 554, 785; world/history.rs:110; spacing.rs:299 | More than one row of kind 3 can have one station, as platforms already do. **Check:** one station draws one mark, with the fullest one's numbers |
| `cross_turn` | capacity.rs:166 | Per resource |
| `turn_places`, `turn_spreads` | capacity.rs:703, service.rs:464, wasm/crossovers.rs:1823, wasm/runrows.rs:76 | Same answers |
| Tests that take the first turning resource at a station | capacity/tests.rs:86, 334, 369, 387, 551; wasm/crossover_tests.rs:442, 1700; wasm/stubturn_tests.rs:399, 416; wasm/tram_tests.rs:585 | No picks there except crossover_tests.rs:442, which must find the picked platform's own |

Owner of the rule: `capacity.rs`.

## Deletes
- The `spreads` flag and ready-made hold in `TermUse`, and the "divide by how many" loop in its present form. No file or string goes.

## Not asked for
Nothing. (What a full picked platform should advise is T-6235, after L2.)

## Edit time and derived state
Work is per station over the turns already gathered there; no new scan, search or cache. Sets are worked out as the capacity is built and never stored or saved.

## Tests
In `capacity/tests.rs`, from `wasm/crossover_tests.rs` `w_e_line` (a double line with a Terminal at East) with a second line added by player edits. Each compares with the hold formula, never a typed-in number:
1. Two exact lines on East's two platforms: each has its own room of one place, and both load the station's room of two.
2. Both lines on the same platform: one room of one place, shared.
3. One picked and one unpicked: the picked one is held to one place; the station's room holds both.
4. The same two picks without the Terminal: the station's room (one place) holds both, as on master.
5. No picks: the same resources, users and holds as master (the existing tests, unchanged).
6. A reversal partway still counts half each way (T-4178's tests, unchanged).
7. After a third line is added and taken off again, `update` gives the same capacity as a full build.

## Done command
`python trainworld/tools/agent_cargo.py test --full` (capacity changes), typecheck not needed. At landing the orchestrator runs the two figure diffs.

## Production files
```
trainworld/sim/src/track/capacity.rs#TermUse#turn_at#turn_places#build_nodes
```
Tests: `sim/src/track/capacity/tests.rs`, `sim/src/track/wasm/crossover_tests.rs`. Docs: `docs/track-rules.md`, `docs/track-and-service.md`, `wiki/line-capacity.md`. `changelog/next.json` by its tool.

## In flight
| Task | Meets this in | Order |
|---|---|---|
| T-6201, T-6462, T-6501, T-6515, T-6533 | no code file (checked against their trees, 12-14); T-6201 and T-6501 edit other rows of the two docs | **beside all of them** |
| T-6537 (not started) | `build_nodes`, the branch just above the turning call | **L1 first**; T-6537 waits on T-6462 and T-6201 anyway, and rebasing it is a few lines. My design said the other way round; that was wrong |

## Estimate and builder
**About 65 minutes, Gemini Neon:** capacity 25, tests 20, full suite and docs 20. Near task: T-6200 (77 lines added, 47 removed, the same functions).

**Least sure of:** that the map draws one mark for a station with two full turning rows. It does for platforms, but I read that, I didn't see it.

VERDICT: simplest
