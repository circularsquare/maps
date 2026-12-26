# T-7866 plan: one more bus stop adds only its stopping time

Planned 2026-12-26 by reading only: no build, test or game run. The times below come from a script that copies the
formulas (`artifacts/trainworld/scratch/plan7840/b3.mjs`), one density along the whole line.

**Lands after 0.5.2, for 0.6, and only after Anita's yes** (the question is in section 5): it moves bus riders, and the highway
part slows the long hops behind figures she OKd on 12-06 (T-5565).

## The cause (confirmed in the code)
`bus::Pace::hop_time` picks the road class from the hop's own length: the first and last 2 km are local streets, the
next 8 km each end main roads, anything left open highway. A new stop makes two hops, so up to 4 km around it turns
from main road into local streets, and the highway middle of a hop over 20 km turns into main road.

| Open country, ordinary road | No stop | One stop in the middle | The stop adds |
|---|---|---|---|
| 20 km, today | 19.7 min | 23.4 min | 3.7 min |
| 20 km, planned | 19.7 min | 20.5 min | 0.8 min |
| 40 km, today | 32.6 min | 39.4 min | 6.9 min |
| 40 km, planned | 35.8 min | 36.5 min | 0.8 min |

The player's 22 and 26 minutes fit car streets at about 40 km/h (22.1 and 26.0; planned 22.1 and 22.9). It only happens
on lines with manual stops or a spacing over 400 m, off trunk roads, motorways and busways. Automatic stops use
`auto_time` and don't have it. On a trunk road local and main speeds are equal at the densities I tried (dense, 5,000,
1,000 per km², open), so there only the lost highway middle shows, in hops over 20 km.

## 1. The model
**Invariant: a bus's speed at a point depends on the road there and on whether a stop is near, never on how long the
hop is. A stop on the way costs `BUS_STOP_S`, plus local instead of main road speed for 200 m each side.**

- Local streets: within `CAR_LOCAL_M` (2 km) of the line's first or last stop, and within half of `STREET_STOP_M`
  (400 / 2 = 200 m) of any stop between. Everything else on the line is main road.
- No highway middle. A bus gets highway speed where the road is a highway: `K_TRUNK` marks trunk roads and motorways,
  and since T-5565 they run up to 93.5 km/h by how open the place is.
- 200 m adds no new number, and it keeps "a line spaced at 400 m runs the same as an automatic one": at 400 m the local
  parts meet and the whole road is local. A line of one hop up to 20 km keeps today's time.
- A stop then costs 28 s in a dense centre (main and local are both at the 25 km/h floor) or in the first
  1.8 km of either end, and about 47 to 52 s elsewhere.

Why nothing simpler works: local streets only at the line's ends would make a line with manual stops every 400 m faster
than the same line on automatic stops. Local streets everywhere off trunk roads would slow long hops by up to half.
Keeping the highway middle leaves a stop in a 40 km hop costing 4 to 36 minutes, and it runs 93.5 km/h through a dense city.

Track rule rows (9a): none added, removed or reworded. No row in `docs/track-rules.md` covers bus run times.

## 2. What changes
- `trainworld/sim/src/track/bus.rs`, `Pace::hop_time`: also takes the line's first and last stop offsets. Local length
  after stop `a` is the larger of 200 m and what is left of the first 2 km of the line; the same before `b`, from the
  line's end. If the two meet, the hop is all local. The rest is main road. The stop's cost and the busway extra stay.
- Same file, `run_profile`: passes the first and last of its `stop_s`. A line whose start is no stop (T-4380) already
  passes the route's real ends here, so `service/build.rs` doesn't change.
- Same file: the comments that state the rule, and the unused imports.
- `trainworld/sim/src/track/streets.rs`: `CAR_END_M` goes, since nothing else reads it.
- `trainworld/docs/track-and-service.md`, "6.7 Bus lines", the **Run** item: restate the rule in place.
- `trainworld/wiki/buses.md`, "How fast": one sentence on what a stop costs (draft below).

Stop and report if a test outside those in section 9 fails and passes on master in the same run, or if `hop_time` has a
caller besides `run_profile` and the tests.

## 3. Readers
| Thing changed | Readers (master today) | Effect |
|---|---|---|
| `hop_time` | `bus.rs:1466` (`run_profile`); tests `bus/tests.rs:101, 107, 116, 160, 173, 337` | one owner, new arguments |
| `run_profile`, through `profile_cut` | `service/build.rs:632`; tests `bus/tests.rs:366-367` | new times, same shape |
| `CAR_END_M` | `bus.rs:23, 1384`; `streets/tests.rs:50` | deleted |
| `CAR_LOCAL_M` | `bus.rs:1383`; `streets/tests.rs:50` | same value |
| `CAR_OPEN_KMH` | `streets.rs:64`, `demand/kernel.rs:349`, `bus.rs:1386` | only the `bus.rs` use goes |

Not affected: `auto_time`, `speed_runs` (the speeds drawn on a route), `road_speeds` (the route tool), the demand model's
car, and `world/load.rs`, which compares `Pace` values. `frontier.rs:141` sets a spacing, so the old charts' "stops 1 km"
bus rows go stale. The app, `tools` and `checks` have no copy of `CAR_LOCAL_M` or `CAR_END_M`.

## 4. Deletes
`hop_time`'s per-hop split with its highway middle, and `streets::CAR_END_M` with its half of the test in `streets/tests.rs`.

## 5. What the player will see
Times change when a save is opened. Nothing is stored in the save and nothing needs converting.

| Line | Dense centre | 5,000 homes and jobs per km² | Open country |
|---|---|---|---|
| Automatic stops, or spaced at 400 m | same | same | same |
| 10 km, a stop every 800 m | same | 20.7 to 23.3 km/h | 27.7 to 31.5 km/h |
| 10 km, every 2 km | same | 23.4 to 28.6 | 32.7 to 41.3 |
| 20 km, every 2 km | same | 23.4 to 31.0 | 32.7 to 45.3 |
| 20 km, no stop on the way | same | same | same |
| 40 km, no stop on the way, ordinary road | 39.2 to 24.9 | 54.2 to 41.1 | 73.7 to 67.1 |
| The same 40 km on a trunk road | 50.4 to 34.8 | 61.6 to 46.3 | 91.8, same |

- **Faster, more riders:** manual or widely spaced lines on ordinary roads outside dense centres. Most of all: 20 km or
  longer with stops 2 to 5 km apart, up to 39% faster at 20 km and about 60% at 40 km.
- **Slower, fewer riders:** hops over 20 km, off trunk roads or on them in built-up places. In open country on a trunk
  road nothing changes.
- **How far riders move** isn't measured. In T-2904's New York runs, a Nassau line with stops every 2 km got 20% faster
  and 25% more riders; a Bronx line with stops every 800 m got 41% faster and 88% more.
- **Buses needed:** faster lines free some as spares. A slowed line may need more than the save owns, and the next edit
  buys them (US$0.6M each, the existing rule). A circle's start counts as a line end, so it keeps 2 km of local streets.

**Were the speeds fitted with today's rule?** Not by a script: 85%, 28 s and the 25 km/h floor are judgement figures
(`docs/demand-worldwide.md`), so there is nothing to refit. One judgement did rest on it. T-4224's "a bus minute counts
1.1" was weighed on New York with automatic lines (don't move) and on the Belgrade community save, where none of
the 231 bus lines is on automatic stops (can move). So before landing the orchestrator runs that save's figures on master and on the
tree, and Anita sees the change in bus and tram riders. If buses gain more than she wants, 1.1 is the dial, as its own
task; the speeds stay.

Player text, for her review:
- Changelog (area `other`), draft: "a stop added to a long bus line costs under a minute (was up to 4), so lines with
  manual stops or wide spacing are faster outside dense centres". Second item: "buses only reach highway speed on
  highways and trunk roads".
- Wiki, draft after "Each stop costs it 28 seconds.": "It also takes local streets for the 200 m before and after a
  stop, and for 2 km at each end of the line. Between those it runs on main roads." The worker fills figures in the
  page's own `{{...}}` form. No in-game string changes.

### Not asked for
The highway part goes past the player's report. Without it the goal fails for hops over 20 km.

Ask Anita: Two changes to bus speeds, OK to make both for 0.6? (1) Today the game puts a bus on slow local streets for
up to 2 km on each side of every stop you place by hand, so one extra stop on a 20 km line costs about 4 minutes. I'd
make it 200 m. A 22 km bus from Hicksville to Jamaica on Long Island with a stop every 2 km would take roughly 32 to 42
minutes, down from 45 to 57, and carry more riders. Lines on automatic stops don't change. (2) Today a bus that goes over
20 km without stopping gets motorway speed in the middle even on a city street. I'd give it that speed only on real
highways and trunk roads, slower where it's built up. New Brunswick to Trenton nonstop, 45 km on a trunk road, would go
from about 33 to 37 minutes. My pick is yes to both. With only (1), an extra stop still costs too much on hops over 20 km.

If she says yes to (1) only: keep the highway middle for road more than 10 km from both of the hop's stops, keep
`CAR_END_M`, and leave the 40 km expected result alone.

## 6 and 7. Edit time, derived state
No new work per edit: a hop sums at most three stretches of road, where it summed five. Run times, buses needed and
riders all follow from `run_profile` when a line's service is built. No new field, cache or save block.

## 8. Production files
- `trainworld/sim/src/track/bus.rs#hop_time#run_profile#spaced_profile`
- `trainworld/sim/src/track/streets.rs#*`
- `trainworld/docs/track-and-service.md`
- `trainworld/wiki/buses.md`
- `trainworld/changelog/next.json` (through `tools/changelog.py add`)

Tests: `trainworld/sim/src/track/bus/tests.rs`, `trainworld/sim/src/track/streets/tests.rs`.

## 9. Tests and done
No new test functions (a landing may not raise the count of track tests no rule row names). Extend these, on the
file's own `flat` routes and `Pace::default()`:

- `spacing_rises_smoothly_and_400_m_matches_automatic_stops`: also on a line well over 4 km long, 400 m spacing equals
  automatic stops at every density it tries. Today's five hops are all within 2 km of an end, so they can't show it.
- `a_hop_is_the_cars_time_at_its_share_plus_the_stop`: the goal itself. In open country a stop added mid-way costs the
  same on a 20 km and a 40 km line: the stop plus 400 m at local instead of main speed. In a dense centre, and in
  the first 1.8 km from a line's end, it costs `BUS_STOP_S` alone.
- The other three tests that call `hop_time` take the new arguments and keep their results.

Expected results this plan approves changing: the 40 km hop in open country, 73.7 to 67.1 km/h (its 20 km of highway
becomes main road); and the car model equality in `streets/tests.rs`, which keeps `CAR_LOCAL_M` and drops `CAR_END_M`.

Commands (all allowed by `worker_allowlist.py`): `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test bus` while
working, the same with `test --full` once at the end, then `node trainworld/checks/gates.mjs --change feature`.

**Done when** those pass, the docs' Run item and the wiki page state the new rule, and grep finds no `CAR_END_M`.

For the orchestrator, not the worker: `agent_cargo.py figures` before and after on
`artifacts/trainworld/perfbench/saves/belgrade-df9whrkk-r1-converted.save`, besides the landing's own figure diff. Expect
bus riders up and trams down there; by how much is the figure to show Anita.

Goals: no goal in `GOALS.md` names buses. Saves 1 (old lines keep running) holds, with new times.

## 10. Size
About 60 to 75 minutes, one run, one landing: one function, its tests, two doc places (`landings.jsonl` has no minutes
for the similar bus tasks). Builder: Sonnet or Gemini, since the rule is settled here and the tests check it.

VERDICT: simplest
