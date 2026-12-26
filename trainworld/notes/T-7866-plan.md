# T-7866 plan: one more bus stop adds only its stopping time

Planned 2026-12-26 by reading only: no build, test or game run. Times come from a script that copies the formulas
(`artifacts/trainworld/scratch/plan7840/b5.mjs`), one density along the whole line. It replaces the 200 m version.

**Anita's call, 12-26:** "we can probably reduce it from 2km to liek 500m first. lets try that maybe." So local streets
reach 500 m each side of a stop. The motorway speed inside hops over 20 km stays as it is. For 0.6, after 0.5.2.

## The cause (confirmed in the code)
`bus::Pace::hop_time` picks the road class from the hop's own length: 2 km of local streets at each end, then up to 8 km
of main road at each end, then open highway. A new stop makes two hops, so up to 4 km around it turns from main road
into local streets. Only lines with manual stops or a spacing over 400 m do this. Automatic stops use `auto_time`.

| One stop added in the middle | Today | Planned |
|---|---|---|
| 20 km, open country | 19.7 to 23.4 min | 19.7 to 21.0 min |
| 20 km, the player's line (car streets at about 40 km/h) | 22.1 to 26.0 | 22.1 to 23.4 |
| 20 km, 5,000 homes and jobs per km² | 31.4 to 35.8 | 31.4 to 32.9 |
| 20 km, dense centre | 48.5 to 48.9 | the same |

## 1. The model
**Invariant: local streets reach 2 km from the line's first and last stop and 500 m from every stop between. A stop
added on an ordinary road costs `BUS_STOP_S` (28 s) plus at most 1 km at local instead of main road speed.** That is
28 s in a dense centre and 76 to 87 s elsewhere, where today it is 220 to 264 s.

- **The line's two ends keep 2 km.** They are measured from the line's end, across any stop near it. Measured per hop
  instead, a stop placed 500 m from the start would cut the 2 km to 500 m and make the trip faster.
- **No jump.** The trip time is continuous as a stop moves or a hop grows past 1, 2 or 4 km. Main road starts at zero
  length: between two middle stops over 1 km apart, on a line's first or last hop over 2.5 km, on a one-hop line over
  4 km. In the script no added stop saved time, and none of 20,000 random lines came out slower than today.
- Stops up to 1 km apart stay all local, so "a line spaced at 400 m runs the same as an automatic one" still holds.
- **Highway stays where it is:** road over 10 km from both of the hop's stops. Without fixing that point, the shorter
  local part would start the highway 1.5 km sooner and give it to more hops.

Nothing simpler works: changing `CAR_LOCAL_M` itself to 500 m also shortens the line's ends, so one-hop lines speed up,
and a line's end no longer matches the car's 2 km in the demand model.

Track rule rows (9a): none added, removed or reworded.

## 2. What changes
- `trainworld/sim/src/track/streets.rs`: new constant `BUS_STOP_LOCAL_M`, 500. The others keep their values.
- `trainworld/sim/src/track/bus.rs`, `Pace::hop_time`: also takes the line's first and last stop offsets. Local length
  after stop `a` is the larger of `BUS_STOP_LOCAL_M` and what is left of the line's first `CAR_LOCAL_M`; the same before
  `b` from the line's end. If the two meet, the hop is all local. Highway is what lies over `CAR_LOCAL_M + CAR_END_M`
  from both `a` and `b`. The rest is main road. The stop's cost and the busway extra stay.
- Same file, `run_profile`: passes the first and last of its `stop_s`. A line whose start is no stop (T-4380) already
  passes the route's real ends, so `service/build.rs` doesn't change. Comments that state the rule follow it.
- `trainworld/sim/src/track/world/settle.rs`, `stale_weekend_lines`: the weekend fix below.
- `trainworld/docs/track-and-service.md`, "6.7 Bus lines", the **Run** item, and `trainworld/wiki/buses.md`, "How fast".

**Weekend rates on old saves (confirmed by reading).** A headway line whose weekend row has a train count set by hand and
no weekend headway runs that row as a count line. On load, `stale_weekend_lines` falls back to the weekday headway there
(`weekend_auto(l).unwrap_or(auto)`) and only looks at full track, which a bus never has. So the saved rate, worked out
on the old round trip, stays until an edit settles the line. Weekdays are settled on every load. With faster buses the
line would run too few buses on weekends. The hole isn't the buses': a train line off full track has it too.
- Rule: check each weekend slot by what it runs. A slot with a weekend headway keeps today's headway check. A slot
  without one gets the count check count lines have, with the count from `weekend_places` (else the weekday trains).
- That drops the fallback and the split between headway and count lines. `count_fleet` stays for its other reader,
  `service.rs` `fleet_caps`. No new saved field: a line found stale settles once, as now.
- Left alone: a weekend row with both a headway and too few trains to keep it. It may stay a little slow until the next
  edit. A row whose trains do keep its headway has the right rate whatever the trip.

Stop and report if a test outside those in section 9 fails and passes on master in the same run, or if `hop_time` has a
caller besides `run_profile` and the tests.

## 3. Readers
| Thing changed | Readers (master today) | Effect |
|---|---|---|
| `hop_time` | `bus.rs:1466` (`run_profile`); tests `bus/tests.rs:101, 107, 116, 160, 173, 337` | new arguments |
| `run_profile`, through `profile_cut` | `service/build.rs:632`; tests `bus/tests.rs:366-367` | new times, same shape |
| `CAR_LOCAL_M`, `CAR_END_M` | `bus.rs:1383-1384`; `streets/tests.rs:50` | same values |
| `stale_weekend_lines` | `world/load.rs:408`; tests `tests.rs:1805, 1807`, `world_tests.rs:254, 263, 287`, `wasm/t1071_tests.rs:977, 997, 999, 1003` | may name more lines on a load |

Not affected: `auto_time`, `speed_runs` (speeds drawn on a route), `road_speeds` (the route tool), the demand model's car.
`frontier.rs:141` sets a spacing, so the old charts' "stops 1 km" bus rows should hold.

## 4. Deletes
`hop_time`'s 2 km of local streets around every middle stop, and `stale_weekend_lines`' fallback to the weekday headway.

## 5. What the player will see
New times when a save is opened; nothing to convert. No line gets slower. On ordinary roads, km/h:

| Line | Dense centre | 5,000 per km² | Open country | Faster by |
|---|---|---|---|---|
| Automatic stops, or stops up to 1 km apart | same | same | same | 0 |
| One hop, no stop on the way | same | same | same | 0 |
| 20 km, one stop | same | 33.5 to 36.5 | 51.3 to 57.2 | 9 to 12% |
| 10 km, a stop every 2 km | same | 23.4 to 26.4 | 32.7 to 37.6 | 13 to 15% |
| 20 km, every 2 km | same | 23.4 to 27.6 | 32.7 to 39.6 | 18 to 21% |
| 20 km, every 5 km | same | 26.9 to 33.6 | 39.0 to 51.0 | 25 to 31% |
| 40 km, every 4 km | same | 24.5 to 33.6 | 34.9 to 50.9 | 37 to 46% |

- 20 km with a stop every 2 km: 51.3 to 43.5 min at 5,000 per km², 36.8 to 30.3 in open country.
- Hicksville to Jamaica on Long Island, 22 km, a stop every 2 km: roughly 37 to 48 min, down from 45 to 57.
- Lines wholly on trunk roads, motorways or busways barely change: local and main speeds are equal there, or within 5%.
- **Riders** go up on the faster lines and some trams lose a few; not measured. In T-2904's New York runs a Nassau line
  with stops every 2 km got 20% faster and 25% more riders. Faster lines need fewer buses; the rest become spares.

**Fitted with today's rule?** Not by a script: 85%, 28 s and the 25 km/h floor are judgement figures, so no refit. But
T-4224's "a bus minute counts 1.1" was judged partly on the Belgrade community save, where none of the 231 bus lines is on
automatic stops. The orchestrator runs that save's figures before and after, ahead of landing.

Player text, for her review:
- Changelog (area `other`), draft: "buses with manual stops or wide spacing are faster outside dense centres: a stop
  added to a long line costs about a minute and a half at most (was over 4)".
- Wiki, draft after "Each stop costs it 28 seconds.": "It also takes local streets for the 500 m before and after a stop,
  and for 2 km at each end of the line." Figures in the page's `{{...}}` form. No in-game string changes.

### Not asked for
Possible later task: a stop inside a hop over 20 km still loses the motorway speed in the middle (4 to 19 minutes on a 40
km line, 36 in a dense centre), which a bus gets there on any road. Anita hasn't agreed to change it.

## 6 and 7. Edit time, derived state
No new work per edit: a hop still sums at most five stretches of road. A load may settle a few more lines' weekends, once.
Run times, buses needed and riders follow from `run_profile`. No new field, cache or save block.

## 8. Production files
- `trainworld/sim/src/track/bus.rs#hop_time#run_profile#spaced_profile`
- `trainworld/sim/src/track/streets.rs#BUS_STOP_LOCAL_M` (new)
- `trainworld/sim/src/track/world/settle.rs#stale_weekend_lines`
- `trainworld/docs/track-and-service.md`
- `trainworld/wiki/buses.md`, and the `wiki/read/` page `wiki_build.py` writes from it
- `trainworld/changelog/next.json` (through `tools/changelog.py add`)

Tests: `trainworld/sim/src/track/bus/tests.rs`, `trainworld/sim/src/track/world_tests.rs`.

## 9. Tests and done
No new test functions (a landing may not raise the count of track tests no rule row names). Extend:
- `spacing_rises_smoothly_and_400_m_matches_automatic_stops`: 400 m spacing equals automatic stops on a line well over 4
  km too (today's is 2 km, all inside the ends), and the trip time doesn't jump as a middle hop passes 1, 2 and 4 km.
- `a_hop_is_the_cars_time_at_its_share_plus_the_stop`: a stop added mid-way on 20 km of open country costs the stop plus
  1 km at local instead of main speed; in a dense centre, and 500 m from the line's start, `BUS_STOP_S` alone.
- `a_stale_saved_weekend_rate_is_settled_at_load` (`world_tests.rs`): also a headway line with weekend counts set by hand
  and no weekend headway, off full track, its saved weekend rate worked out on another round trip. The load settles it to
  its count, and a second load settles nothing.

No existing expected result should change. The other tests that call `hop_time` only take the new arguments.

Commands (all allowed by `worker_allowlist.py`):
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test bus` while working, `test --full` once at the end
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand the_car_speed_is_demands` (plain `test --full` skips it)
- `venv/Scripts/python.exe trainworld/tools/wiki_build.py`, then the same with `--check`
- `node trainworld/checks/gates.mjs --change feature`

**Done when** those pass and the docs' Run item and the wiki page state the new rule.

For the orchestrator: figures before and after on `artifacts/trainworld/perfbench/saves/belgrade-df9whrkk-r1-converted.save`,
and `node trainworld/checks/held-saves.mjs`, since the weekend fix changes what a load settles and that check's list of
load code doesn't name `settle.rs`. Goals: none names buses; Saves 1 (old lines keep running) holds.

## 10. Size
About 75 to 90 minutes (my guess), one run, one landing. Builder: Sonnet or Gemini for the bus rule; the weekend part is
one function, but Opus if the builder has to work out settling for itself.

VERDICT: simplest
