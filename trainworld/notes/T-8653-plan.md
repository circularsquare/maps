# T-8653 plan: a ring mapped one way runs one way
Written 2027-01-01 on top of T-8571's code (`.tw-trees/t8571`) and T-8572's (`.tw-trees/t8572`); both land first. Counted on the 56 kept map extracts, tried by switching lines over in kept saves, in memory; no track was built.
Scripts: `artifacts/trainworld/scratch/planrings3/` (`ways.py`, `closed.py`, `rel.py`, `asked.mjs`). Paths start at `trainworld/`.

**Worth building, and small: nine lines in six networks, not two or three.** Hong Kong's rings and Dubai's tram run about twice the trains they should in each direction, and the others have trains going round the wrong way. It stays P4.

## Which rings run which way, by the map's route relations
- **One way (the route has a single relation, 9 lines):** Berlin S41 and S42; Hong Kong 705 and 706; Istanbul T3; Lisbon 12E; Melbourne City Circle; and two whose way round passes some stops twice, Melbourne tram 35 and Dubai's tram.
- **Both ways (27 rings, no change):** Beijing 2, 10; Chengdu 7; Chongqing Loop; Guangzhou 11; Hiroshima L; Kaohsiung C (again in the Taiwan network); Madrid L6, L12, ML4; Moscow 5, 11, 14; Nagoya M; Osaka O (Loop Line); Saint Petersburg tram A; Shanghai 4, T2;
  Singapore CCL, Sengkang and Punggol (two loops each); Sapporo SC; Wuhan 12; Xi'an 8; Zhengzhou 5. Singapore CCL has both relations, but their stops are listed in the same order: the count of relations tells it right, the order of stops would not.
- The seven networks with sources of their own: only Seoul 2 and Tokyo's Yamanote are rings, and both run both ways. London's four lines back to Cannon Street and Waterloo come from a timetable and share track on the way: no change.
- **Left as they are:** Osaka's Port Liner loop shares its route with the airport trains, so its route has three relations. Saint Petersburg's two Beloostrov circulars are one way on the map, but that city's hand-picked list leaves them out of its network.

## What players see (peak trains an hour, each way)
| Line | Asked by the map | Now, in both directions | One way, with the trains the map asks for |
|---|---|---|---|
| Hong Kong 705, 706 | 10 each | 10.9 and 8.4, so about 19 each way on one ring | 13.8 one way, 11.1 the other (6 and 4 trains, now 12 and 10) |
| Istanbul T3 | 9.75 | 14.5 | 9.6, 2 trains for 6 |
| Dubai tram | 10 | 11.4 twice over, as its way round covers both directions | 10.2, 5 trains for 12 |
| Melbourne 35 | 9.5 | 8.3 | 10.1, 7 trains for 12 |
| Lisbon 12E, City Circle | 10, 7.75 | both ways | not tried: closed only since T-8571 |
| Berlin S41, S42 | 18.25 each | 8.5 and 7.0, so 15.5 each way | 14.1 and 8.0 before the trains are fitted, two places over 90% full |

Berlin's ring does **not** have twice its trains, as T-8571's plan said: the fit already cuts them. There the gain is that S41 goes only clockwise and S42 only anticlockwise. Rings that run both ways keep their trains, track and look.

## The rule
**A route that comes back to its first stop and has one relation on the map runs the way that relation goes.** Today `load_osm` adds a way back for every route with one relation; that is right for an open line and wrong for a closed one.
1. **`pipeline/realnet.py#load_osm`**: a route with one relation and the same first and last stop is marked one way. Its own run gets direction "0" and the made-up run back gets "1", whatever its stops. `build_lines` turns every "1" round, so both come out as one pattern in the relation's order.
   Today the direction is worked out from the stops. That works for the seven rings with each stop once, but Melbourne 35 and Dubai pass stops twice, so both their runs come out "0", and Melbourne 35 is stored backwards. The run back stays because the trains an hour are counted over both, so the asked rate is unchanged. `build_lines` puts the mark on the line (`one_way`), and it reaches `<city>_real.json` with the line's other fields.
   - **One log line for each such ring**, in the build's own log beside "closed into a ring": `runs one way, its route has one relation: <name>: <first stop> > <second stop>`. A two-way ring that a later map has as a single relation would turn one way too; this line is where it shows.
2. **`sim/src/bin/realsave.rs`, where the line is laid**: `set_line` gets `one_way` from that mark, where it now always gets false. One expression, and nothing to clear: for a closed one-way line `set_line` (`net/edit.rs`) fills no way back and empties `back` itself, before `hold_ways`,
   so no waypoint can land on one. It is the state `set_line_one_way` leaves, and a player who switches the line to both ways gets a way back made then, as for any ring.
   Trains, the fit, riders and the save read the same switch (T-2981). Melbourne 35 and Dubai are loops of the game's other kind (balloons) and take it too. T-8551 gives a ring one first and last platform, which this needs. T-8165 is about where laps stop: not touched.

Not simpler: listing the nine by name needs care with each new map; joining S41 and S42 into one line loses two real lines. Left alone: the track planner still counts a one-way ring's trains on both tracks, so a ring may get more track than it needs.

## Tests, and done when
- `pipeline/test_realauto_rates.py`: a closed route with one relation is marked and logged, in the relation's order, at its asked rate, also when it passes a stop twice; with two relations, or open, it is not. `real_finish.rs`, in the test that lays a ring and a balloon as `realsave` does, also with `one_way` given: no way back, no waypoint on one after `hold_ways`, it runs, and `set_line_one_way` off gives a working way back.
- Without a track build: the network step on all 63 differs in the nine lines above, nothing else, and logs those nine and the two Beloostrov circulars. **Stop and report** if not.
- Builds in scratch with T-8572's code: `hon ist lis mel dua ber`. The nine run one way, in the mapped direction, every line runs, no place over 90%. **Berlin: if either direction has clearly fewer trains than the 15.5 an hour of now, report before landing.**

## Production files
- `trainworld/pipeline/realnet.py#load_osm`
- `trainworld/pipeline/realnet.py#build_lines`
- `trainworld/sim/src/bin/realsave.rs`
- `trainworld/sim/src/real_finish.rs`
- `trainworld/pipeline/test_realauto_rates.py`
- `trainworld/docs/architecture.md`
## Estimate
About 15 lines and two tests, 45-60 minutes with the six builds. Sonnet or Neon. `T-8656` edits `realnet.py` too: one after the other. Players get it at the next rebuild, in new games; one changelog item. 0 track rule rows, nothing refused, nothing deleted.
