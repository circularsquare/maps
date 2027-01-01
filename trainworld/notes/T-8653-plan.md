# T-8653 plan: a ring mapped one way runs one way
Written 2027-01-01 on top of T-8571's code (`.tw-trees/t8571`) and T-8572's (`.tw-trees/t8572`); both land first. Counted on the 56 kept map extracts, tried by switching lines over in kept saves, in memory; no track was built.
Scripts: `artifacts/trainworld/scratch/planrings3/` (`ways.py`, `closed.py`, `rel.py`, `asked.mjs`). Paths start at `trainworld/`.

**Worth building, and small: nine lines in six networks, not two or three.** Hong Kong's rings and Dubai's tram run about twice the trains they should in each direction, and the others have trains going round the wrong way. It stays P4.

## Which rings run which way, by the map's route relations
- **One way (the route has a single relation, 9 lines):** Berlin S41 and S42; Hong Kong 705 and 706; Istanbul T3; Lisbon 12E; Melbourne City Circle; and two whose way round passes some stops twice, Melbourne tram 35 and Dubai's tram.
- **Both ways (27 rings, no change):** Beijing 2, 10; Chengdu 7; Chongqing Loop; Guangzhou 11; Hiroshima L; Kaohsiung C (again in the Taiwan network); Madrid L6, L12, ML4; Moscow 5, 11, 14; Nagoya M; Osaka O (Loop Line); Saint Petersburg tram A; Shanghai 4, T2;
  Singapore CCL, Sengkang and Punggol (two loops each); Sapporo SC; Wuhan 12; Xi'an 8; Zhengzhou 5. Singapore CCL has both relations, but their stops are listed in the same order: the count of relations tells it right, the order of stops would not.
- The seven networks with sources of their own: only Seoul 2 and Tokyo's Yamanote are rings, and both run both ways. London's four lines back to Cannon Street and Waterloo come from a timetable and share track on the way: no change.
- **Left as they are:** Saint Petersburg's two Beloostrov circulars are one way each too, but their way round starts with a shared stretch and the game doesn't count them as loops: the one-way switch does nothing there. Osaka's Port Liner loop shares its route with the airport trains, so its route has three relations.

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
1. **`pipeline/realnet.py#load_osm`**: such a route is marked one way, and its stops are stored in the relation's order. The order has to be set here: Melbourne 35 is stored backwards today, the other eight happen to be right. The made-up trips back stay, as they only serve to count trains an hour each way, so the asked rate is unchanged.
   `build_lines` puts the mark on the line (`one_way`), and it reaches `<city>_real.json` with the line's other fields.
2. **`sim/src/real_finish.rs`, one small function called in `realsave.rs` right after `loop_kinds`** (only then is it known which lines are loops) and before `hold_ways`: a marked line that the game counts as a circle gets `line_one_way`. Nothing else is needed: trains, the fit, riders and the save all read it
   (T-2981, the line panel's one-way switch; saved as an exception to the default). T-8551 gives the ring one first and last platform, which this needs. T-8165 is about where laps stop: not touched.

Not simpler: listing the nine by name needs care with each new map; joining S41 and S42 into one line loses two real lines. Left alone: the track planner still counts a one-way ring's trains on both tracks, so a ring may get more track than it needs.

## Tests, and done when
- `pipeline/test_realauto_rates.py`: a closed route with one relation is marked, in the relation's order, at its asked rate; with two relations, or open, it is not. `real_finish.rs`: on `scenes::double_ring` a marked ring has no way back, half the trains and the same rate; a marked open line is unchanged.
- Without a track build: the network step on all 63 differs in the nine lines above and the two Beloostrov lines' mark, nothing else. **Stop and report** if it does.
- Builds in scratch with T-8572's code: `hon ist lis mel dua ber`. The nine run one way, in the mapped direction, every line runs, no place over 90%. **Berlin: if either direction has clearly fewer trains than the 15.5 an hour of now, report before landing.**

## Production files
- `trainworld/pipeline/realnet.py#load_osm`
- `trainworld/pipeline/realnet.py#build_lines`
- `trainworld/sim/src/real_finish.rs`
- `trainworld/sim/src/bin/realsave.rs`
- `trainworld/pipeline/test_realauto_rates.py`
- `trainworld/docs/architecture.md`

## Estimate
About 25 lines and two tests, 45-60 minutes with the six builds. Sonnet or Neon. `T-8656` edits `realnet.py` too: one after the other. Players get it at the next rebuild, in new games; one changelog item. 0 track rule rows, nothing refused, nothing deleted.
