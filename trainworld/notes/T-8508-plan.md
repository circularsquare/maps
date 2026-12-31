# T-8508 plan: level track for the turnback at a line's end

**Call made mid-build, 12-31 00:04 (orchestrator, to t8508):** Neon's review: FIX 1, everything else holds. C:\Users\anita\projects\maps\artifacts\trainworld\review\t8508-T-8508-code-written-20261230235758018344-neon.md The crossed-stretch fallback gives up the 70 m of turnback room even when master's own level code would drop that same crossed stretch without it (a short crossed stretch in the middle of a long hop, or one eaten from the far end). Fall back only when the plain settle keeps a crossed stretch that the one with room loses. Add the test it names, run the two focused tests and the pipeline suite, and report done.

Pipeline only, one file and its test. No game rule, Rust or player text changes. Scripts and figures: `artifacts/trainworld/scratch/t8508/`.

## Diagnosis
- A crossover cannot lie on a ramp (`net/xo_room.rs#split_point_ok`, `busy_spans`). `reallevels.py` starts a ramp 30 m past a line end's platform
  (10 m in `reach`, 20 m `SLACK_M`). A turnback crossover needs about 75 m there, so it goes beyond the ramp: 200 m a level.
- On Mexico City's Line 7 (El Rosario, level -1 to -3) it lies 599 m from the stop, on the Oedo Line (Hikarigaoka, -1 to -3) 716 m.
- Past 450 m (`throat.rs#THROAT_MAX_M`) the track between crossover and platform is no longer part of the turn. Trains use one of its tracks both
  ways, so it counts as single track: run time + 120 s each way, 325 s a train on Line 7 and 335 s on the Oedo. That is 11.1 and 10.7 trains an hour,
  10.0 and 9.7 at the 90% `fit_trains` aims for, then whole trains rounded down.
- `fit_trains` cuts to the game's own limit. It is not the fault. The limit counts every train on the one track though the end has two platforms, which is
  strict, but it is the rule players' track gets too. This plan leaves it.

## Rule
**The first track past a line end's platform stays level far enough for a turnback crossover, wherever the hop has room for that and its ramps.**

## Steps
1. `pipeline/reallevels.py`: `TURN_ROOM_M = 70.0`, added in `flat_at` at a node that is a station with one edge (`deg <= 1`). `flat_at`, `profile` and `settle` take the room as an argument.
2. In the loop over all edges, each edge is settled with the room, and without it where that gives None. So no station changes level for this.
   The written `flat` uses the same choice; `realsave` already places its ramps by `flat`.
3. The file's header and the ramp sentence in `docs/architecture.md` "Real networks" ("ramps of 200 m a level placed clear of platforms") say it.

The exact change, already tried, is `artifacts/trainworld/scratch/t8508/patch/reallevels.py` (diff it against the pipeline's file).

## Tests
- `pipeline/test_realcorridors.py`, new: `reallevels.assign` on a straight line whose end station (120 m platform) is at level 0 and whose next station is
  at -2. Hop of 2,000 m: the ramp starts at least 90 m past the platform (30 m on master, 100 m with the change). Hop of 680 m, too short for the room:
  levels and ramp as on master, and no station changes level. `scratch/t8508/test_ends.py old|new` is a draft that shows both.
- The existing `pipeline/test_real*.py`. No Rust tests: no Rust changes.

## Trial
Existing `realsave` of 12-30 (`scratch/t8503/new`), one core.
- The patched level code through the pipeline's own corridor step: Line 7 from 9.0 to 19 trains an hour (asks 18.5), Riyadh's Lines 2, 4 and 6 from 9-10 to
  17.6-18.6 (all they ask), Busan's Line 1 from 9.9 to 17.2 (asks 16.75), Tokyo's Oedo from 9.4 to 20.2 (asks 20), Chiyoda from 9.3 to 23.4 and Keio from
  9.7 to 24.2 (both ask 27). No station changed level in the four cities, every line still
  got its turnback, no capacity warnings. Lines' total run time the same or 2 minutes shorter (Tokyo, of 4,045).
- The same room put into 55 cities' kept track plans (`flat` raised by hand, not the patched code): lines under 75% go from 98 to 82, trains an hour from 15,851 to 15,989, no
  capacity warnings, no line lost. One line runs over 10% less: Hong Kong's TKL, 7.8 to 6.0, which is what it asks for.
- Not tried: London, Melbourne and Moscow (slow), Taiwan, and Beijing, Changsha and Singapore (their kept plans are too old for the current `realsave`).

## Done when
- Tomorrow's rebuild gives Line 7 and the Oedo at least 90% of what they ask, and `scratch/t8508/survey.mjs` then `join.py` over the new saves lists no
  line under "both ways on one track of a double, near an end" whose first hop has room. (`match.json` must point at the new build folders.)
- The cities must be built from the corridor step on. `realsave --resave --finish` keeps old ramps and does not fix this.

## Left out
- 26 lines (90 trains an hour short) end at a station where another line runs on, which gets no Terminal (`realsave` gives one only at a dead end), so they turn on
  one platform: 13.5 an hour at most. Giving a Terminal wherever a line ends would be within the game's rules but is Rust, untried, and changes
  other lines' room there. A task of its own.
- 133 lines are short because they share track with other lines. That is the game's rule working.

## Production files
- `trainworld/pipeline/reallevels.py`
- `trainworld/pipeline/test_realcorridors.py`
- `trainworld/docs/architecture.md`
