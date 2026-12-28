# T-8102 The network builder leaves room to turn at line ends (takes in T-8105)

Read 2026-12-27 on master and in `.tw-trees/t8094`. Real. **Start after T-8094 lands** (this is measured on its builds). Python only. The game doesn't change, and
nothing ships.

## Present state
Eight lines of the three trial cities have no way back and no refusal in the log (T-8105.md):
- **Six end at a station that is still two stations on one track** (Museum; Linden, Midway and Harold Washington Library in Chicago). `realcorridors.py#build` joins one
  station's stops only within 60 m; these are 102 to 129 m apart, so the end platform has no track of its own.
- **Two (Melbourne's 11) end too near the next stop.** `realshared.py#track_model` counts half a platform at every station. At the end of a track the
  game counts all of it (`platform_reach`), so the junction after a 200 m platform goes at 130 m, inside it. At today's builds 21 line ends in the
  three cities and 73 in nine shipped ones have under 26 m between platform and next node.

## Rules
1. A station has one stop on a track, however many places its lines name there.
2. At the end of a track the builder counts the whole platform, as the game does, and an end with too little track before the next node runs on past its stop
   by what is missing, half a platform at most.

## Change
1. **`realcorridors.py#build`, before `cluster`:** for each track (`m`) and station, take the mean of all its lines' stops as the one place, and use it in
   `cuts` for every line. The key is the station index in `lines[li]["stops"]`. A run that starts or ends at a stop, or whose first or last stop now lies beyond its own
   end, starts or ends at the stop's place, so no line goes back on itself. No distance limit: T-8094 already limits a place to 400 m, and none of the pieces in the
   trial cities is over 200 m. On a closed track take the mean the short way round.
2. The 60 m join below it stays, for stops on two different tracks.
3. **`track_model`, junction past the platform:** `plat / 2` becomes the platform's reach, the whole of it where `dead`, in both `side_off(..)` and the "no room" count.
4. **`track_model`, at its end:** for each station node with one edge, free track = the edge's length minus its platform minus the reach of a station at the other end.
   Below `BRANCH_CLEAR + 10` (30 m, over the 26 m the game needs), move the node out along its heading by what is missing, at most half its platform, and keep its old place as a point
   of the edge, so the track before the stop stays where it is. Count them in `st`.

Not done: T-7549's "no room means one platform track and no junction". No line of the trial cities needs it any more.

## What goes
Nothing in the code but the two `plat / 2`. A row of `realnet_ends.json` may no longer be needed; its own rule removes it at that city's next build.

## Checks
Tools row: the pipeline's unit tests, ruff, `gates.mjs`. Two short cases, in `test_realcorridors.py` (two lines stopping 100 m apart at one station give one cut, and a run that joins
the track between them doesn't turn back) and `test_real_tram.py` (a 40 m stop 73 m before the next one moves out 17 m; one with room stays).

**Then the orchestrator builds the three cities again:**

| | Lines first | Left out now | After this | Routes lost after this |
|---|---|---|---|---|
| Sydney | 22 | 3 | 0 | none |
| Chicago | 38 | 3 | 0 | none |
| Melbourne | 131 | 10 | at most 8: 96, Northern Victoria 2, SHM 5 | Northern Victoria, SHM |

No line that runs now may stop. The builder adds one count to `st`, pieces between two stops of one station: 0 in all three, from 6 (Sydney), 18 (Melbourne) and 30
(Chicago). Sandringham's end changes too, so SHM may run already after this; that is a bonus.

**The shipped 41** all get other junctions at dead ends on their next build. Before any of them ships, its count of running lines is compared with the shipped one,
as `ship` does already for lost service. The goal's "no shipped city runs fewer lines" is checked then, not in this landing.

## Stop and report if
- a run can't take its stop's place without turning back on itself (say which city);
- a trial city runs fewer lines than now, or one of the six named lines is still left out: print the pieces at its end;
- step 4 moves more than 30 ends in the three cities together (21 have under 26 m today).

## Production files

- `trainworld/pipeline/realcorridors.py#build`
- `trainworld/pipeline/realshared.py#track_model`
- `trainworld/pipeline/test_realcorridors.py`
- `trainworld/pipeline/test_real_tram.py`
- `trainworld/docs/architecture.md`

Size: about 40 lines of Python and the two tests. Opus: step 1 changes where every city's track is cut, and a wrong one is quiet.
