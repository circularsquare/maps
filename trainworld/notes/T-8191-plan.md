# T-8191 plan: a line end without room to turn moves farther out

Landing 3 of notes/T-8193-plan.md, as a file of its own (checked there: notes/T-8193-check.md, notes/T-8193-plan-check.md). Landings 1 and 2 are on master.

- `build_one` (`realauto.py`) already reads "turnbacks refused: ... NoRoomForCrossovers ... X to Y" from the log (`not_running`). A line refused for that alone goes into
  `auto_<city>_farther.json` ({line: which end}) the first time, not into `auto_<city>_drop.json`. Refused again, it is dropped as today.
- `build_one` clears that file at its start, where it clears the drop list.
- `realcorridors.py` `build(city, out_dir, avoid)` opens it from `out_dir` and passes it to `realshared.track_model`, which places line ends and adds 30 m at those ends only (`TURN_CLEAR`, `moved_ends`).
- One more pass for a city with refused ends; `BUILD_PASSES` is 4. Boston Green-E, Bucharest 23 and one Milan 14 pattern need it. Other cities' ends don't move: without a refused end the output is the same to the byte.

## Tests
Made-up routes in test_realauto_places.py: a line refused at one end is tried farther out at that end only; refused twice, it is dropped; the file is cleared at the start; a city with none builds in the same passes as today.
The build of Boston, Bucharest and Milan is not the worker's: it comes with the rebuild of the cities.

## Production files
- `trainworld/pipeline/realauto.py#build_one`
- `trainworld/pipeline/realcorridors.py#build`
- `trainworld/pipeline/realshared.py#track_model`
- `trainworld/pipeline/test_realauto_places.py#*`
- `trainworld/docs/architecture.md#*`

VERDICT: simplest
