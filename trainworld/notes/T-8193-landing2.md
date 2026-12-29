# T-8193 landing 2: a joined station goes by its main trains

Built in the cloud on master c6bdc061b. Changed: `sim/src/bin/realsave.rs` only. **No real city was run**: their files
aren't in the repository.

**Rule** (`named_by`). In each group of stations the game joins, if more than one kind of train stops there, the station
with the most important trains gives the name (commuter, metro, light rail or monorail, tram), then the one with most
lines, then the oldest. A blank name never wins. That station is saved with `named: true`, so the game takes its name.
A station joined to no other, a group with one kind of train, the app, the game's own naming rule and the save format are unchanged.

**Read in the code**
- `name_joined` runs after `merge_old_stations` and its reload. A merged station keeps its node's number, and nothing from
  there to the save renumbers nodes, so `line_stops` gives the final stations. The second test checks this too.
- Shared track and one track per line both fill `line_ids` and meet before the merge, so both go through it.
  `--resave` doesn't: it rewrites a finished file, so a city needs its save step run again to get the new names.

**Choices**
- "Most lines" counts every line at the station, of any kind, each once.
- A station where no line stops ranks last: it wins only if every other name in the group is blank.
- A line with no kind stops the run just as an unknown kind does (`realsave: unknown kind of line ...`).

**Tests**: default 1431 passed, 41 ignored; `demand` 1770 passed, 50 ignored; both as on master. Those `--lib` runs leave
out the two new tests, which run with `cargo test --profile agent --bin realsave --features demand,track-api` (2 passed).
They cover the five asked cases, a lone station with two kinds, an unknown kind, and the marks after saving and loading. On that test's small network, a
one-off probe gave the same running lines and the same file apart from the marks, with and without the call.

**To look at on real cities**
1. The log, after "stations made anchors": `joined station named "X", not "Y"` for each changed name, then
   `joined stations with several kinds of train: N named by their main trains`. Read each X as the name a rider would use.
2. Melbourne: Flinders Street, not "Stop 11: Collins Street"; also State Library, Town Hall, Anzac and Glen Huntly.
3. Changed names per city, near the plan's count or a little above (it used only the 100 m rule): Milan 19,
   Bucharest 12, Budapest 11, Vienna 8, Amsterdam 7, Melbourne 7; 103 in 23 cities.
4. Against the old save: the same lines, running count, turnbacks and reload check. Only names should differ.
5. In the game: the joined station shows the new name on the map and in its panel.
