# T-8573: Real railways get the number of tracks the map shows

Written 01-01 from master's code, with the rule tried in a scratch copy on saved plans (nothing built, no save made). Scripts and the trial: `artifacts/trainworld/scratch/t8573p/` (`trial.patch`).
**Small**: about 45 lines of Python in one file, two tests. After 0.6, for the next rebuild. Worth building, but the task's goal has to turn round.

**Differs from the task's text.** No real tracks were lost. Near Ladozhsky the map has 2 tracks (one double track) for 20 km, in the lines graph and in the graph of all track alike. The old plan's 3 double tracks were invented, and so are
the new plan's 2. The shipped Vitebsky line has 6 double tracks where the map has 2 or 3 tracks. Suggested goal: "Rebuilt real networks have the tracks the map shows, or the fewest more that their trains
need, and PATH keeps to its own track in New York". Suggested title: as above.

## Where the count comes from (`realcorridors.build`, the loop that sets `cap` and `fresh`)
1. `cap` starts from the map (half the parallel tracks within 30 m, rounded up). That part is right.
2. `apart` raises it to the number of line groups that share no mapped track. The map draws a double track as two tracks, so a line put on the up track and one put on the down track count as two railways.
3. If a double track is still over `APART_LOAD` (1.15 of what it can carry), `cap` jumps to the number of routes (`units`), up to 11.
- **Old Ladozhsky plan:** all six lines on one of the two tracks, 1.5-1.7 full, so step 3: 3 double tracks. **New plan:** the line shapes moved a few metres, four lines on one track and two on the other, so step 2: 2 double tracks at 0.8, and step 3 never runs.
  For 3 km no mapped crossover joins the two tracks (`CONNECT_M`, 2 km), so they become two corridors of one double track each. That is the "3, 2, 1".
- **Moscow, Paveletsky:** the same flip, 2 to 6 double tracks from piece to piece, where the map has 2 to 4 tracks.
- **Why so full:** the map gives these lines no frequency, so every stopping pattern gets the default, about 7 trains an hour. Vitebsky's 11 patterns ask for 80 an hour on a double track. Not this task (last section).
- **A second fault:** a piece partly in tunnel counts only tracks with its first stretch's tunnel tag, so some count 0 (Osaka 87 km, New York 36, Moscow 25). Near Tokyo station the map has 4 tracks and the count says 0.

## PATH at 33 St (`route_hops`)
Not "one operator, two routes". All three patterns run on the subway's track between 33 St and 23 St, one beside the B and D, two beside the F and M. The first routing puts them on the subway's express tracks. The second makes those cost three times more, but the
subway's local tracks were used by nobody in the first routing, so they have no owner and cost nothing extra, and they lie a few metres nearer than PATH's own. "One route between the same two stops" would put all three on the F and M's track, so it is dropped.

## The rule
- **Main-line trains share whatever tracks are there.** A piece with only main-line lines gets the map's count. Only if its trains would fill a double track past `APART_LOAD` does it get more, one at a time, until none is over `MAX_LOAD` (0.9).
- **Spare track beside another company's line, joined to it, is that company's,** and costs as much as that company's own track.
- Metros, trams and light rail keep `apart` and step 3 as they are: there two lines side by side really are two railways, and the map often draws each as one line (Victoria and Piccadilly at Finsbury Park).

**Why not the map's count alone?** Tried: Saint Petersburg's suburban trains fall from 261 to 161 an hour and Tokyo's Yamanote from 24 to 11, because the trains asked for are too many or counted twice. **Why not add track from 0.9?** Tried: Rome gets 28 km of double track more than today.

## Changes, all in `trainworld/pipeline/realcorridors.py`
1. `build`: a `main_line(ls)` test on `line_key`; for those pieces no `apart`, and the add-one loop in place of the jump to `units`.
2. `build`, the track count: compare tunnel tags with the mapped track nearest each sample, not the piece's first stretch.
3. `route_hops`: unused tracks beside used ones take their neighbour's owner, and count as another class's only for a line of another `feed`. `track_groups` gives up its pair search to a helper both use (`track_pairs`).
   **Keep the `feed` test:** without it London's Circle moved onto the Victoria at King's Cross.
4. The text at the top of the file, and one paragraph in `docs/architecture.md` "Real networks".

## Tried on the saved plans (`scratch/real63/out`)
Extra track: km of double track over the map's count, main line only. Trains: suburban trains an hour the plan can hold, by its own estimate; the built save decides.

| | Extra track, now | With the rule | Trains, now | With the rule |
|---|---|---|---|---|
| Moscow | 218 | 109 | 274 | 271 |
| Saint Petersburg | 209 | 129 | 261 | 261 |
| Osaka | 118 | 37 | 764 | 768 |
| Tokyo | 74 | 62 | 1,208 | 1,208 |
| Sapporo | 70 | 35 | 37 | 37 |
| Rome | 16 | 8 | 85 | 85 |

Ladozhsky comes out at 2 double tracks all the way (3 in the first 0.7 km, as mapped), Vitebsky at 4. New York: three hops change, all PATH's, now on its own track; no other line moves. London, tried with the 0.9 version: no Tube hop changes, 19 main-line hops do.
**Which cities change:** those six, and by a rougher count Melbourne, Barcelona, London, Fukuoka, Paris, Brussels, Lisbon and Madrid (10-40 km each), Stockholm, Guangzhou, Rio, Mumbai, Santiago and Seoul (under 6). New York by PATH and the tunnel count. The rest only where a piece is partly in tunnel.

## Checks
- **Tests** in `pipeline/test_realcorridors.py`, in the way of `TrackFamilyTests`: six suburban lines over two parallel tracks get the same number of double tracks whether they lie on one track or are split over both; a line of another feed takes its own track, not the nearer spare one.
- **Plans, no build:** `cap.py <city> real63/out <tag> <pipeline folder>` (1 core, 5-120 s a city), then `steady.py`, `cmp.py <before> <after>` and `hops.py`. Saint Petersburg, Moscow and New York must give the figures above. Then London and Tokyo: no metro line on another's track.
  Known: in Tokyo the JR branch to Narita Airport and the Keisei main line each get 3 km longer. Look at why; if the new way is wrong, route lines off a full piece only past `APART_LOAD` too.
- **Builds (orchestrator), with T-8572's `realsave`:** Saint Petersburg, Moscow, New York, against the shipped saves. Ladozhsky's and Paveletsky's lines at 60% of their shipped trains or more. If not, fill to `PACK_LOAD_RAIL` (0.6) in the add-one loop: more extra track, still steady.
- The 63 shipped networks stay as they are. A rebuilt Moscow or Saint Petersburg will show fewer tracks than today's.

## Order with T-8572 and T-8574
**T-8573, T-8572, T-8574, then one rebuild**, with T-8571 and T-8593 in it. They share no code, so three plans stay. T-8572 may be written at the same time, but its city figures must come from this task's plans: Rome's line past Colli Albani goes from 3 double tracks to 2 (the map has one), so its
Rome targets need measuring again. This task mends the PATH crossing T-8572 left open. T-8572 is still needed wherever double tracks really lie side by side (New York 23 St, Stockholm, Melbourne). T-8574 comes last: its three short pieces must be found again in the new plan.

## New work to file
**Suburban lines without a mapped frequency share their railway's trains.** Context: each pattern gets about 7 an hour, so 11 patterns make 80 an hour out of Vitebsky vokzal. Goal: such a railway asks for no more trains than its mapped tracks carry, and the extra track goes. It changes trains in many cities, so Anita should see the counts first.

## Production files
- `trainworld/pipeline/realcorridors.py`
- `trainworld/pipeline/test_realcorridors.py`
- `trainworld/docs/architecture.md`
