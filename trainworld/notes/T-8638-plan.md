# T-8638: suburban lines without a mapped frequency share their railway's trains

Counts for Anita: notes/T-8638-counts.md. **Nothing is built before she has seen them.** Worth building, but only together with the rebuild after T-8572 and T-8573: on its own it isn't worth ten city rebuilds.

## The rule

A suburban line whose frequency is a guess keeps it, unless the double tracks the map shows on some stretch of its way would be over three quarters full. Then the guessed lines there are scaled by one factor to fit what the other trains leave, each line taking its tightest stretch, never under 2 an hour (or its own guess where that is lower).

- **Why three quarters**: T-8573's plan measured it. Up to 0.75 full no line ran under 90% of what it asks; from 0.75 to 0.9, 9% did. At 0.6 Moscow asks 24 trains fewer for no gain; at 0.9 and over trains go missing again.
- **Why 2 an hour**: it is the half-hourly guess the extract already gives a suburban train without a line of its own.
- **Why nothing simpler**: one line's 8 trains shared by a whole railway gives each Vitebsky line one every 80 minutes and starves Berlin, Brussels and Nagoya, where the guess fits. Today's trimming after packing comes too late, because the extra track is laid by then.
- One pass. Trains a line gives up on one stretch aren't handed to others elsewhere: doing so gains 11 trains in Moscow, 3 in Osaka and none in Saint Petersburg, for a loop that is harder to explain.

## Build

1. `realnet.py`, `load_osm` and `build_lines`: a commuter line gets `"guessed": true` when its route has no mapped interval, no stated rate, no country rate. The half-hourly ones stay unmarked: they carry an interval from the extract and are low already. Timetabled feeds never get it.
2. `realcorridors.py`, `build`: a new function `share_guessed`, called once the mapped track counts (`tracks`, `tracks_wide`) and section times are known and before anything reads a load. Mapped double tracks are counted as `cap` counts them: half the larger count, rounded up. Skip pieces off the graph and under 500 m (station throats, where the count is poor). Scale all three demand levels by the peak's factor, and write the result into the lines it holds in memory, so packing, `trim_lines` and the output read one figure. Each output line also gets `asked`, its trains before `trim_lines`.
3. `realcompare.py`, `build_facts`: what a line's data asks is `asked` from the corridors file, else today's figure. Otherwise the ship check calls every Vitebsky line a loss.
4. `docs/architecture.md`: the rule in the paragraph on OSM rates, and in the one on double tracks.

**Readers of a line's rate**: `realcorridors.py` `route_hops` (only which class of line has most trains on a chain; runs before the share, leave it), the local `tph` list and `load`, `trim_lines`, the output; `sim/src/bin/realsave.rs` `lay_line` (reads the corridors file, so follows by itself) and its copy of `demand`; `realcompare.py` `build_facts`. `realcountry.py` and `realauto.py` read the built save's own figures.

**Derived state**: none kept. No save format, no game code, no player text. Shipped networks change only when rebuilt.

## Deletes
Nothing. `trim_lines` stays for lines with a known frequency.

## Proof
- Two unit tests in `test_realcorridors.py`: eleven guessed lines on one mapped double track come to three quarters of it at most, or 2 each; a line with a mapped rate beside them is untouched. One in `test_realcompare.py`: `asked` is read. No expected result changes.
- Track plans only (no saves) for the 32 cities of the counts, tree against T-8573's: the 22 unchanged cities come out identical, and the others within 1 train an hour of the counts file, or the report says why.
- After the joint rebuild: trains run against trains asked with T-8573's `proof.py` for Saint Petersburg, Moscow and Osaka. No guessed line that reached 90% of its ask before falls under it.
- Shipping refuses a network that loses over 10% of its trains. Saint Petersburg will, perhaps Moscow: those take `--accept` with this task as the reason, after Anita's yes.

## What the player will see
- **Saint Petersburg**: good: one double track out of Vitebsky station as on the map, where the plan has up to six side by side; about 240 km less invented track. Bad: each of its 11 lines goes from a train every 8 minutes to one every 30, and the city's suburban trains drop from about 227 an hour to 144, so riders there wait longer and fewer come.
- **Moscow**: good: about 190 km less invented track, and lines run close to what they ask. Bad: little, from about 217 trains an hour to 198; Savyolovsky and most Paveletsky lines stay near one every 25 minutes, and the short Paveletsky line to Biryulyovo drops from one every 7 minutes to one every 22.
- **Osaka**: good: one double track on the Kansai Airport bridge instead of four. Bad: the six guessed lines over it, Haruka and the Nankai airport express among them, fall to one every 30 minutes, which is thin for an airport. The fix for that is a stated frequency for those lines, a row each in `realauto.json`, not a softer rule.
- Barcelona is halved on paper (78 to 40) but ran 42, so nobody would notice.

Goals: none made less true. Track rules: none touched.

## Order and estimate
After T-8573 lands (same file), before the joint rebuild. 60 minutes: 25 code, 15 tests and docs, 20 track plans on 1 or 2 cores. Builder Sonnet or Neon. Clear of `realshared.py` (T-8571, T-8593).

## Production files
trainworld/pipeline/realnet.py
trainworld/pipeline/realcorridors.py
trainworld/pipeline/realcompare.py

## Anita's yes (01-01) and the check's corrections (they win over the text above)
Anita, 01-01: "sure", with Saint Petersburg's 11 Vitebsky lines going from a train every 8 minutes to one every 30 in front of her.
`T-8638-check.md`, all four worked in:
- **The call:** `share_guessed` runs after `s_of` and before `tph` is cached (realcorridors.py about 878); `tph` is built after it. It reads
  only the lines that are on a piece (`li in on[pid]`), since `P["lines"]` is filtered later.
- **The mark:** a line is guessed when none of its route's relations has an interval (conditional ones too), a stated rate (`ov.get("tph")`,
  not `stated`) or a country rate. The floor is the smaller of 2 an hour and its own guess; the factor never goes over 1.
- **`trim_lines` afterwards** may still cut lines on an overfull pair. That is today's behavior and stays.
- **Osaka's airport lines** aren't part of this task: stated frequencies for them belong to T-8670.
- **Order:** T-8653 and T-8641, then T-8661 (it merges doubled lines in Saint Petersburg, Moscow and Osaka, so the counts change), then this.
  Count again after T-8661, before building: the proof compares with that new count, not with T-8638-counts.md. Then a short last check.

## Next step: metro and tram lines too (from T-8744, 01-01). Not approved yet: counts per city first, then Anita
- **What:** the same rule for guessed metro and tram lines: drop the "commuter line" condition from the mark and nothing else. Her yes of 01-01 was for suburban lines only, so until she has seen these counts the build stays with those.
- **Why:** Chicago at Ashland. The map has 2 tracks, but the guesses (Green 17.75 and Pink 18.75 trains an hour) come to 1.22 of a double track, so the planner lays a second one. Under the rule the two would ask for about 22 together.
- **Size today, in extra track** (`artifacts/trainworld/scratch/realstations/guess.py`, made from the published saves): metro 216 km in 18 networks: Chengdu 45, New Delhi 26, Washington 23, Shanghai 22, Beijing 21, Taiwan 19, Chongqing 13, Changsha 11, Chicago 9, Istanbul 7, Hong Kong 5, Riyadh 5, Shenzhen 4, Rio de Janeiro 3, Suzhou 2, others under 1. Trams 34 km, shared metro and suburban stretches 15. It says nothing yet about trains lost.
- **Count first** (track plans only, no saves), together with this task's own recount: per city, metro and trams apart, trains an hour asked before and after, the lines that drop most and to what, and km of extra track saved.
- **Look hard at** cities where the real metro does run that often on the mapped tracks (Chengdu, Shanghai, Beijing): three quarters of a double track may be too low for a metro, and the floor of 2 an hour is a suburban figure. If the counts show a busy metro thinned out, the answer there is a stated frequency or no change.
- **Then** one question to Anita with the worst cities by name. Yes before this task is built: same landing, about 10 minutes more. Later: its own small change, before the joint rebuild.
- **Order:** T-8744 also lands before this task, and it makes lines longer, so the recount comes after T-8661 and T-8744.
