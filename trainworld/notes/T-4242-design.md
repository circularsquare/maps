# T-4242: weekend riders follow weekend trains

**Measured since, 12-22 (notes/T-4242-measured.md; these win over the text below):** 2 of the 40 held saves have switched lines (12 of 1,850 lines: Korea and Sao Paulo), Helsinki has none. One line switched off at midday on New York takes 25% of a full calculation (not 15%), since that part of the day settles a round later.

**Short version:** trips are only ever calculated for weekdays, and weekends are a scaled copy. I'd calculate weekends again only around lines that run on one kind of day and not the other.

## 1. What happens today

The game calculates a weekday in five parts: morning, midday, evening peak, evening and night. It uses weekday trains only. Saturday, Sunday and holidays take each line's weekday riders and multiply them by a factor for the kind of trip and part of the day.

**A line that runs on weekends but not weekdays**
1. A short-turn copy of a line has 0 trains on weekday middays and 2 on weekends.
2. With no weekday midday trains, it gets 0 weekday midday riders.
3. The weekend takes 0 times a factor, so it is still 0. The trains run nearly empty.
4. Changing only weekend trains never starts a new calculation, so waiting doesn't help.

**A line that runs on weekdays but not weekends**
1. It has weekday riders, so the weekend gives it a share of them, with no check that a train runs.
2. Those riders count in the line's total and the city's rail share. From reading the code, they also pay fares.
3. If the line runs for part of the weekend, people keep arriving in the empty part and wait for the next train. That explains the reported crowds.
4. If it has no trains all weekend, the code should draw no crowd. I found no cause for that version of the report, and did not reproduce it.

## 2. How common it is

**Not counted.** There are 40 held saves with about 2,079 running lines, and no existing tool prints weekend trains by part of the day. The real New York save has no line with its own weekend trains. Your Helsinki save has some, but I don't know if any are switched fully on or off. Two players have reported it.

## 3. Options

No option moves a weekday figure. Minutes are one agent's, judged from similar finished tasks.

**(a) No new calculation: a line with no trains carries nobody**
- **Weekday-only line:** no riders, fares or crowd when it doesn't run. Its riders count as driving or walking.
- **Weekend-only line:** still empty. There are no weekday riders to give it, so this fixes only half the reports.
- **What's wrong:** people who would take the next line over are lost. Someone who changes trains can still appear on their second line. Sharing riders between lines on the same track would help the short-turn copy, but that is a complicating factor and I'd skip it.
- **Extra calculating time and memory:** close to none expected, since it only adds up existing figures. Not measured.
- **One giant connected network:** no different.
- **Size:** 1 landing, 60-90 minutes.

**(b) Calculate weekends again only around switched lines**
- **The rule:** a line is "switched" if it has trains in a part of the day on weekdays and none on weekends, or the reverse. Only the cities it reaches are calculated again, only for that part of the day, plus long trips near its stations. Everything else stays a scaled weekday. More or fewer trains alone changes nothing, as now.
- **Weekend-only line:** gets riders, some of them from the full line beside it.
- **Weekday-only line:** has none, and nobody waits. Its riders move to other lines, cars or walking.
- **What's wrong:**
  - Far-off cities don't react. In an earlier test of switching lines, results were mostly 1-2.5% off a full calculation.
  - A line that runs on both kinds of day is judged at its weekday frequency, so its split with the short-turn is a little off.
  - Clicking a station on a weekend shows weekday routes until the last landing.
- **Extra calculating time:**
  - No switched lines: none.
  - Your Asia save: about 1% of the whole wait (2-3 of 220 s), measured for switching five lines in one area as an ordinary edit.
  - New York, one line switched at midday: about 15% more work by arithmetic. The wait is not measured.
  - Weekday figures appear first, and weekend ones follow.
- **Memory:** at most about 15 MB per switched part of the day on New York and 24 MB on Tokyo (estimates).
- **One giant connected network:** works well, because the game already recalculates only the touched cities after an edit. The bad case is someone who switches lines off everywhere on weekends, who pays nearly as much as (c).
- **Size:** 3-4 landings, 300-360 minutes.

**(c) Calculate the whole weekend**
- **Both cases:** right, and riders also react to more or fewer weekend trains.
- **What's wrong:** it reverses two of your calls: no second calculation (October 26), and fewer weekend trains crowd riders instead of losing them (November 12). The first weekend change also moves weekend riders on lines the player didn't touch.
- **Extra calculating time:** not measured. November's estimate was 45-55% longer loads when every line has its own weekends, and up to double on one core. Work is now shared more evenly between cores, so I'd expect more than 45-55%.
- **Memory:** about 7% more per worker (estimate).
- **One giant connected network:** a second full calculation, about 220 s more on your Asia save on one core.
- **Size:** about 9 landings, 600-720 minutes.

## 4. Recommendation

**Build (b).** It fixes both reports, costs nothing on saves without switched lines, and reuses how edits already work. "Switched lines get their own weekend calculation" is the one rule it adds to demand. Start after T-5993 (in review now), which changes how weekend totals are added up.

(a) is the simpler model, but it can't fix empty weekend-only trains, which both players reported. (b) already includes what (a) fixes, so building (a) first would be mostly thrown away.

In November you wanted loads down before deciding. Today's speedup cuts about 19% of the calculation on Belgrade, a save with many buses, and about 5% of the route search on New York. I found no timing that shows loads are faster overall. (b) adds nothing to the wait for weekday figures.

**Most likely to make this wrong:** players may switch many lines in one big city, where the extra wait is largest.

**Quickest check:** on the New York save, remove one line's weekday midday trains and time how long the numbers take to update. That is close to the work (b) would add. A one-off count of switched lines in the 40 saves would then show how often it happens.

## 5. Question for Anita

**For you**

Questions
- Should weekend riders be calculated again only around lines that run on weekends but not weekdays, or the reverse, while lines with just more or fewer weekend trains stay as they are? It adds no wait for saves without such lines and about 1% for a few cities on your Asia save, but weekend numbers could take noticeably longer in one big city like New York, so I'd time that before building.

## Her answer, 12-22
On hold: "lets hold off on building weekend, willt hink about it later". Also: "if people switch off a line its almost always in all 5 parts", so judge the cost by a city's full weekend being calculated again (up to about double for that city), not by one part of day.
