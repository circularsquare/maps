# Achievements, round 2 (design, not built)

From a brainstorm with Anita, 2026-12-29. Nothing here is a task yet. Lines marked (hers) are her calls; the rest are
proposals, and every threshold not marked is a first guess to test on real saves before building.

**What to aim for** (hers): avoid more "connect these two far apart places", the game has enough. Reward people who play
very locally.

## New achievements

Names and hovers are drafts for her to reword.

| Name | Hover | Rule | Points |
|---|---|---|---:|
| Money pit | A line that loses $50M in a day | Loss over the past 24 hours, counted as Money train counts profit: only once trips are calculated for the network as it stands, and only for a line that has run the whole 24 hours. Fares minus running costs and upkeep; new trains and construction left out (hers: only on real, calculated demand) | 3 |
| Scenic route | A line 3 times longer than the straight line between its ends | Ends at least 20 km apart (hers: a minimum distance). Circle lines don't count | 5 |
| Tourist | 100 attractions near your stations | 100 (hers), one step. Near = 500 m from a station on a running line. The attractions file has about 50,000, so a single big old city may be enough | 10 |
| Equator | A line that crosses the equator | A running line's path crosses latitude 0. Name hers | 5 |
| Trains town | A region with under 1M trips/day and 20% of them by transit | Said in trips, name hers. 769 of the 4,950 regions are under 1M (Tongyeong, Punta Arenas, Ibiza). No metro is: the smallest, Jerusalem, has 1.7M | 10 |
| One seat ride | Under 0.2 transfers per trip (hers, 12-29), with 10M trips/day | The other end of Transfers world | 15 |
| Everything station | A station with train, tram, bus, ferry and cable car | One station complex, a running line of each. Check that ferry stops and cable car stations can join a complex | 15 |
| Octuple tracks | 8 tracks side by side with trains on all of them | See below. Name and 8 hers | 15 |
| Cable car city | A city with 6% of its trips by cable car | Counted as Water city is. 6 hers | 15 |
| Stairs world | A station complex with platforms on 5 different levels | 5 hers | 10 |
| One line wonder | 3M trips/day with only one line | 3M hers. The most riders measured on one line in a real save is 1.9M (Tokyo save, 2026-11-03) | 15 |
| Stations world | 1,000 stations in one city | 1,000 (12-29, raised from 300) and name hers. Built train, tram and cable car stations and ferry stops of running lines in one region. Bus stops don't count (hers) | 15 |
| Grand central | 10 lines at one station complex | Running lines of any kind that stop there. Approved by her | 10 |

**Octuple tracks and tracks snapped by hand.** Tracks drawn next to others with the snap already join their bundle, in any
number, and tram beside train too (track rules R1, R2; T-6318). So those count for free. Only tracks drawn close by
without the snap would be missed. The new part is checking that a running line uses each of the 8.

## Points for each region's goals

(hers) Every region pays achievement points for its transit share, so playing one place well is worth something.

| Goal | Points |
|---|---:|
| 10% (the star) | 1 |
| 20% | 2 |
| 30% | 3 |
| 40% | 5 |
| 50% | 10 |

- All five are hers (12-29, down from 1, 3, 5, 7, 10). The 50% goal is new; the game has the other four.
- They add up: a region at 50% has paid 21.
- They join the same total as the achievements (T-5266), so they buy hats too.
- Measured: the big player save (336 lines) has 19 regions at 10% and 2 at 20%, so 23 points on top of the 123 its
  achievements pay. The typical one (50 lines) has none. All the hats cost 205.
- Goals reached before this ships pay at once: saves already record them. 50% starts from what the region has now.
- Counting: sum over recorded goals, nothing new stored but the 50% one.

## Map of the regions

Replaces T-5764 (hers, 12-07), which colored regions by peak share on a 13-color scale. The save keeps goals reached and
no peak share, so coloring by goals works on old saves from the first day.

- Opens from the achievements view. All 4,950 regions, pan and zoom.
- Six colors: nothing yet, then one per goal, 10% to 50%.
- A region too small to see at the current zoom is a dot (Macau, Ceuta, Melilla, some islands). It turns into its shape
  as you zoom in, so there is no list of small places to keep.
- Hover: the region's name and best goal.
- Tick box "Include other games": off shows this game, on shows the best of all your games (hers).

## Several games

- (hers) An achievement you have in another game but not this one shows its medal pale in place of the empty box. Hover:
  the rule, then "Earned in Tokyo 2". Points stay separate per game.
- The n/N count is this game only.
- A hidden achievement earned in another game shows pale too, since you already know it.
- Copies of other players' networks, modded games and sandboxes don't count as your other games.
- Where it comes from: each save's entry in the saves list gets its achievements and goals, so no save has to be opened to
  read them. An old save's fill in the next time it is opened, or in one quiet pass.
- Deleting a save takes its pale medals with it. She is fine with either way; this one needs no extra record.
- First version: games saved in this browser. Games only on the account come later if wanted.
- Pale means about 20% (hers); check it reads as a medal on light and dark.

## Sandbox

(hers) The medal button and the view show in a sandbox too, with other games' medals pale. Nothing can be earned. One line at
the top: "Sandbox games don't earn achievements".

## Sound

There is none today: the notice at the bottom left is silent. Add a short one with the notice, through the same volume
setting as the building sounds. Several at once play it once. Achievements filled in when an old save opens stay
silent, as their notices do. A region's goal plays a quieter version.

## Order

1. Sound, and the view in a sandbox. Small, no dependencies.
2. Region points and the 50% goal, after the hats (T-5266) land, since they share the total.
3. The new achievements.
4. Other games' pale medals (needs the saves list change).
5. The map, with its tick box, which needs 4.
