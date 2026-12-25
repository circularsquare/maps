# Holiday places (T-6846): the rule and the build plan, a draft

Written in the T-7600 planning session, 12-24 late. Replaces "L2" in `T-6730-plan.md`. Not checked yet; nothing built. Her go for the build: "i think this is fine to build" (12-24 ~22:50).
Released with domestic trips and trips abroad only (`T-7600-joint.md`). Scripts: `artifacts/trainworld/scratch/t7600/s3/` (`both.py`, `need.py`, `hand.py`, outputs beside them), older ones in `s2/tourists/work/`.

## The rule

A place draws faraway trips by its people (x density^0.75), plus **extra people for its holidays**. The extra moves trips, it adds none: every pot stays as it is.

1. **Any place: 100 people per hotel room beyond the usual number** for its people in its country, x the share of guests from home. Below the usual number: nothing.
2. **Places on a hand list: the list's number in place of rule 1.** One number a place, in millions of people. Her call 12-24: rooms alone leave Orlando and Okinawa far too low.
3. Density does not multiply the extra (tested, worse).
4. **Nearby trips: rule 1 only, 50 people a room** (counted pairs of 100-300 km in the US and Japan are missed alike at about 40). The hand numbers are for faraway trips: on nearby ones they would double Orlando's.
5. Travelers from abroad: a second number a place, from its share of visitors from abroad (Hurghada 95%, hers). The trips abroad session drafts that list.

It replaces today's resort boost, the six countries without one, and Japan's 79 towns' own rule.

## How the hand numbers are set

- **US and Japan: from counted trips.** The number that makes a place's counted pairs (US 500 km up, Japan 400 up) come out as near to real as ordinary pairs do, all places solved together (`hand.py`).
- **Elsewhere: from real visitors a year from the same country** (being looked up, `s3/resorts/resorts.csv`): the number that brings that many faraway arrivals.
- The number is worked out once and written down as a plain figure she can change. The game's pipeline solves nothing.

Solved so far, millions of extra people (rule 1 alone would give): see `hand.txt`. Miami 29.3 (2.5), Orlando 27.4 (4.6), Las Vegas 18.7 (8), Lee County 14.3 (2.7), Tampa 11.6 (0.5), Escambia 5.5 (1.2), Sarasota 2.8 (0).

| Thousand trips a day, both ways | Counted | No holidays | Rooms | Rooms and list |
|---|---|---|---|---|
| New York - Orlando | 28.0 | 6.1 | 7.2 | 13.9 |
| New York - Miami | 58.4 | 17.6 | 16.1 | 21.2 |
| New York - Fort Myers | 8.3 | 3.0 | 3.4 | 5.9 |
| Chicago - Orlando | 9.5 | 1.1 | 1.3 | 2.7 |
| Tokyo - Okinawa | 15.3 | 4.2 | 4.8 | 10.5 |
| Tokyo - Sapporo | 25.2 | 16.0 | 16.2 | 18.8 |
| San Francisco - Las Vegas | 13.3 | 6.3 | 9.8 | 12.6 |
| Ordinary: New York - Chicago | 27.3 | 32.1 | 27.8 | 23.5 |
| Ordinary: New York - Los Angeles | 13.8 | 18.6 | 15.8 | 13.1 |
| Ordinary: Tokyo - Osaka | 138.5 | 118.0 | 115.2 | 106.4 |

Typical miss over all counted far pairs: US 2.28x, 2.07x, 1.86x; Japan 2.07x, 1.97x, 1.78x (no holidays, rooms, rooms and list). Country totals 1.62x throughout.

- **The table above is not a test: the sizes were set from those same pairs.** The test (`holdout.py`, five random halves): sizes from half the pairs, judged on the other half. Unused pairs to listed places, typical miss US 2.37x to 1.87x, Japan 2.21x to 1.77x
  (rooms, then rooms and list); how much of the ordinary level they reach, US 0.52 to 0.86, Japan 0.62 to 1.03. Pairs not to listed places: unchanged (US 1.92 and 1.93, Japan 1.80 and 1.81). One leak left: I picked the places after seeing
  which ones were short over all pairs. Nothing tests the other countries' sizes, which come from visitor totals.
- **Weak sizes**: Hawaii County, Atlantic City, Missoula, Honolulu rest on 2 or 3 pairs each, and only US pairs over 1,000 trips a day are listed, so small places look better than they are.
- Trial list also holds Denver and Salt Lake City (skiing, mountains) and New Orleans: to be shown to her as part of the list. Atlanta, Nashville and Charlotte are short of trips too and are not holiday places: left out.

## The attractions data (her idea, 12-24)

It finds the theme park places and misses the beaches: visits per resident a year are Las Vegas 20.9, Honolulu 14.8, Orlando 8.8, but Okinawa 5.7 (Tokyo 5.6), Miami 2.5, Lee County 0 (Chicago 4.5). Washington has 11.3 and needs no more trips. Of its 34,017
places 1,314 have a real figure. So it is good for picking candidates, not for sizes.

## Open

- The rest of the world's list with sizes; then she looks at the whole list once.
- Holes: no hotels for Brazil outside the southeast, Syria, Jordan, Lebanon (rule 1 gives them nothing; the big Brazilian beach places come from the list, so a download may not be needed).
- Where a place's extra lands inside it (hotel points), the landings and the check.
