# Holiday places (T-6846): the rule and the build plan, a draft

Written in the T-7600 planning session, 12-24 late. Replaces "L2" in `T-6730-plan.md`. Not checked yet; nothing built. Her go for the build: "i think this is fine to build" (12-24 ~22:50).
Released with domestic trips and trips abroad only (`T-7600-joint.md`). Scripts: `artifacts/trainworld/scratch/t7600/s3/` (`both.py`, `need.py`, `hand.py`, outputs beside them), older ones in `s2/tourists/work/`.

## The rule

A place draws faraway trips by its people (x density^0.75), plus **extra people for its holidays**. The extra moves trips, it adds none: every pot stays as it is.

1. **Any place: 100 people per hotel room beyond the usual number** for its people in its country, x the share of guests from home. Below the usual number: nothing.
2. **Places on a hand list: the list's number in place of rule 1.** One number a place, in millions of people. Her call 12-24: rooms alone leave Orlando and Okinawa far too low.
3. Density does not multiply the extra (tested, worse).
4. **Nearby trips: 50 people a room, and no list number except Jeju's and Dalmatia's** (counted pairs of 100-300 km in the US and Japan are missed alike at about 40). The hand numbers are for faraway trips: on nearby ones they would double Orlando's.
5. Travelers from abroad: a second number a place, from its share of visitors from abroad (Hurghada 95%, hers). The trips abroad session drafts that list.

It replaces today's resort boost, the six countries without one, and Japan's 79 towns' own rule.

## How the hand numbers are set

- **US and Japan: from counted trips.** The number that makes a place's counted pairs (US 500 km up, Japan 400 up) come out as near to real as ordinary pairs do, all places solved together (`hand.py`).
- **Elsewhere: from real visitors a year from the same country** (being looked up, `s3/resorts/resorts.csv`): **half** of those visitors as faraway arrivals (`size2.py 0.5`), minus half of the
  100-300 km arrivals the game already brings (not where the count is of air passengers or mainlanders). Half, because all of them gives Okinawa 69M and Las Vegas 62M against 36M and 19M from counted trips; half gives 29M and 23M. (Those two places' visitor
  totals, 7.2M and 36M, are from memory: look them up before the numbers are final.) A country's whole list is cut together where its other places would lose over 15% (Colombia, Vietnam, Thailand, Saudi Arabia; New Zealand slightly): at full strength Vietnam's would lose 84%.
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

## Second pass, the same night: flyers as the yardstick (this wins over the sizes above)

Her answer to the first list: "these boosts seem fine. how did u decide what to look at? what are we still missing, potentially?" and "phu cuoc 4.9 / 0.1 / 0.6 ... why did u decide on 0.6 after instead of 4.9?"

- The first world list began as places I knew. `air.py` checks every place by its arriving domestic flyers (flights project, FR24, routes of 250 km up) against the model's faraway arrivals.
- **Half the arriving flyers agrees with the sizes from counted trips**, which never saw them (millions a year, half the flyers / counted): Miami 16.2 / 16.0, Las Vegas 13.7 / 13.9, Tampa 6.8 / 7.1, Orlando 12.7 / 15.3, New Orleans 3.6 / 4.1, Sarasota 1.7 / 1.6, Hawaii County 1.7 / 1.4,
  Okinawa 4.8 / 4.0. Worse: Salt Lake City 7.5 / 5.7, Sapporo 5.1 / 3.3, Lee County 2.9 / 5.9, Honolulu 3.1 / 0.9 (island hops), Denver 20 / 14.3 (people changing planes).
- So the rest of the world is sized to half the flyers (`size4.py 0.5 x 0.15`, airports given to places by hand in it), the 15% limit as before; from visitors where the flight data is thin (Mecca, Pattaya, Da Lat, Mineral Waters; Goa and Sochi keep the first list's sizes).
- **A fault it showed:** taking half of the nearby arrivals off a visitor total dropped places people fly to. Phu Quoc's zone is mostly the mainland (Rach Gia), whose nearby trips were counted as the island's. Cancun, Sicily, Sardinia, Corsica, Boracay, Kota Kinabalu, Gran Canaria,
  Bodrum, Natal, Foz do Iguacu, Samui, Lanzarote and Gold Coast are new for it. The list: `artifacts/trainworld/review/holiday-places.md`.
- **Still missed by both:** places reached by car or train and without a counted pair (the Alps, Rimini, lakes, national parks, Gangneung); airports whose place is not built or far off (Ishigaki, Miyako, Bozeman, San Andres, Key West, Queenstown's own); countries with thin flight data (Russia, India, Vietnam);
  seasons.
- The scan's other names are hubs or airports in a small zone beside their city (Beibei, Gaochun, Xinzheng, Hiep Hoa, Indaiatuba): not holiday places.

## Third pass: hubs out, small countries in (her two questions, 12-24 late)

- "denver seems dubious to me. isnt that just a transfer hub?" **Yes: Denver and Salt Lake City are off the list.** The US counts put people changing planes on the hub's pairs (`research/us-long-trips-nhts-vs-nextgen.md`), and the other places short without being holiday places were hubs too (Atlanta, Charlotte).
  The rest solved again without them (`hand2.py`, 14 places, also without Miyazaki, Nagasaki, Wakayama): US all pairs 1.95x off (2.07 rooms), Japan 1.81 (1.97). Miami's counts may hold some changing planes too; not separable.
- On Greece: "i would imagine its impact as like we shift travel from athens/athens suburbs to the aegean". **She is right, and rule 1's nearby half already does it** (`small.py`; arrivals from 100 km up, M a year, no holidays / rooms / real visitors): Rhodes, Kos and the Cyclades 0.60 / 2.55 / 1.6; Crete 1.01 / 2.10 / 1.2 (1.5 flyers);
  Corfu 0.52 / 2.08 / 0.2; Tyrol 1.15 / 2.18 / 1.5; Salzburg 1.34 / 2.52 / 2.2; Graubunden 1.84 / 2.47 / 1.9; Istria 0.70 / 0.85 / 0.9. Only Dalmatia is short: nearby number 0.6M, 0.74 to 1.17 (1.2 real). So the list holds two nearby numbers, Jeju's and Dalmatia's. What I told her first, that the list "wouldn't help"
  small countries, was about the faraway number only. The rooms may be too strong for Corfu.

## The attractions data (her idea, 12-24)

It finds the theme park places and misses the beaches: visits per resident a year are Las Vegas 20.9, Honolulu 14.8, Orlando 8.8, but Okinawa 5.7 (Tokyo 5.6), Miami 2.5, Lee County 0 (Chicago 4.5). Washington has 11.3 and needs no more trips. Of its 34,017
places 1,314 have a real figure. So it is good for picking candidates, not for sizes.

## Open

- **The list, 44 places: `artifacts/trainworld/review/holiday-places.md`** (made by `s3/listout.py`), put to her 12-24 late. Not on it because rooms and nearby trips already bring enough: Bali, Mallorca, Cancun, Gold Coast, Nice, Phuket, Chiang Mai, Italy's and Germany's coasts,
  Cape Town. No use there, since the country has next to no faraway trips to move: Austria, Switzerland, Croatia, Bulgaria, Greece, Taiwan. Left out for weak figures or a tiny change: Mazatlan, Srinagar, Santa Marta, Anapa, Zhangjiajie, Bariloche, Iguazu, Mar del Plata, Madeira,
  Gran Canaria, Lanzarote, and Miyazaki, Nagasaki, Wakayama of the trial.
- **Jeju needs a nearby number too, so the list has two columns, faraway and nearby (blank = rule 1).** Korea makes 1,400 faraway trips a day in all, since Seoul - Jeju is 454 km and mostly counts as nearby. Nearby 5M: 12.0M visitors a year (real 11.9M), other places lose 1.4%. Seoul - Jeju
  still only 12,600 a day (about 46,000 by air): the trips come from the nearer south coast. Only Jeju has a nearby number now.
- Holes: no hotels for Brazil outside the southeast, Syria, Jordan, Lebanon (rule 1 gives them nothing; the big Brazilian beach places come from the list, so a download may not be needed).
- Where a place's extra lands inside it (hotel points), the landings and the check.
