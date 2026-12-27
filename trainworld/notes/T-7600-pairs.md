# T-7600: ten city pairs, live, new and real (12-26)

Thousands of trips on the average day, both ways, every way of travelling, nearby and faraway kinds together, before the player's network. The average day is a weekday times
the game's own factor for the pair (1.22 to 1.44, from `longtrip_fit.py`), because every real count is a year divided by 365. **Never hold a weekday figure against a real one**:
the rows report's figures are weekday and faraway only, which hides 40 thousand nearby trips on Tokyo - Osaka.

| Pair | Live | Steps 1 and 2 | With holiday places (step 3's rows) | Real | New / real | Real figure from |
|---|---|---|---|---|---|---|
| Beijing - Shanghai | 36.9 | 15.3 | 16.2 | 23.6 by air alone; about 50 with trains | 0.7 of air, 0.3 of all | air: Hangban Guanjia via 36Kr, 2024; trains: our estimate from three methods |
| Shanghai - Guangzhou | 36.2 | 12.5 | 12.5 | about 27 (20-33) | 0.5 | estimate: airline seats 2024, trains guessed |
| Shanghai - Wuhan | 27.0 | 11.6 | 11.6 | about 21 (13-32) | 0.6 | a guess from the trains' usual share, no count found |
| Hanoi - Ho Chi Minh City | 59.0 | 18.1 | 15.3 | 24.4 by air alone | 0.6 | IATA, 8.9M passengers in 2025 (press) |
| Madrid - Barcelona | 48.4 | 27.7 | 25.9 | 38.3; 30.7 without cars | 0.7 | CNMC 2025, cars modelled |
| Tokyo - Osaka | 229.0 | 132.2 | 122.3 | 138.5 | 0.9 | MLIT trunk survey, fiscal 2015 |
| New York - Chicago | 67.2 | 31.9 | 25.4 | 27.3 | 0.9 | US NextGen survey, 2022 |
| New York - Los Angeles | 81.9 | 18.3 | 14.5 | 13.8 | 1.05 | US NextGen survey, 2022 |
| San Francisco - Los Angeles | 43.9 | 54.9 | 46.4 | 40.9 | 1.1 | US NextGen survey, 2022 |
| Moscow - St Petersburg | 94.4 | 59.6 | 56.6 | 38.2 by train and air | under 1.5: cars and buses not counted | RZD 2024, Rosaviatsia 2025 |

- **Seven of the ten end below real**: Beijing - Shanghai, Shanghai - Guangzhou, Shanghai - Wuhan, Hanoi - Ho Chi Minh City, Madrid - Barcelona, Tokyo - Osaka, New York - Chicago.
  The last two are within about 12%. Live, only San Francisco - Los Angeles was near real; Beijing - Shanghai was the one under it, the other eight 1.3 to 5.9 times over.
- **All ten are where the plan put them**, but the plan judged Hanoi - Ho Chi Minh City against a 2008 count (10.1) and called it about real. Airlines alone carry 24.4 now, so it is below.
  `survey_targets.json` still holds the 2008 row (`vn-vitranss2-hanoi-ho-chi-minh-city`), which should get the 2025 air figure beside it. OAG has 11.08M seats in 2025; the two fit (80% full).
- **Why China and Vietnam fall short**: the rule gives a country its total by how rich it is and how far apart its people live, and shares trips by size, density and distance. China's total is over real
  (2.5 faraway trips a year against 1.9), but its biggest pairs get too small a share. Raising a pair alone, or a country's number, is what the model was chosen to avoid (`T-7600-model.md`).
- **The holiday column is step 3's real rows** (`rows/3-holidays`, 12-26), before the list's sizes are solved again. The trial it came from first is the same on all ten pairs, and no place's `ta`, `fh` or `hh` is 0.1% off it (`s3/ten/real3.py`).
  Holiday places take from other pairs in the same country: New York - Chicago and New York - Los Angeles lose about 20%, San Francisco - Los Angeles and Hanoi - Ho Chi Minh City 15%.
- Script: `artifacts/trainworld/scratch/t7600/s3/ten/ten.py`; live's `longtrip_fit.py --check` log is `s3/h3/longtrip0.log`, the new one `rows/work/longtrip2.log`.

## The holiday places' changelog line, against the live game

Trips a weekday from the same country, 300 km and up, into the 51 listed places with a figure for visitors from their own country, both kinds, on the same trial: 40 go up, 453 to 551 thousand in all.
"holiday places like Orlando, Okinawa and Hawaii get more visitors from the rest of their country" is **true**: Orlando 20.8 to 33.1, Okinawa 5.6 to 9.3, Hawaii 4.9 to 7.3 (Honolulu alone 4.3 to 4.2).
**Eleven go down or stay level against the live game**, because it sends them more ordinary long trips today: Cancun 11.9 to 6.4, Cartagena 10.7 to 6.0, Maceio 6.9 to 4.2, Natal 7.5 to 5.2, Sapporo 21.5 to 15.6,
Puerto Vallarta 5.6 to 4.4, Los Cabos 5.9 to 4.9, Miami 68.4 to 60.1, Florianopolis 7.5 to 6.7, Honolulu, Antalya (Tampa flat). Cancun, Puerto Vallarta and Los Cabos get most of theirs from abroad, which is the other half of the switch.
Scripts: `s3/ten/hol2.py`, `hol3.py`.

## Could a general change lift the short pairs? (12-26, for Anita's choice)

Tested on 1,622 pairs (`s3/ten/lift.py`, `lift2.py`): every place keeps its number of faraway trips, only where they go changes, so country totals stay. Holiday extras are left alone. New / real:

| | As planned | A: richer places also draw more (income^0.7, the number that already makes trips) | B: A, and density^1.0 instead of 0.75 |
|---|---|---|---|
| Beijing - Shanghai (50) | 0.32 | 0.48 | 0.62 |
| Shanghai - Guangzhou (27) | 0.46 | 0.68 | 0.90 |
| Shanghai - Wuhan (21) | 0.55 | 0.71 | 0.89 |
| Hanoi - Ho Chi Minh City (24.4) | 0.63 | 0.68 | 0.79 |
| Madrid - Barcelona (38.3) | 0.68 | 0.71 | 0.78 |
| Tokyo - Osaka (138.5) | 0.88 | 0.90 | 0.95 |
| New York - Chicago (27.3) | 0.93 | 1.02 | 1.24 |
| New York - Los Angeles (13.8) | 1.05 | 1.14 | 1.50 |
| San Francisco - Los Angeles (40.9) | 1.14 | 1.32 | 1.43 |
| Moscow - St Petersburg (38.2, train and air) | 1.48 | 1.66 | 1.94 |
| Typical miss, US 985 pairs / Japan 67 / 15 others | 2.50 / 1.49 / 1.56 | 2.50 / 1.49 / 1.56 | 2.55 / 1.50 / 1.58 |

- **A helps China and little else.** The US and Japan counts neither ask for it nor speak against it, so it would rest on one sourced Chinese pair and two estimates.
- **What A takes away**: Fortaleza, Recife and Salvador draw about 30% fewer faraway trips (poorer cities that people really go to on holiday, none of them on the holiday list), Seville 16%, Saratov 24%.
  Half of China's people live in places that would draw under 0.8 of what the plan gives them, 30% in Brazil, 28% in Vietnam.
- **B gets nearest on the short pairs** and overshoots New York - Los Angeles by half, San Francisco - Los Angeles by 43%.
- Also tried: a flatter fall with distance (1.0, 0.7) moves China by 0.02 to 0.04 and puts New York - Los Angeles at 1.6 to 2.0; bigger places drawing more than their size, about the same as density alone.
  Nothing general lifts Madrid - Barcelona or Hanoi - Ho Chi Minh City past 0.85 without putting the US far over.
- **Her newer word, 12-26 evening, to this session: "yeah i think we can just do A."** Then, the same evening: "oh wait oops. i didnt realize that A was not as planned. uh. kinda silly but could we just do it for china? i dont really want it to affect other places". **So A goes into 0.6 for China only**; every other pair stays "as planned". Building plan: `T-7600-draws.md`.
- Before that: accepted as planned for 0.6 (Anita to orchestrator 15, 12-26 ~19:20, passed on by it: "city pairs look fine, and as expected from what i was seeing earlier"). Asked again only if step 3's real rows put a pair clearly further from real than the trial.
- Recommended before that: as planned for 0.6. Cost of A or B: about step 2's size for a builder (45 minutes), domestic only through its own factor or shared with trips abroad (`ta`), then the holiday list's sizes. Cheapest decided before
  step 3's rows run; after that the rows and sizes are done twice.
- **Some of China's air count is people changing planes**: a fifth of its domestic air passengers (140M; China's paper to ICAO, ATConf/7 WP/26, 2026) and 15.7% of Pudong's (2024, city transport report via The Paper). No figure for a single route. At a fifth, Beijing - Shanghai by air is about 19 and in all about 45, not 23.6 and 50;
  Shanghai - Guangzhou about 23, not 27. With A they are then at about 0.5 and 0.8. Trains hardly have it: their count is of tickets, end to end.
- The trial moves whole places at their centres; the real rule would sum over cells. Good enough to choose by, not final figures.
