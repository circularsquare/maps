# T-8341: why Saturdays earn so much, and what real trains do (2026-12-29)

Research only: code read, no game run, nothing built. Anita, 12-29: "fit it before deciding on a number. but i think lowering
slightly would prob be reasonable." City networks stay as they are (her London picture: "kinda as expected").

## 1. What a Saturday's fares are made of

Only a weekday is solved. A Saturday's riders are the weekday's, each purpose times its rate (`demandSums.ts` `dayResult`,
`days.rs` `load_factor`); fares follow the riders.

- **Local trips**: work 0.37, school 0.11, errands 1.39, outings 1.54. Together about 0.6 to 0.8 of a weekday.
- **Long trips**: 1.69 (Sunday 1.48), times 1 + 0.5 x (touristiness of both ends) (M51). For Tokyo - Osaka that lift is about 1.24,
  worked back from `T-7600-pairs.md` (112.4 with it, 102.7 without, on the average day). So its **Saturday is about 2.10 weekdays
  and its Sunday 1.84**.
- **Capacity doesn't limit it**: weekend riders keep the weekday's choices and full trains lose none (M48).
- **October 7 is an ordinary Saturday.** Japan's only superholidays in `holidays.json` are Golden Week and Obon. October 9 runs
  as a Sunday.

**Is anything counted twice?**

- **The level: no.** Real yearly counts over 365 are held against the game's average day, never its weekday (`border_fit.py`,
  `longtrip_fit.py`, `survey_targets.py`; 5.51 faraway trips per 1,000 on a weekday is 6.43 on the average day, x1.167).
- **The weekend's shape: yes, a little, and on purpose** (DECISIONS, T-5958). NHTS's 1.69 already holds every trip to a touristy
  place. The lift goes on top and nothing is taken off other pairs, so weekends run over the source: about 24% on Tokyo - Osaka.
- **The real fault is the source.** 1.69 is for all ways of travelling, and most of those are car trips (below).

## 2. What the US survey says when split (NHTS 2017, the file on disk, trips over 50 miles, against the Monday to Friday mean)

| | Trips in sample | Friday | Saturday | Sunday |
|---|---:|---:|---:|---:|
| All (the game's figure) | 25,461 | 1.31 | 1.69 | 1.48 |
| Car | 22,305 | 1.32 | 1.83 | 1.59 |
| Plane | 1,780 | 1.38 | 0.94 | 1.15 |
| All, over 200 miles | 4,398 | 1.39 | 0.99 | 1.50 |
| Work-related, not the commute | 1,426 | 1.12 | 0.45 | 0.72 |
| Train | 301 | 1.46 | 0.92 | 0.16 |

The train row has 25 Saturday and 14 Sunday trips: too few to use. Counting a trip on the day it starts is right. The problem is the
cars: 88% of the sample. The samples are not weighted here, the rates are.

## 3. Real long distance trains

| Country | What is measured | Weekend against weekday | Source |
|---|---|---|---|
| Japan, 2015 | Trips by rail between prefectures, no commuting, one Wednesday and one Sunday | Sunday **1.08** (906k / 838k). Cars 2.01, all ways 1.75 | MLIT 6th trunk survey, pamphlet ([release](https://www.mlit.go.jp/report/press/sogo23_hh_000108.html)) |
| Japan, 2005 | The same, 4th survey | Sunday **1.01** (747k / 736k). Cars 1.97 | [MLIT](https://www.mlit.go.jp/seisakutokatsu/jyunryuudou/report_ja/h17_report08.pdf) |
| Japan, 5th survey | Passengers carried on the survey days | Day off **1.25** (817k / 653k) | the 2015 pamphlet, table 1 |
| Korea, 2020-25 | KTX passengers, weekend against Monday to Thursday | 1.33, later 1.46. Against Monday to Friday about **1.25 to 1.35** (my sum, if their weekend starts on Friday; the paper doesn't say) | [MDPI](https://www.mdpi.com/2071-1050/18/23/12416) |
| Korea, 2024 | KTX seats a day, not passengers | 1.16 (220,740 / 190,330) | [Dailian](https://www.dailian.co.kr/news/view/1690810/) |
| Taiwan, 2025 | High speed trains a day, not passengers | 1.23 (182 / 148) | [THSRC](https://en.thsrc.com.tw/Corp/ab8a023d-6f3c-41a2-aff8-ce06f37aa8d3/assets/001a857b-1026-457b-bced-9ea04eb17128.pdf) |
| Spain, 17-19 Sept 2021 | Renfe AVE, Avlo and long distance, one weekend | Friday 83,687, **Saturday 51,398**, Sunday 78,522. No weekday given | [Burgosnoticias](https://burgosnoticias.com/noticia/renfe-marca-un-record-de-viajeros-durante-el-fin-de-semana-36028) |
| US, FY2024 | Amtrak Northeast Corridor | about **0.55** (my sum: 44,000 a weekday, 14.03M a year; the two may count different trains) | [NEC Commission](https://nec-commission.com/?p=721), [Amtrak](https://media.amtrak.com/wp-content/uploads/2025/11/FY25-Year-End-Ridership-Fact-Sheet.pdf) |

- **Not found**: France, Germany (the government answered it has no figures by weekday, Drucksache 19/15246), Eurostar, China, and
  JR Central's passengers by kind of day (it publishes percent of 2018 only). No revenue by day of the week anywhere.
- **What it adds up to**: a weekend day carries 0.55 to 1.35 of a weekday's long rail trips, about 1.0 to 1.25 in Japan. Nothing comes
  near 1.69 or 1.50. Where the days are apart (Spain, US planes), Saturday is under Sunday; the game has it the other way round.
- **Weak spots**: few countries, one-day counts, and Japan compares with a Wednesday, which is quieter than a Friday.
- The game has no Friday of its own. Real Fridays are among the busiest days, so some of the "weekend" belongs there. Left out here.

## 4. What players said

Nothing on Saturday or weekend income in `player-sweep*.md`, `feedback-triage*.md` or the 12-22 Discord triage; one 11-18 note asks for
weekends to make big places crowded. The remarks Anita means aren't in our notes. Raw Discord messages were not searched.

## 5. Proposal

Real figures already hold the trips to touristy places, so the game's rate **times its lift** should land on them.

- **Fit (recommended): Saturday 1.00, Sunday 1.10**, the lift kept. With it: 1.0 to 1.24 on Saturday, 1.1 to 1.36 on Sunday.
- **Slight step: Saturday 1.50, Sunday 1.35** (about today's proportion). With the lift Tokyo - Osaka is still 1.86 and 1.67.
- **Keep the average day**: weekday long trips rise 15.1% with the fit, 4.1% with the slight step (1.1671 over the new average).
- **Splitting business from leisure**: not worth it. It needs a business share per country and gives a player the same thing.

Fares, today's weekday = 100, weekday long trips raised as above:

| Network | Rates | Weekday | Saturday | Sunday | Average day |
|---|---|---:|---:|---:|---:|
| Japan-like | today, 1.69 / 1.48 | 100 | 100 | 84 | 97.8 |
| | 1.50 / 1.48 | 101 | 95 | 86 | 97.7 |
| | slight, 1.50 / 1.35 | 101 | 96 | 82 | 97.6 |
| | fit, 1.00 / 1.10 | 104 | 83 | 78 | 97.1 |
| London-like | today | 100 | 79 | 68 | 92.4 |
| | slight | 100 | 79 | 67 | 92.3 |
| | fit | 101 | 77 | 67 | 92.3 |

**These are estimates.** Fares aren't kept by purpose, so long trips' share is worked back. Japan-like: 26% of weekday fares, the share that
makes Saturday level with a weekday as in her picture, if local fares are 0.62 / 0.50 of a weekday (New York's mix of rail trips with
errands and outings halved, leaning to commutes) and the lift is 1.24. London-like: her picture's bars (Saturday 0.79, Sunday 0.675)
with 3% assumed. A network with more long trips moves further.

## 6. What it touches

- **Code**: `purpose.rs` `LONGER_ROW.day_rate`, then `purposeTable.ts` written again by its test. The weekday rise is one constant on the
  market's trips in the sim, so no world data is rebuilt; `longtrip_fit.py` and `border_fit.py` must read it too, or the next fit undoes it.
- **`RUSH_LONGER`** (2.0 of a weekday) goes to 1.74 to keep holiday rush days as busy as now. Days away use Sunday's rate, so they
  fall from 1.48 to 1.27 of today's weekday.
- **Docs**: demand-rules M45, M51, M52 and "Day rates by purpose"; DECISIONS; wiki `between-cities` ("The weekend has more of them than a
  weekday") and `weekends-and-holidays`. A changelog item. `checks/t1148-market-rule.mjs` reads the rates.
- **Lies to write down**: car and plane long trips on weekends come out too low, since the rate is the trains'; no busy Friday.
- **Measure before landing**: weekday, Saturday, Sunday and average fares on a Japan save, a London save and the typical and big saves;
  weekday crowding on long lines (15% more long riders); points, which count weekdays only and so rise a little.
- **Old saves shift at once**: a Japan-like one earns about 17% less on Saturdays, 7 to 8% less on Sundays, 4% more on weekdays, under 1%
  less over a week. City saves move by 2% or less. The small loss is the lift shrinking with the weekends (17.4% would cancel it
  on Tokyo - Osaka).

Scripts (session scratch, not kept): the NHTS split and the fares table above.
