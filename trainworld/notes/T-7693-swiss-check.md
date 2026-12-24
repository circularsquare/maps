# Two rules against real Swiss figures (2026-12-24)

Read-only check for T-7693. No rule, setting or data changed, no game run. Estimates are marked "est.".
Scripts, logs and downloads: `artifacts/trainworld/scratch/swiss-check/`.

## Answers

1. **Outings across a zone line: the rail share left after T-4721 is sensible.** About 9% of all cross-line outings in
   the five zones of the Lausanne save go by rail (est.), against about 8% (est., plausible 5-12%) for Swiss trips other
   than commutes at the same mix of distances. Before T-4721 it was about 20%, clearly too high. The step at the line is gone.
2. **Commute reach: 10 km holds.** The Swiss commune matrix fits 9 to 14 km depending on how it is read, most readings
   10 to 12. Commuters between our own zones ask for 9 to 10. One source, the survey's road lengths, asks for more (15-18).

## 1. Outings across a zone line

### What the saves say (weekday, rail trips across lines)

| | 0.4 | 0.5.1 |
|---|---|---|
| Outings by rail, airports taken out (est.: split by boardings) | 36,700 | 17,700 |
| All cross-line outings of the five zones (gee, vux, vai, huv, ain), all ways, from the packs | 183,700 | 201,300 |
| **Rail share of them (est.)** | **20%** | **9%** |

The bottom row counts everyone in the five zones, also people far from any station the player built.

### Real rail share by distance

Rail / (rail + car), counting trips. Straight km = road km / 1.3; a tour's one-way length = half the tour.

| One way, straight km | Real, tours, all purposes, 2021 | Real, commutes, 2022 | Real, other than commutes (est.) |
|---|---|---|---|
| 4-6 | 5% | 16% (road 5-10 km) | 3-4% |
| 6-10 | 9% | 25% (road 10-20 km) | about 6-8% |
| 10-19 | 17% | 36% (road 20-50 km) | about 10-17% |
| over 19 | 24% | 58% (road over 50 km) | about 18% |

By purpose, rail / (rail + car), 2021: shopping and errands (doctors included) 5% of stages and 12% of km; leisure (visits
included) 11% and 17%; work 17% and 23%; education 42% and 53%. Lake Geneva region (Vaud, Valais, Geneva): shopping
4% and 12%, leisure 7% and 14%. Trip counts and km differ this much because rail trips are long.
2015, before Covid: shopping 15% of km, against 12% in 2021; the 2021 figures may be about a fifth low.

At the cross-line mix of distances, real tours of all purposes come to 12% rail; without commutes about 8% (est.).

### The same pair on each side of the line

A stand-in direct train, run through the game's own mode choice, Swiss zones, school left out. Rail / (rail + car).
Each cell: S-Bahn within walking distance (every 15 min) / regional train reached by car or bus (every 30 min).

| Straight km | 0.4, across | 0.5.1, across | inside one zone |
|---|---|---|---|
| 0-5 | 24% / 8% | 7% / 1% | 7% / 1% |
| 5-10 | 24% / 9% | 9% / 2% | 10% / 3% |
| 10-20 | 25% / 13% | 19% / 9% | 20% / 10% |
| 20-40 | 25% / 16% | 20% / 13% | 21% / 14% |

- **The step at the line.** Before: rail 2.5 to 3.5 times as high across the line under 10 km, about 1.25 times at 10-40 km.
  Now: 0.1 to 1.3 points lower across than inside, because across uses a road factor of 1.25 (inside 1.3) and no home
  parking. Too small to matter.
- **Saved figures inside zones** did not move between versions. Geneva and Vaud, all purposes, 0.5.1: 7.2% at 5-10 km,
  6.7% at 10-20, 8.3% at 20-40. Real tours are higher over 10 km, but this depends on what the player built.
- **One real border.** Vaud-Geneva canton line, all purposes: public transport 36% of motorised crossings in 2019 and 24%
  in 2021 (Covid). Commuters and long trips are in it and not every road was counted, so it is an upper bound. No split by purpose.

### How good the comparison is

Fair, not strong. The total share rests on two estimates (airports taken out by boardings; real non-commute share by
distance). The real figures cover all Swiss people, near a line or not; so does the 9%, but on a player's network.
The stand-in train is an average service, not the save's.

**Missing from the saved figures:** cross-line outings by all ways near the network; their distance bands; their rail
trips by distance; airports split from outings. With those the check could be done directly.

**What would change the answer:** a save printing the above with under 4% or over 15% rail; or the survey's own records
by purpose and distance putting the non-commute share at 10-26 road km under 5% or over 20%.

## 2. Commute reach

### The board's numbers

- 0.202 is the share of **all trips, every purpose**, of 10 km or more straight line (`tools/fitboard`). It is not a share of commutes.
- Its range 0.22-0.28 is the lowest and highest of five national surveys: DE MiD 2017 0.219, GB NTS 2019 0.223, IT Audimob
  2019 0.232, NL ODiN 2019 0.260, FR EMP 2019 0.281, road km divided by 1.3. Set in T-6425. No Swiss figure in it.
- Trips a person, 2.724, sits in the same five surveys' 1.93-3.13. Swiss survey: about 2.7-2.8 in 2021 (est. from the
  leisure share), 3.4 in 2015, ages 6 and up.
- Between zones, 1.9-11.1 per 100 residents: censuses of IT, FR, GB, DE and NL. Switzerland's own figure is below.

### Game beside real

| Commuters inside Switzerland | Game now | Commune matrix 2020 | Matrix, own commune set to the survey's 29% |
|---|---|---|---|
| Between our ten zones, per 100 residents | 5.8 | 5.0 | 5.6 |
| Mean, straight km | 8.45 | 8.8 | 9.6 |
| Over 10 km straight | 28% | 27% | 30% |
| Over 20 km straight | 11% | 12% | 13% |

Matrix distances inside a pair of communes are the model's (est.). The matrix has 37% working in their own commune,
the survey 29%: the matrix counts people working at home and registers some at the wrong address, so the truth is likely between.
Per 100 is taken at the game's number of commuters.

### What reach fits

d^-1 exp(-d/R) on 2 km squares of the ten Swiss packs, homes and jobs by commune set to the matrix's, compared commune to
commune. Range: 5-95% when cantons are redrawn at random.

| Reading | Best reach, km | Range |
|---|---|---|
| Commuters between our ten zones, matrix as published / own commune at 29% | 8.7 / 10.4 | |
| All pairs up to 50 km, own commune included | 10.0 | 9.3-10.7 |
| All pairs, any distance | 11.9 | 10.9-12.8 |
| Other communes, up to 50 km | 12.1 | 11.2-12.8 |
| Other communes, any distance | 14.2 | 13.1-15.3 |
| Survey mean 13.7 road km (2022) at 1.3 | about 15 (est.) | |
| Survey 45% over 10 road km (2022) at 1.3 | about 18 (est.) | |

- The misfit is nearly flat from 10 to 14 (0.347, 0.341, 0.347), so 10 and 12 can hardly be told apart.
- Going to 12 would lengthen commutes by about 12% and raise commuters between zones by about 13%, to about 6.5 per 100,
  away from the real 5.0-5.6.
- The survey's road lengths look long beside the matrix. They agree only if roads are 1.4 to 1.7 times the straight
  line, or if the matrix misses long commutes. The survey leaves out people working at home. Lakes and valleys make a
  factor over 1.3 plausible; I found no Swiss measurement.
- By canton, homes in Vaud, Valais and Ticino fit about 17, Geneva 29, Basel-Stadt 23, Zurich 13, most others 8-12.
  One national reach will give the Lausanne area commutes that are somewhat short.
- Commutes over 50 km (3.3% in the survey) and cross-border workers are not judged here.

**What would change the answer:** a measured Swiss road factor near 1.3 with the survey's lengths standing would argue
for 12 to 14. So would a matrix limited to people with a fixed workplace away from home.

## Sources and what each counts

- **Mikrozensus Mobilitaet und Verkehr 2021** (BFS/ARE, 55,018 people aged 6+, all days, inside Switzerland). A trip (Weg) has
  one purpose and ends at the destination or when the purpose changes; a stage (Etappe) is one vehicle or walk within
  it; a tour (Ausgang) runs from home to home. Distances come from routes. Assets 24165261, 24267707, 24025441. Tour
  shares read off the bars of G 3.3.1.2. 2015 edition: BFS/ARE 2017.
- **Structural survey, commuters** (BFS, 15+, fixed workplace away from home, one way, main mode, road length on
  swisstopo's network). Assets 31525916 (2022), 36351624 (lengths by year), 36409865 (method). Mean road km: 13.6 in 2021,
  13.7 in 2022, 14.0 in 2024.
- **Commune commuter matrix 2020** (BFS, registers, all employed). Asset 27885394, `dam-api.bfs.admin.ch`. Of 4.28M, 3.99M
  live and work in Switzerland.
- **Grand Geneve, Monitoring multimodal transfrontalier, April 2023**, page 47:
  https://www.grand-geneve.org/wp-content/uploads/Rapport-synthese-monitoring-multimodal-transfrontalier_2023.pdf

## Not found

- Rail share by purpose **and** distance, for any canton or for Switzerland. The survey's records would give it (on request from BFS).
- Geneva's own 2015 and 2021 survey reports: statistique.ge.ch (an-cs-2023-71.pdf, an-cs-2019-59.pdf) and www.ge.ch
  (document/14727, 22897) timed out.
- ckan.opendata.swiss refused the script (403, 27885391@bundesamt-fur-statistik-bfs); the matrix came from BFS's own site.
