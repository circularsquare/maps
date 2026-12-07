# T-5565 design: long-distance buses, city buses, articulated buses

Round 2 (12-06): her test line, her pick of (b), Fable's review (artifacts/trainworld/claude-reviews/
t5565-fable-review.md). Design only. Arithmetic mirrors `bus::Pace` (scratchpad `bus-design/model.py`,
`model2.py`); shares assume 20-25 perceived min of walks and the car's fuel, tolls and parking, two aboard.
Dropped: the default fare change (per-line fares exist, T-3567); Auto stops on long routes (now T-5570).

## 1. How a bus is timed now (`sim/src/track/streets.rs`, `bus.rs` `Pace`)

- Moving speed 85% of the car's, never under 25 km/h (BRT 35). Car's local streets 44 km/h in open country
  falling to 16.5 where dense; main roads 88 falling the same way; open highway 110.
- Trunk road or motorway (one mark, `K_TRUNK`): capped at 1.4x the line's street speed (her 11-21, "25 35 35
  49"): 35 in a dense centre, 52 in open country. Each stop 28 s; BRT station 18 s.
- **Auto**: the whole road timed as local streets, a stop every 400 m: that is where the 52 shows.
- **Spaced or manual stops**: each hop timed like a car trip: 2 km of local streets at each end, then up to 8 km
  of main roads, the middle at open highway, 93.5 for any bus, whatever the road or the density, plus 28 s.
- Demand: minutes aboard count 1.1, a wait at least 2 min; fare x0.8 above the base (BRT x1.0).

## 2. Her test line (BRT, manual stops, NYC - Philadelphia)

Modelled with stops at Manhattan, Newport, Jersey City, Iselin, New Brunswick, Trenton, Philadelphia: 139 min
running one way against her game's about 145, so the model tracks it.

- **Why 74 km/h when the cap says 52**: the 52 (49 for BRT in town) binds Auto lines and a hop's 2 km street ends
  only. A long hop's middle runs 93.5 and its main-road parts 61-75, so New Brunswick - Trenton (45 km) averages
  73 km/h. Plain bus and BRT differ only in the floor (25 vs 35) in town; the 93.5 middle is the same for both.
- **Why long trips are under 1% while commutes get 12% and outings 33%**: two different choice rules.
  Commutes and outings between zones split by the cost ratio (1/(1+q³)): a bus at 1.5x the car's cost keeps 23%.
  Long trips (visits, business, leisure, 25 km and more) use a logit on the minutes gap at 0.10 x sqrt(60 / car
  minutes): at 160 car minutes each 16 min worse divides the odds by e. Long trips also weigh the car's money at
  0.4 and split it over two people, so Manhattan parking hardly counts, where a commuter pays it alone at full
  weight. Her line: car 160 perceived min, bus 240 (139 x 1.1 + 15 wait + 25 walks + $26.50 fare = 46): 0.8%.
- **What moves long trips**: closing that 80 min gap. Each 20 min off roughly triples them: 20 min off (a line fare
  $11 lower, multiple about 0.6) 5.5%; 40 off 17%.

## 3. Option (b): motorway speed rises as the place empties

Rule: on a trunk road or motorway a bus runs at least **93.5 x openness** km/h, never under today's. Openness is
the fraction the car's main roads already use: (car street speed - 16.5) / (44 - 16.5), 0 in a dense centre and 1
in open country. Top 93.5 is the bus's existing open-highway figure, so no new number and no jump at a line players
can't see. New Jersey (car streets 38) 73 km/h; open country 93.5; Manhattan stays 35 (49 BRT).
Town buses on ordinary streets don't change. Changed: Auto lines on motorways (open country 25.9 to 35 km/h door to
door) and spaced or manual hops' motorway ends.

Her line, hop by hop (km/h): Manhattan - Newport 43 / 43; Newport - Jersey City 44 / 44; Jersey City - Iselin
60 / 67; Iselin - New Brunswick 56 / 70; New Brunswick - Trenton 73 / 82; Trenton - Philadelphia 69 / 72.
One way 139 to 127 min; long trips 0.8% to 1.7%.

Two mid-size towns (2 km centre, 4 km edge, open motorway between), coach hourly, default fares. Share of long
trips: now / (b) / 100 km/h flat (round 1's A) / a 100 km/h train:

| Apart | Stops | now | (b) | 100 flat | train |
|---|---|---|---|---|---|
| 50 km | ends | 51 min 1.9% | 49 min 2.3% | 48 min 2.6% | 36 min 7.8% |
| 50 km | 1 between | 56 min 1.1% | 49 min 2.2% | 48 min 2.5% | 7.8% |
| 100 km | ends | 90 min 2.6% | 87 min 3.0% | 84 min 4.0% | 72 min 8.7% |
| 100 km | 1 between | 95 min 1.7% | 88 min 2.9% | 84 min 3.8% | 8.7% |
| 150 km | ends | 128 min 2.7% | 126 min 3.2% | 120 min 4.6% | 108 min 8.6% |
| 150 km | 1 between | 133 min 2.0% | 126 min 3.1% | 120 min 4.5% | 8.6% |

**Upper bound**: the coach's top stays 93.5, under the open-highway middle a hop already has, so it never beats a
100 km/h train on time; at default fares it gets about a third of the train's share. Kept by the rule itself, no
extra cap. (Fable's open-motorway pair, where A at 100 beat the train, came from a flat 100 and lower fares.)

Honest read: speed alone moves long trips a little, about 1 point; mid-town stops stop costing much (1 between ~=
ends only). The bigger mover is a line's own fare. Commutes and outings across zone lines move more than long
trips, since they split by cost ratio. Done when: buses on ordinary town streets time the same to the second; her
line one way about 127 min in game; a 100 km coach between two mid-size towns about 3% of long trips, under a
100 km/h train's on the same pair.

## 4. Articulated buses

Asks (board g124, 4 reports; g139, 5): bus sizes 9-25 m, double-deckers, articulated or triple-articulated BRT
buses since rush-hour BRT fills. Proposal: a second size per line on the bus panel, as ferry boat sizes (T-3892):
**Articulated, 18 m: half a train car, 80 rated, 120 crush, 22 seats; US$0.9M; US$8 a bus-km**; same speed and
stops; any bus line, BRT included; a fleet of its own, spares shared. A BRT lane's 100 buses an hour then carry
8,000 an hour rated. No double-decker (same riders, a look only).
Build (2-3 h, Fable's list): a bus size on `BusRoute`, saved in a trailing block; crush by size in `service.rs`;
demand's `network::bus_line` takes a flag instead of spotting a bus by its crush, across the worker snapshot and
the line hash; a fleet slot in `FLEETS`; the four money estimators (`pointsRules.ts`, `profitEstimate.ts`,
`stretchMoney.ts`, `today.ts`); `BUS_CARS` in `rendererShaders.ts` and `clockDemand.ts`; `train_len`; `VEHICLE`
in `edits.rs`; a size change counts as a change of shape (T-3892's `sameBus`); tests and `frontier.rs`.

**Term**: "articulated". It is the standard English term (UK "bendy bus" is slang); "tandem bus" is rare in
English. Japanese is 連節バス (rensetsu basu, "linked bus"), German Gelenkbus, French bus articulé, Spanish
autobús articulado, Italian autosnodato, Polish autobus przegubowy, Korean 굴절버스: all "jointed", none "tandem".

## 5. Player text (drafts)

- Bus panel row "Bus", options "Standard" / "Articulated", hover "{riders} riders". Money tab, under "A bus costs
  {price}...": "An articulated bus costs {price}. Running costs {rule}."
- Changelog: "Buses run faster on motorways and trunk roads the further they get from town, up to 93 km/h." "Bus
  lines can run articulated buses: 80 riders each, US$0.9M a bus."

## Open questions for her

- (b) as written: motorway speed 93.5 x openness, top 93.5? It moves long trips about 1 point; her line 0.8% to 1.7%.
- Busways out of town: keep 60 (her 11-21), or 93.5 x openness like a motorway?
- "Articulated", 80 riders (120 at crush), US$0.9M, US$8 a bus-km, any bus line?
