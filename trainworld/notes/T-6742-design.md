# T-6742 design: long trips by purpose

Read-only design round, 12-16. Nothing in the game changed. Stage 0 replaced the purpose shares this note first gave from memory with survey rows (pipeline/survey_targets.json `by_purpose` and `purpose_shares`; notes/T-6742.md). Her names for the purposes are social, business, tourism and outings; this note's "visits" and "holidays" are social and tourism.

## Recommendation in short

Replace the ground and far parts with **four purposes on one formula**: visits, business, holidays and outings (shopping, days out, appointments). Each purpose has its own trips per person, its own draw at the destination and its own distance curve. All four run at every distance from the existing 25-50 km start and are added up, so there is no handover.

The formula has one new idea: **staying home competes with going somewhere**. That is what lets a purpose depend on what is nearby (T-6740, Yakutsk).

**Invariant:** a long trip belongs to a purpose, never to a distance range. A destination's draw for a purpose is a sum of things stored at that place (people, jobs, visitors), never a multiplier on the whole place. A country's trip counts and distances come out of where its people and resorts are, not from a per-country number.

T-6732 lands first, as she decided. Stage 1 is a read-only fit with its tests written down before the run; its result is a report, not a gate (her 12-16, notes/T-6742.md: no stop rule, the point is a more intuitive, gamelike model, not a better fit). Whether stage 2 builds it is her call on that report.

## 1. The simplest model

### The one formula

Trips a day from home place i to place j, for purpose p:

    people(i) x rate(p) x income(i)^power(p) x draw(p, j) x curve(p, km) x border(i, j)
    -----------------------------------------------------------------------------------
                              reach(p, i) + stay(p)

- **reach** is the sum of draw x curve x border over the whole world field. It is today's normaliser, made in the same offline pass.
- **stay** is one number per purpose: how much has to be within reach before people use half their trips.
- With stay at 0 a purpose is a fixed count per person, and where the trips go depends on the geography. This is her idea for visits: the same trips per person, reaching farther as a country's people spread out.
- With a large stay a purpose is "more nearby, more trips". This is her idea for shopping. An isolated town makes few such trips; they are not sent to far places or to villages with no zone.

### Why today's problems go away

- **The handover.** The two parts are distance ranges today, so they need a window (300-700 km), a crossfade, and the S-curve to smooth it. Purposes overlap at every distance and add. The window and its two numbers go.
- **Per-country multipliers.** Today a fixed number of far trips is shared between home and abroad. A small country with open borders loses domestic far trips to its neighbours. Europe's long multiplier of 3.9 against the world's 1.9 partly repairs that. With the stay-home term, more within reach means more trips, not the same trips spread thinner. Stage 1 tests whether one world set of numbers then fits the US, Japan and France without multipliers. I can't promise it will.
- **France's shape.** Part of the gap is the survey. The long-distance module's 100-300 km figure (0.0147) is half the all-trips module's (0.0317), as notes/T-6732-plan.md says. The real part is the multiplier problem above.
- **Yakutsk.** Today a resident's 25-300 km count is set by income alone and shared out over whatever is there. With the stay-home term on outings, Yakutsk makes few short long-trips. Its far trips (visits, business, holidays) stay about where they are, which is right: the game is at 0.84 of its flights today.
- **The pull.** Big cities draw business because the business draw counts dense places more. They do not draw visits, whose draw is people alone. No rank table.
- **Beach towns.** Resorts are visitors added to the holiday draw of the place they are in. Today the resort boost multiplies the whole place, which is why six countries need an exemption (New York would get 0.93 from its seaside towns). Added visitors need no exemption list.

### The options

| Option | What it is | Fixes | Leaves |
|---|---|---|---|
| (a) Today plus T-6732, baseline | two parts, S-curve handover, 5 multiplier pairs, resort multiplier | the corner at 700 km | the window, the multipliers and Europe's list, the exemption list, Yakutsk, Florida at a quarter of real |
| (b) Four purposes, **recommended** | visits, business, holidays, outings on the one formula | all five problems, if stage 1 passes | a purpose split fitted mainly on two countries |
| (c1) Baseline plus a stay-home number on the ground part | one number, one 2.3 h pass | Yakutsk only | everything else |
| (c2) Two purposes (near outings, far ties) | today without the crossfade | the handover | business against visits, resorts; T-6732's planning found two added power laws overfill past 300 km |
| (c3) Three purposes (business folded into visits) | draw is people plus jobs | most of it, 1 normaliser and about 4 numbers fewer | big cities' draw for business; weekday and weekend timing by purpose later |

**On the edge:** whether business earns its own purpose. It is about a sixth of long trips and no survey says where business trips end. Stage 1 fits both three and four purposes and keeps business apart only if Japan's big-city pairs (Tokyo - Osaka and the like, 199 MLIT rows) come out measurably better. If stage 1 fails altogether, (c1) is the cheap answer to Yakutsk alone.

**What it replaces:** the ground and far parts, the handover and S-curve, the per-country multipliers and the open-area list as a demand group, the resort multiplier and its exemption list, the far part's origin-density and destination-income terms, and Japan's "13 people per visitor".

**Kept because it earns its place:**
- the world field and the offline pass, so adding a zone moves only the trips that went there
- the 25-50 km start, which everyday outings' 40-80 km taper is tuned against
- the far part's density weight, now as the business draw
- the Japanese resort towns' published visitors
- closed borders

## 2. The four purposes

| | Visits (family, friends) | Business | Holidays (tourism) | Outings (shopping, days out, appointments) |
|---|---|---|---|---|
| Trips per person | the same everywhere; income power about 0.5 | by income, power about 1.0 | by income, power about 1.0-1.2 | by income, power 0.7 (today's), and by what is within reach |
| Stay-home weight | 0 to start (her idea) | 0 | 0 | large, fitted |
| Draw at the destination | people living there, no income factor | people times how densely they live (today's far-part weight, standing for jobs; the world field has no jobs) | visitors a day: attraction visits, resort towns, plus a small share of people for city breaks | people plus jobs (today's ground draw) |
| Distance curve (starting shape, fitted) | slow power, about km^-1.5 | slower, about km^-1 | nearly flat, about km^-0.7 (today's far curve) | halves about every 30-50 km, like everyday trips, so almost none past 300 km |
| Borders | the border's factor | the border's factor | the border's factor | the border's factor |
| Share of domestic trips past 100 km (stage 0 rows: US, France, Britain) | 31%, 39%, 26% | 9.5%, 10%, 14% | 23%, 41%, 38% | 36%, 11%, 11% (the US figure likely counts stops on the way as outings); Britain's other leisure, 10%, is social or tourism |

**The far purposes' stay-home weight.** It starts at 0. Stage 1 may give visits, business and holidays one shared small weight if Europe's level or Yakutsk's flights need it.

**Borders (T-6730).** One factor per border, the same for every purpose, fitted to GTMD, flights and Eurostat and scaled so trips abroad stay about as generous as today. T-6730 is independent of this design and can land before or after. Eurostat could later split a European border's factor by purpose. Not proposed.

**Visiting home: what stands for "where your family lives".** Population alone. I found no clean worldwide source of internal migration. The candidates below are from memory and need checking before anyone relies on them.

- **Meta's Social Connectedness Index.** Friendship links between pairs of regions, most countries, free. It has nothing for China, is thin in Russia and Iran, and its licence needs a look.
- **Census birthplace tables.** They exist per country (US, Japan, China, India). They are harmonised only as microdata behind a registration (IPUMS International).
- **WorldPop's migration flows.** They cover parts of Africa, Asia and Latin America only, and are themselves a gravity estimate.

Population with a slow curve already sends Yakutsk's visits to the rest of Russia, since almost nobody lives nearby. This matches her earlier call for long holidays ("no birthplace tables", docs/demand-market.md). The Meta index could check the visits curve in stage 1. It would never be game data.

**Holidays and T-3247 (goal D3).** A zone's visitors a day are the larger of two figures, so nothing counts twice:
- its attractions' visits (the 12,700 places already in the game)
- its resort towns' visitors: Japan's 79 at their published figures; the 319 listed resort places elsewhere at one fitted number of visitors per resident, set on the Japanese towns where both are known

Beaches missing from the attraction list join it once. The same entry then makes the beach a local attraction and a holiday destination.

**T-6740 answered.** Trip counts depend on what is nearby for outings (strongly), perhaps a little for the far purposes (the fit decides), and otherwise not.

## 3. Data

**What is stored today.** Every long-trip row in pipeline/survey_targets.json is "all purposes". Japan's are all but commuting and school. Every pair row is all purposes. No purpose split is in the file yet.

**Sources that have one** (stage 0 turns them into rows):

| Source | Gives | Fits |
|---|---|---|
| US NHTS 2017 microdata (on disk, already read by purpose for everyday rates) | legs by purpose at 50-100, 100-300, 300 km+; thin past 300 km for a one-day diary | the four rates and curves |
| Japan MLIT inter-regional survey FY2015 | work, tourism, private as shares, weekday and holiday; no split by distance band is published (stage 0) | the split only |
| France EMP 2019 voyages (open microdata) | professional, holiday, visits by distance band | check; Europe's level with no multiplier |
| Britain NTS, trips of 50 miles and more by purpose | shares | check |
| Germany INVERMO | purpose by 100 km class, read by eye | loose check |
| Eurostat overnight trips, 31 countries | holidays, visits, professional; no distances | income power per purpose |
| Turkey (64% of overnight trips are visits), India, Brazil tourism surveys | purpose shares in poorer countries | income power for visits against holidays |
| Japan's 79 resort towns' visitors; New York - Miami, New York - Orlando, Atlanta - Miami ticket counts | where holiday trips end | the holiday draw |
| Flights from isolated places (Yakutsk 2,440 a day, Norilsk, Anchorage, Reykjavik, Darwin, Perth) | nearly all of an isolated place's far trips | the stay-home weights |

- **Fitted:** four rates, four curve numbers, the outings stay-home weight, the share of people in the holiday draw, visitors per resident for listed resorts.
- **Set manually, from research/long-trips-by-income.md:** the four income powers (0.5, 1.0, 1.0-1.2, 0.7). These replace today's single 0.7 and take up that note's finding that far trips need a steeper power. Also the business density power (0.75, kept).
- **Almost no data:**
  - where business trips end
  - outings past 100 km (tiny survey samples)
  - any purpose split in poor countries beyond a share or two
  - purpose by city pair, anywhere. Pairs can only check totals.

## 4. Costs

- **Numbers.** Today after T-6732: about 31 and two country lists (Europe's 32 codes, the 6 exempt from resorts), not counting borders. New: about 19 and no country list (4 rates, 4 income powers, 4 curves, 2 stay-home weights, 1 density power, 2 for the holiday draw, the 2 ends of the start).
- **Normalisers.** 4 reach numbers per 6 km zone, from 2. The distances to the world field's cells are worked out once and shared, so the pass should take about 3-4 h on 4 cores against 2.3 h. This is an estimate, measured in stage 2. Zone files and market rows gain 2 numbers per zone and about 4 per place.
- **Work per pair in the game.** 4 curve values per pair, from 2, in the one place the rule is evaluated (`directed_by` in sim/src/demand/intercity/market.rs, and its TypeScript twin in app/src/game/marketRule.ts). **The four purposes are added up per pair before mode choice.** Routes, station pairs, the corridor table and memory then stay as they are. The first composition without the corridor file (about 3 s in a worker) could take up to twice as long. With the file, loading is unchanged.
- **Engines.** Still three copies of the rule (Rust, TypeScript held to Rust by checks/t1148, one Python helper), each shorter: one formula in a loop over four rows of a table.
- **City hover (goal D2).** Its trips to other cities, and under it four rows from the market rows, no pack open. Draft labels: "Visits", "Business", "Holidays", "Outings". Showing the split is optional and waits for her (stage 3).
- **Demand explorer (T-6741).** The histogram stacks by purpose. Rates and stay-home weights are instant dials (they act after the stored reach). Curves take 20-40 s, as today. Real rows that carry a purpose are judged against that purpose's bar.

## 5. How it lands

| Stage | What | Done when | Size |
|---|---|---|---|
| 0. Purpose rows | US, Japan, France and Britain rows by purpose and band into survey_targets.json, with cards; Eurostat, Turkey, India, Brazil shares | each of the four countries has shares at 100-300 and 300 km+ or says none exists; this note's from-memory shares are replaced | about 90 min of one agent |
| 1. Read-only fit, the gate | the purposes rule in Python only (pipeline/longtrip_fit.py and the Field), fitted with one world set of numbers, three and four purposes side by side | the go or no-go test below | about 240 min (the T-5960 evaluator took 230) |
| 2. The build | the rule replaced in Rust, TypeScript and Python; one market-only pass; docs, wiki, tests | stage 1's test holds on the pass's own output; TypeScript equals Rust; one perf_bench run on NYC shows calculating trips no more than 10% slower; NYC figure diff goes to her | about T-6732's build, plus 3-4 h of machine time |
| 3. Showing it (optional) | the split in the city hover and explorer; beaches into the attraction list (T-3247) | Capri, Brighton, Antalya and Atami draw holiday trips well over their people's share; her OK on the strings | small |
| 4. Timing by purpose (later, her call) | business on weekdays, holidays on weekends, the long-holiday lean on visits only | not in this task; a rule players reason about, so its own design | - |

**Stage 1's go or no-go test.** One world set of numbers, no per-country multipliers.

1. The US's and Japan's four band rows within 10%.
2. France's domestic 300 km+ within 15% of 0.0073, Britain's 100 km+ floor met, and the three European pairs summed at 0.8-1.25 of their counts.
3. New York - Miami and New York - Orlando at 0.6 or more of ticket counts (today 0.26 and 0.21), with Los Angeles - New York at most 1.5x (today 2.8x).
4. Yakutsk's far trips at 0.8-1.3 of its flights, and its 25-300 km trips per resident under a third of Russia's average.
5. Each purpose's share past 100 km inside the range its stage 0 rows give.
6. Nothing a player would find odd among the 100 biggest places' arrivals.

If test 1 or 2 needs a per-country number, purposes have not paid for themselves. Stop, keep T-6732, and consider (c1) for Yakutsk. Stages 0 and 1 change nothing in the game either way.

**Thrown away at stage 2:**
- the ground and far parts and the handover
- `domestic` and `domestic_by_country`
- pipeline/market_pull.json and market_pull.py (the resort list file stays)
- the far part's income-ratio and origin-density terms
- pipeline/longhaul_fit.py's old fit
- the pull and level tests

## 6. Risks

- **A purpose with no data.** Business's draw is a guess. That is why it is on the edge, and stage 1 may fold it into visits.
- **Fitting totals with the wrong split.** Bands and pairs can be met with the purposes mixed wrongly. Nobody sees that until the split is shown, so the hover split waits for stage 3 and her look at the explorer.
- **Double counting with everyday trips.** Outings are the same kind of trip as errands "into town" and everyday outings across a zone line. The 25-50 km start and the 40-80 km taper must stay exactly as they are. Stage 1 reports each test country's 25-100 km total beside today's.
- **Double counting with commuting.** NHTS bands include long commutes (0.0268 with, 0.0237 without at 100-300 km). The commute layer already sends 1% of workers 50-150 km. Purposes are fitted to non-commute figures wherever the survey splits them.
- **Very long pairs.** A fixed count with a slow curve is what overfills Los Angeles - New York today. The visits curve can repeat it; test 3 guards it.
- **Holiday draw quality.** Attraction visits lean on Wikipedia readership (China is already times 5, Korea times 2.5). Where the list is thin, holidays fall back to people and resorts stay underdrawn.
- **Speed.** Twice the curve work per pair. Summing before mode choice keeps the rest unchanged. Measured once in stage 2.
- **Everything moves at once.** Every network's long-trip riders change in one landing. The shift on the real NYC save goes to her before it lands.
- **Acks.** This is a complicating factor in demand and, from stage 3, a change players can see.

VERDICT: PASS - four purposes on one formula is the simplest model I found that removes the handover, the per-country multipliers and the resort exemption list; business as its own purpose is on the edge and stage 1 decides.

## For Anita to decide

- Go ahead with stages 0 and 1 (read-only, about 5.5 hours of one agent in all, nothing in the game changes)? I would.
- Four purposes with business tested against three, or three from the start (business folded into visits)? I would test.
- Visits: a fixed count per person as you said, with the fit allowed to add a small stay-home weight if Yakutsk's flights or Europe's level need it?
- "Shopping" widened to "outings" (shopping, days out, appointments). Stage 0: shopping alone is 0.5% of France's domestic trips of the four purposes past 100 km and 11% of the US's (NHTS buying goods or services as a tour's longest stay); outings in all 11% and 36%. OK?
- Where family lives: population alone, no migration data. OK? The Meta friendship index would only check the curve, and its licence needs a look first.
- Income powers by purpose set manually (visits 0.5, outings 0.7, business 1.0, holidays 1.0-1.2) in place of the single 0.7. OK?
- Should the city hover show the four purposes (stage 3), or the total only?
- Is stage 1's test the right bar: stop if the US, Japan and France still need per-country multipliers?
