# T-6730: why the six city pair floors sit so far above the game (12-17)

Read-only, on the t6845 tree's border_fit.py as it is now (her rule A; land targets min(GTMD, overnight x home
ratio)). Logs: artifacts/trainworld/scratch/t6730s/. Trips (legs) a day, both directions together.

## The big land multipliers are already gone

The x10 / x15 / x18.5 came from run 1, whose land borders took Eurostat overnight trips x the 0.40 tie. Overnight
surveys leave out day trips, and Paris-Brussels (1 h 22) is a day-trip corridor. Under the land targets she picked:

| Pair | Floor | Game, level 1 | Needed | Border total (real) | Floor's share | Game's share |
|---|---|---|---|---|---|---|
| London-Paris | 28,091 | 6,706 | x4.2 | 90,700 GTMD | 31% | 7.7% |
| Paris-Brussels | 12,329 | 7,440 | x1.7 | 194,200 GTMD | 6.3% | 4.0% |
| Amsterdam-Brussels | 4,000 | 3,131 | x1.3 | 239,700 GTMD | 1.7% | 1.4% |
| Madrid-Lisbon | 5,068 | 1,674 | x3.0 | 101,800 (ES>PT Eurostat x home ratio, PT>ES GTMD) | 5.0% | 1.6% |
| Copenhagen-Stockholm | 3,915 | 171 | x22.9 | 39,400 GTMD | 9.9% | 0.4% |
| Singapore-Kuala Lumpur | 10,959 | 6,131 | x1.8 | 74,000 GTMD | 15% | 8.7% |

## What the floors count against the border totals

Border totals (GTMD 2019 visits, Eurostat) count residents of the two countries only. Every floor counts everyone on
the route: third-country tourists, and on the air figures, passengers changing planes at a hub (border_fit's own hub
discount is 0 for all ten countries, and the FR24 rows skip its /1.3). So each floor is an upper bound on what the
two cities' residents make. Sources, and my guess of the residents' part (all modes):

- London-Paris: Eurostar 8.3M a year (2024) + FR24 CDG/ORY-LHR (May 2026), both hubs: perhaps 13-19k.
- Paris-Brussels: "half of Thalys's 7.5M" (2018; the half is from 2006) + OUIGO 1M (2025): perhaps 8-10k.
- Amsterdam-Brussels: low end of T-809's 4-7k guess from all Brussels-Netherlands EuroCity riders: not a count.
- Madrid-Lisbon: FR24 MAD-LIS, Iberia and TAP hubs (Latin America, Brazil connections), air only: 2,500-4,000.
- Copenhagen-Stockholm: FR24 CPH-ARN, SAS hubs at both ends, air only: perhaps 1,500-2,500.
- Singapore-Kuala Lumpur: about 4M air a year before 2020, both hubs: perhaps 6-8k.

## How the game spreads a border

One factor per directed border scales every place pair across it alike, so a city pair's share is what the market's
distance curve gives it (the ground part falls as distance^-2.37), and the border's real total sets the factor:

- Denmark-Sweden: Copenhagen-Skane (61 km) takes 68% of the border's trips to places; Copenhagen-Stockholm (522 km)
  0.5%. With no border the market makes them 261,050 and 1,846, 140 to 1. Real is more like 25-40 to 1 (Oresund
  leisure and business crossings perhaps 50-60k, residents' Copenhagen-Stockholm 1,500-2,500). Even with no border
  the game's Copenhagen-Stockholm sits under the air floor.
- France-Belgium: 43% within 100 km (Lille-Brussels 18,224); GTMD's Belgian visits are crossing-heavy, so it suits.
- Britain-France: 72% over 300 km, London-Paris 10%; real British trips likely lean on Paris about 2x harder.

## Verdicts

| Pair | Verdict | How sure |
|---|---|---|
| London-Paris | mostly the source (third-country and connecting riders); the rest a spread too flat across France | medium |
| Paris-Brussels | agree once the land target counts day trips; the floor holds tourists | high |
| Amsterdam-Brussels | agree; the floor is an estimate | high |
| Madrid-Lisbon | mostly the source (two hubs, no discount); small spread gap | medium-low |
| Copenhagen-Stockholm | mostly the spread: the Oresund hop sets the border's factor and crushes far pairs; source 1.5-2x | high on cause, medium on size |
| Singapore-Kuala Lumpur | agree within the source's noise | medium |

## Her question

The sources don't contradict each other; they count different people. 23x on Copenhagen-Stockholm with Denmark-Sweden at
1x is arithmetically possible (the floor is 10% of the border: lift that pair, lower the rest 10%); the game just can
only lift the whole border. No size-based big-city pull is called for: four of six land within 1.3-2x once the floors
are read as everyone on the route, in line with T-6732's finding (her 12-16) that a big-city pull overfills busy pairs.
The real gap is distance inside one border, and it shows only where a short hop dominates it.

## What I would change

- Keep the six as checks (her 12-17). Label the floors "everyone on the route, connections in"; FR24 rows /1.3.
- Rerun the checks after L2's visitors term (a-2026-12-17-19), which lifts tourist capitals' share of each border.
- Copenhagen-Stockholm stays about 10x low; a fix needs a distance-dependent border factor and a near-hop figure
  per border we don't have. File it as a known gap unless she sees it in play.
