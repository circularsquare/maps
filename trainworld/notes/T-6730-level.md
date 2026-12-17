# T-6730: the level abroad and land borders (her 12-17 questions)

Design helper t6730d, 12-17. Read-only; nothing in the game or pipeline changed. Numbers are the design round's fit
(artifacts/trainworld/scratch/t6730, the twtrips preview's source) with Eurostat's 2019 overnight table
(data/raw/eurostat/tour_dem_ttw_2019.json, 92 European land pairs) in place of the GTMD x 0.087 stand-in.
Scripts and full output: artifacts/trainworld/scratch/t6730d (level.py, level.txt, level_capped.txt, shorttrips.txt).
Units: legs a day per million residents of the origin, as twtrips shows, unless marked "legs a day" (absolute).

**No border** below means what the model would send to that country if it were part of the origin's own country:
the same pull, distance and income terms, times the origin's domestic levels (ground x kR, far x kT) instead of a
border factor. Summed over the world it is 199M legs a day; real trips abroad (the fit's targets) are 9.3M, under 5%
of it. Today's game sends 25.7M.

## A. Level rules

- **x s (the plan):** after = s x real. s = 2.77 with Eurostat in (2.74 in the preview). Every pair gets the same
  multiple, so a pair already near "no border" (Germany-Sweden) gets 2.8x too.
- **A, lift a share of the gap:** after = real + lambda x (no border - real), and just real where real is already
  above no border. lambda = 0.086 keeps 25.7M. Lifts most where real is far below what a train world would give
  (Japan-China), almost nothing where real is near it. Never pushes a pair above max(real, no border).
- **B, floor:** after = the larger of real and phi x no border. phi = 0.113 keeps 25.7M. Simplest to say; below
  the floor the real figure no longer matters (Japan-China and a pair with no data come out alike).
- (C, plain additive, real + 0.082 x no border: within 10% of A on every row below, but it also adds to pairs
  already at or above no border, so it can make a border jump that the data doesn't have. Not pursued.)

| Origin > destination | today | real (GTMD) | target | no border | x s | A | B |
|---|---|---|---|---|---|---|---|
| Germany > Sweden | 236 | 175 | 175 | 1,056 | 484 | 250 | 175 |
| France > Spain | 2,246 | 1,674 | 411 (Eurostat overnight) | 8,672 | 1,139 | 1,122 | 980 |
| Germany > Austria | 1,047 | 9,486 | 769 (overnight survey) | 3,209 | 2,131 | 979 | 769 |
| Japan > China | 2,371 | 119 | 119 | 17,663 | 329 | 1,629 | 1,997 |
| China > Japan | 34 | 37 | 37 | 911 | 104 | 113 | 103 |
| Japan > Korea | 907 | 145 | 205 (flights) | 6,364 | 567 | 735 | 719 |
| US > Canada | 749 | 400 | 204 (land, 0.16 tie) | 2,930 | 567 | 439 | 331 |
| India > Pakistan | 0 | 3 | closed | 0 | 0 | 0 | 0 |
| Egypt > Libya | 2 | 153 | 1 (land, 0.16 tie) | 25 | 3 | 3 | 3 |
| Serbia > Germany | 348 | 3,191 | 3,191 | 3,726 | 8,843 | 3,237 | 3,191 |

Totals abroad a resident change shape too (today / x s / A): US 3,191 / 4,505 / 2,877; Japan 5,923 / 3,391 / 5,148;
Germany 20,149 / 21,426 / 16,147; Serbia 6,854 / 42,060 / 20,172; India 104 / 323 / 857; Nigeria 743 / 293 / 2,241.
A and B move trips abroad from rich, well-connected countries to the ones real data undercounts for want of a
train or open politics, which was her original intent. Egypt-Libya stays tiny under every rule because the model
itself sends little (no border is only 25): it needs the hand table, as planned. Closed borders get no lift.

## B. The border jump (1a)

In the model, a home zone's trips to two places at the same distance, with the same people and income, differ only
by the border factor against the origin's domestic level. So "trips per person to a place just across the border /
to an equally far place at home" is exactly factor / kR for near trips (the ground part) and factor / kT for far
ones. Today it is under 1 everywhere (Europe 0.5 / 1.15 = 0.44). Near trips, factor / kR, per rule (x s / A / B):
- Germany > Austria (Munich to Salzburg against Munich to a German town as far): 0.79 / 0.36 / 0.29
- Germany > Sweden 0.75 / 0.39 / 0.27; Britain > France 0.51 / 0.31 / 0.19; France > Spain 0.19 / 0.19 / 0.17
- Serbia > Germany 2.69 / 0.98 / 0.97; France > Morocco (diaspora ties) 4.26 / 1.54 / 1.54

Share of all trips abroad on pairs where a place abroad draws more per person than a home place as far: real alone
19%; x s 37% (land borders 4%); A 8% (land 0.5%); B 7% (land 0.5%). x s makes a jump on every pair whose real figure is
over about 36% of no border. A and B only keep the jumps the data itself has (diaspora, resorts; with these land
targets all far away). So both keep the ratio at or below 1 for near trips; x s does not. With the land targets
recommended in C, real land jumps appear (13.8% of trips abroad under A, 28% under x s): see C's last paragraph.

## C. Land borders (2)

**Where 0.16 comes from.** For each origin, its typical factor is the median factor of its far pairs fitted to
GTMD. Eight land pairs had an overnight figure (Germany's survey to Austria, Italy, Netherlands, France,
Switzerland, Poland; Canada-US; Mexico-US); each one's overnight-fitted factor over its origin's typical factor came
out 0.76, 0.55, 0.15, 0.16, 0.13, 0.13, 0.16, 1.05, median 0.16. A land border with no overnight figure takes the
origin's typical factor x 0.16, capped at GTMD: per trip the model would send, a neighbour draws a sixth of what a
typical far country does. Eurostat's 92 pairs put that median at 0.07 (spread 0.02-0.32). France-Spain's 400 was not
the 0.16; it was the stand-in, GTMD x 0.087 x 2.74. With Eurostat's real figure (5.16M French overnight trips to Spain
in 2019, 411) the plan gives 1,139, still half of today.

**Why overnight, and why that undercounts.** The plan used overnight trips because GTMD's same-day visits include
hops under 25 km, which belong to the commute and outing layer. Two things say the cut goes too far:
- The game's own domestic long trips (25 km+) include day trips: per resident a year they are 5.8x Eurostat's
  domestic overnight trips in France, 10x in Germany, 8.4x the median of 20 countries. Fitting land borders to
  overnight alone compares overnight abroad with all long trips at home, so land crossings come out about 8x low.
- Overnight x the origin's own home ratio comes to 0.86 of GTMD's all-visitors figure (median, 92 pairs). So GTMD is
  about right for the game's meaning of a long trip; the cap only trims its short hops.
- The commute and outing layer carries little across these borders, so long trips are most of what a player sees:

| Pair | commuters (people) | outings a day | long legs a day today | plan (Eurostat, x s) | capped land + A |
|---|---|---|---|---|---|
| France > Spain | 6,614 | 3,905 | 149,013 | 75,594 | 134,789 |
| Spain > France | 2,151 | 850 | 194,252 | 37,210 | 97,859 |
| Germany > Austria | 15,673 | 10,484 | 86,660 | 176,316 | 638,874 |
| Mexico > US | 104,822 | 16,352 | 154,252 | 284,231 | 251,346 |
| US > Canada | none in the built reports | 24,648 | 245,323 | 185,577 | 155,296 |

(Commuters and outings: every built solve unit's joint_report and cross_everyday, data/built/pairs; each commuter is
2 legs a workday.) "Capped land" is the land target below: France > Spain lands at 2,031 a million (today 2,246, real
1,674), where the plan's x s on overnight gives 1,139.

Germany > Austria rises 7x: GTMD and Eurostat x Germany's home ratio both say about 8,000-9,500 a million, 2.4x the no
border flow (the Alps). With capped land targets 36 of 425 land pairs are above no border (Germany-Austria,
China-Macau, Spain-Andorra, Serbia-Montenegro, Tunisia-Libya: resorts, shopping, gambling, old ties); 0.9M of 11.9M
land legs a day. These are real jumps at the border. Capping land pairs at the no-border flow would remove them.

## D. Recommendation

Use A: each pair's real figure plus a share of its gap to the no-border flow, the share set so trips abroad stay at
25.7M. It is additive in her sense, leaves well-connected pairs near real (Germany-Sweden 220), lifts the ones
politics or missing trains hold down (Japan-China about 1,000), never makes a border jump the data lacks, and its
own minimum (that share of no border) replaces the separate floor. Fit land borders to the smaller of GTMD and
overnight x the origin's home ratio, and GTMD x 0.86 where no overnight figure exists; drop the 0.16 tie and the
stand-in. With those land targets lambda is 0.051 (s would be 1.58); the table above was at lambda 0.086 with
overnight land targets, see level_capped.txt for the same rows under the recommendation.

What it changes in L1 (T-6845):
- The level step: factor = target factor + lambda x max(0, kEff - target factor), kEff = (kR x ground + kT x far) /
  (ground + far) of that pair's unit terms. The fit needs the ground and far unit terms apart (the normalisers give
  them apart already). Store lambda in place of s; still one factor per pair, so L3 is untouched.
- Rule 8 (floor at 0.1 x the origin's median) goes: A's own minimum is higher everywhere it applies.
- Rules 3 and 5: land targets as above; the stand-in and the 0.16 tie go. StatCan and INEGI take the same cap (the
  US, Canada and Mexico home ratios need their own domestic overnight counts; GTMD x 0.86 until then).
- Closed pairs keep median x 0.01 with no lift; hand-table guesses count as targets and are lifted; survey floors
  still apply after.
- Tests: "each pair at s x target within 1%" becomes "at target + lambda x (no border - target), floored at target".
  The twtrips dial becomes lambda (0 to 0.05).
- If the domestic levels (kR, kT) are refitted later, the factors bake kEff and need refitting with them.

Open for her: keep the real land-border jumps (Germany-Austria 7x today), or cap land pairs at the no-border flow.
