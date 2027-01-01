# Attractions list, one code round before the list is made (T-7201, T-8634, T-8642)

World data's worker, 2027-01-01. This file is all a builder needs. **A working draft of every edit is there to copy from**, in
`artifacts/trainworld/scratch/attrrun/`: `aj3.py` is `trainworld/pipeline/attractions_json.py` with the edits in, `test_aj3.py` is
`trainworld/pipeline/test_attractions.py` with the new tests (24 pass). See the edits with
`diff trainworld/pipeline/attractions_json.py artifacts/trainworld/scratch/attrrun/aj3.py`. Don't copy the draft's `ROOT` line, nor the
`import sys`, `sys.path` and `import aj3 as aj` lines of its test: those only let it run from the scratch folder.

## Say first
- **All figures here are a trial** on today's Wikidata answers. Places new to the list have page views guessed from their number of
  Wikipedia editions until the page view file is there, so uncounted figures will move; counts won't.
- Goal touched: "Beaches and other attractions count as places people travel to." It stays true.

## What is true now
- The list in the game is older than all three tasks. Making it again stopped when Wikimedia refused the page view file (HTTP 403).
- `pageviews` asks again every 10 seconds without end when it is refused.
- Changing `KINDS` and `fetch_gone` or `fetch_nature` makes the next data run ask Wikidata for everything again (about 6 minutes).

## The fixes
| | Rule, in one sentence | On the trial list |
|---|---|---|
| 1 | A published yearly count replaces the estimate. | 19 places go from 37M to 57M together; 4 leave (3.8M) |
| 2 | Wikidata's official closing date (P3999) shuts only a `BUSINESS`; an end date (P576) shuts anything, as now. | 24 places come back, 11.2M, 4 of them by `STILL_STANDING` |
| 3 | English historic counties are no rock, and a Khmer temple is a temple. | 5 leave (2.5M), 7 come back (3.7M) |
| 4 | A refusal (any 4xx) stops the run with the file's address, and `--views <file>` reads a copy from disk. | none |
| 5 | A valley is listed only with a published count, since it is a region people live in and its hotels already stand for it. | 38 valleys leave (15.8M), 3 stay by count; 12 other sights, most of them beside one, come in |
| 6 | An uncounted sight of 6,000 m or more draws nobody. | 20 groups go from 15.3M to 0.4M, Annapurna's and Aconcagua's counts |

**1. `FIGURES`, the whole of it.** The third value True spares a place the limit of 21 visits for each resident within 25 km.
```python
FIGURES = {
    "Q428858": (182_500_000, 2025, True), "Q486080": (137_000_000, 2025, True),
    # Natural sights and others Wikidata has no count for. Chinese and Vietnamese counts are visits, and some stop before the year's end.
    "Q216059": (8_000_000, 2025, False),  # Mount Tai, over 8M visits: Dazhong News
    "Q2410894": (7_609_800, 2025, False),  # Sayram Lake, visits to 17 December: Xinhua
    "Q120314": (7_274_400, 2025, False),  # Mount Wutai, visits: Huanqiu
    "Q4111": (6_028_000, 2025, False),  # Jiuzhaigou, visits to 24 October: Science and Technology Daily
    "Q3861073": (5_500_000, 2024, False),  # Tianmen Mountain, over 5.5M visits: Hunan Daily
    "Q134927": (4_749_700, 2023, False),  # Mount Emei, visits: broker reports on the operator
    "Q3895620": (3_815_500, 2024, False),  # Zhangjiajie, buyers of the park bus ticket: the operator's annual report
    "Q190128": (3_400_000, 2025, False),  # Ha Long Bay, about 3.4M visits: Bao Moi
    "Q622616": (2_880_100, 2025, False),  # Mount Lu, ticket buyers: China News
    "Q832362": (2_565_466, 2026, True),  # Mount Siguniang, visitors to 19 December: Sichuan Daily's Chuanguan News
    "Q83497": (1_905_649, 2025, False),  # Mount Rushmore, visits: KRDO
    "Q23513": (893_000, 2025, False),  # Phong Nha-Ke Bang, visits: the park board in Dau Tu
    "Q1466242": (654_786, 2024, False),  # Ranthambore, visitors 2023-24: Deccan Herald
    "Q192017": (525_000, 2024, False),  # Monument Valley, nearly 525,000 visitors: Navajo Nation Parks in the Spokesman-Review
    "Q237128": (463_130, 2025, True),  # Mesa Verde, visits: National Park Service, KSJD
    "Q16466024": (299_831, 2025, False),  # Annapurna, foreigners in the conservation area: ACAP
    "Q1480481": (255_000, 2025, False),  # Kanha, visitors: Free Press Journal
    "Q40729": (199_125, 2025, False),  # Wadi Rum, visitors to November: Ministry of Tourism in Jordan News
    "Q665110": (166_300, 2025, False),  # Bandipur, visitors: News Karnataka
    "Q1973199": (150_000, 2011, False),  # Timna, about 150,000 visitors a year: Israel21c
    "Q2749982": (110_000, 2026, False),  # Sao Cristovao palace, over 110,000 from 21 June to October: Diario do Rio
    "Q39739": (106_000, 2026, False),  # Aconcagua park, over 106,000 in the season 2025-26: Diario Uno
    # under MIN_VISITORS, so these leave the list
    "Q750251": (96_927, 2024, False),  # Chapada dos Veadeiros, visitors: ICMBio in Mais Goias
    "Q917369": (66_000, 2025, False),  # Huascaran park, visitors July 2024 to July 2025: a ministry official in RPP
    "Q1131821": (51_169, 2025, False),  # Coudenberg, visitors: BX1
    "Q503433": (40_000, 2024, False),  # Toubkal, about 40,000 visitors, the year a guess: US National Park Service
}
```
- **Mount Siguniang** is in the list already, at 0.15M: about 7,100 people live within 25 km, so the limit cuts its estimate of 3.4M.
  Famous nature is spared that limit, but Siguniang has 17 Wikipedia editions and famous nature starts at 20. So its row needs True, or
  the count would be cut to 0.15M too. The count is for 2026: the article is of 19 December 2026 and says "this year".
- Timna's count is of 2011, the only one with a year; an undated 125,000 agrees roughly.
- Sao Cristovao's was for free exhibitions that ended on 25 October 2026. The palace reopens in 2027 to 2029 by different reports: count it again then.
- Annapurna's leaves out Nepalis, whom nobody seems to count.

**2. Closing dates.** `fetch_gone` asks the two dates apart (`?p`), and `gone_ids` skips a P3999 row of a place that is no `BUSINESS`:
for a church it is the year the Soviet or Chinese state shut it. Add to `STILL_STANDING`:
```python
    "Q856262": "Bibi-Heybat Mosque", "Q471946": "Shakespeare's New Place", "Q12072724": "West Somerset Railway", "Q10986155": "Horsens Statsfaengsel",
```
In `LEFT_OUT`, these go in, the first for fix 5 and the rest because the closing date rule would bring them back:
```python
    "Q1142729": "Bulgarian Black Sea coast: a whole coast",
    "Q121327032": "Kabul synagogue: shut, its last keeper left in 2021",
    "Q11543654": "Karafuto Shrine: gone, remains only",
    "Q2838250": "Women's prison of Barcelona: gone",
    "Q5052441": "Cathedral of the Immaculate Conception, Burlington: shut in 2018",
    "Q128123107": "2024 Olympic cauldron: in Paris only in summer, for the last time in 2027",
    "Q20182311": "Boulay-Moselle synagogue: shut in 2023",
    "Q65063750": "Prudnik Castle: destroyed, its tower has under 10,000 visitors a year",
```
- The cauldron had 2.5M visitors in the summer of 2025, but the organisers' release of June 2026 says 2027 is its last season.
- Prudnik: one tower stands, open May to September. The town's whole museum, which runs it, had 9,106 visitors in a year of 2016-18.
- Not looked up: most other places that come back are churches I take to be standing. That the Barcelona prison was pulled down is from general knowledge.

**3. Classes.** Delete `"Q1138494": "monolith"` from `NATURE` (it is "historic county of England"). Add `"Q13016741": "Khmer temple"` and
`"Q21177212": "Khmer temple"` to `KINDS`, and both ids to `ICONS["temple"]`.

**4. Page view file.** In `pageviews`, a 4xx raises `SystemExit`. In `main`, `--views <file>` sets `PV_DUMP` to the path's `as_uri()`, which
`urlopen` takes as it is (tried on a tiny file with a space in its name). `resolve(strict=True)` stops at once on a missing file.

**5. Valleys.** In `is_famous`, after the national park line, two lines: a place whose only `NATURE` class is the valley and that has no
`FIGURES` row is none. The class has to stay in `NATURE`, since Wikidata is asked for those classes only: with it deleted, a `FIGURES`
row would keep nothing. A canyon or a national park has another class and stays (Grand Canyon, Jiuzhaigou, Antelope Canyon). The
Kathmandu and Kashmir lines in `LEFT_OUT` go.
- Stay by count: Monument Valley 0.53M, Wadi Rum 0.20M, Timna 0.15M.
- Leave: Makhtesh Ramon (no count found) and Cheddar Gorge (only "half a million a year" with no year; its Gough's Cave stays, 0.30M).
- Also leave: Hunza, Kaghan, Vinales, the Sacred Valley, Baliem, the Loire Valley, Zillertal. Any of them comes back with a count.

**6. High peaks.** Estimate against count:
| Peak | height, m | estimate | counted |
|---|---|---|---|
| Everest (Sagarmatha park) | 8,848 | 2.55M | 55,979 in 11 months of 2023-24 |
| Manaslu | 8,163 | 1.32M | 14,980 |
| Annapurna | 8,091 | 0.75M | 299,831 |
| Aconcagua | 6,962 | 0.21M | 83,000 to 106,000 |
| Huascaran (two rows) | 6,768 | 0.84M and 0.78M | 66,000, the park |
| Kilimanjaro | 5,895 | not in the list, no hotels in a zone | 58,782 |
| Elbrus, cableway | 5,642 | 1.28M | 0.6M at the resort, over 1.5M in the area |
| Jade Dragon, cableways | 5,596 | 4.1M | 3.76M in 2017 |
| Rainier, road | 4,389 | 0.89M | 1.19M |
| Toubkal | 4,167 | 1.09M | about 40,000 |
| Kinabalu | 4,095 | 1.39M | 0.32M |

From 6,000 m up, every count I found outside China is at most 0.3M, and all but Annapurna's are about 0.1M or less. Lower down, roads and
cableways make height say nothing. Kailash has no total, but the two Nepal routes I found had about 20,000 people in 2025.
- It acts on the group (its `limit` is 0), not on the place: taking Kailash out would hand the same hotels to the next peak.
- Code: one more query in `fetch_nature` (`heights`, P2044 in normalized metres, since some are given in feet), `CLIMB_M = 6000.0`, two
  lines in `nature_places` and the `limit` line in `famous_nature`.
- Where it is wrong: China, where roads reach the foot. Mount Gongga has the Hailuogou glacier park, for which I found no count.
  Such a place needs a `FIGURES` row.
- Peaks under 6,000 m stay as they are, some too high (Misti 0.93M, Tungurahua 0.92M). No other rule held: counts run from 8 visits a
  hotel room (Manaslu) to 14,000 (Sayram).

## Left out of this round
**Archaeological sites that are also settlements (329).** Letting all in adds 282 rows and 118M a year, among them Chang'an 9.4M (under modern
Xi'an) and 35 rows in Lebanon, most of them living villages. Keeping out those with a class of living settlement drops Uruk and Sardis and
still lets villages in; World Heritage sites only would leave out Old Goa and let in the town of Dumat al-Jandal. Old Goa already has 7
rows with 5.3M through its churches.

**Counts with no year and no source.** Keep using them. Of 1,335 counted places only 16 rest on one (17M a year, 9.1M of it Dian Lake), and
they fit the estimates as well as dated counts do (81% within 3 times, against 74%).

## Before and after (trial)
| | rows | visits a day | a year |
|---|---|---|---|
| in the game | 50,378 | 51.55M | 18,815M |
| trial before | 51,969 | 53.32M | 19,463M |
| trial with this plan | 51,938 | 53.30M | 19,455M |

45 rows come in (19.9M), 76 leave (37.5M), 218 change by over 1%. The 15 biggest changes, M a year:
| Place | before | after | fix |
|---|---|---|---|
| Sayram Lake | 1.07 | 7.61 | 1 |
| Mount Wutai | 1.10 | 7.27 | 1 |
| Mount Emei | 1.97 | 4.75 | 1 |
| Church of the Intercession, Harbin | - | 2.77 | 2 |
| Mount Siguniang | 0.15 | 2.57 | 1 |
| Tianmen Mountain | 3.17 | 5.50 | 1 |
| Mount Lu | 4.87 | 2.88 | 1 |
| Mount Kailash | 1.83 | - | 6 |
| Ascension Cathedral, Almaty | - | 1.59 | 2 |
| Dhaulagiri | 1.43 | - | 6 |
| Yangra | 1.41 | - | 6 |
| Mount Tai | 6.66 | 8.00 | 1 |
| Manaslu | 1.32 | - | 6 |
| Chapada dos Veadeiros | 1.30 | - | 1 |
| Jiuzhaigou | 4.80 | 6.03 | 1 |

## Production files
- `trainworld/pipeline/attractions_json.py#KINDS#LEFT_OUT#NATURE#ICONS#STILL_STANDING#fetch_gone#fetch_nature#gone_ids#pageviews#FIGURES#is_famous#nature_places#famous_nature#main`, the constants `VALLEY` and `CLIMB_M`, and the two docstring lines on options
- `trainworld/pipeline/test_attractions.py`
- `trainworld/docs/demand-rules.md`: M31a gains "an uncounted one of 6,000 m or more draws nobody"; M35's exceptions gain Mesa Verde and
  Mount Siguniang, whose counts are set by hand
- `trainworld/docs/data-register.md`, "Which places are attractions": a valley counts only with a count set by hand; the official closing
  date shuts only a business; `FIGURES` holds more than the two mosques; the 6,000 m rule

About 60 lines added, half of them `FIGURES` rows, and 7 taken out or changed. One worker, one landing. The list's form stays, so nothing that reads it changes.

## Tests
All four are in `test_aj3.py`. No expected result of an existing test changes; the helper `GoneIds.gone` now says which date it gives.
- `GoneIds`: an official closing date shuts a zoo and not a church.
- `FamousNature`: an uncounted peak marked `climb` gets 0, a counted one keeps its count.
- `FamousNature`: a valley is famous nature only with a `FIGURES` row, or when it is a canyon too.
- `PageViews`: a 403 stops the run and isn't asked again.

## Done when
1. Code: `test_attractions.py`, py_compile and ruff pass. No data run, and nothing written to `app/src/game/attractions.json`.
2. Data, once the page view file is there: `attractions_json.py --report --out <scratch file> --views <file>` finishes. Kailash, Cornwall,
   Hunza and the Loire Valley have no row; the Harbin church, Prasat Ta Krabey and Monument Valley have one; each `FIGURES` place has its
   count (Phong Nha's stands at Thien Duong Cave, Annapurna's at Machhapuchhre).
3. Every line the report marks `?` and the 20 biggest uncounted are read again, since real page views will change both lists.

VERDICT: simplest
