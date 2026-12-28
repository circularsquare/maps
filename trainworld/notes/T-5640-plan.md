# T-5640: three small data gaps

Read 2026-12-28 on master. Three reports, three different causes. Only Dublin needs a change from us, and it is data.

## Helsinki bridges: not a gap, nothing to do

The report's two pictures show the new Crown Bridges tram crossings (Merihaka to Nihti, and, by its shape, the next one on at 24.977 to 24.981). In the basemap's own zoom 14 tiles the Merihaka bridge (24.9635, 60.1784 to 24.9708,
60.1785) is `light_rail`, `footway` and `cycleway` only, and so is the second. No road runs over it, and none does in reality: trams, walkers and cyclists. `busRoad` (app/src/map/busRoads.ts) takes every road class there is
and is right to refuse. The bridges that carry cars (trunk, primary, service) are all in the tiles as roads. A player can construct a busway across.

## Seoul line 6: fixed in the builder since 11-12, the shipped network is older

- `data/packs/real/seo.save`: both Line 6 patterns start at Eungam. Yeokchon, Bulgwang, Dokbawi, Yeonsinnae and Gusan are missing from the line; Yeokchon, Dokbawi and Gusan are in no line at all.
- Cause: the timetable has the loop in one direction only (Eungam, the five, Eungam, Saejeol ...). The other direction ends at Eungam. `realnet.py#build_lines` took the direction with more daytime trains as the
  line and dropped the other as a near copy (same ends, 80% of the stops shared).
- T-3318 (fd6137942, 11-12) gave a pattern the trips of the shorter ones inside it. Run on Seoul's timetable today, `build_lines` gives both Line 6 patterns with the whole loop, 39 and 40 stops. No other Seoul line lacks a
  station inside the pack.
- So: no code. Seoul's real network is built again and shipped (world data's), after T-8102, whose junction rule changes every network's next build. Look at once: Line 6 has 39 and 40 stops with Eungam
  twice, and its track goes round the loop.
- Lie: our trains go round the loop both ways; the real ones only one way.

## Dublin airport: one row

**Cause.** `data/packs/dub.json` has `airport.airports` 0. The airport is inside the outline and scheduled, but `tier0.py#airports` skips an airport with no passenger count. Dublin is in no row of
`airport_passengers.csv`, and Wikidata's one figure (34,645,335) has no date, so `enrich_airports.py#pick` refuses it. That rule stays: an undated figure can be any age.

**Rule that will hold.** Dublin's count is its operator's published one, like Doha's and Sydney's.

**Change.**
1. `pipeline/airport_passengers.csv`, one row at the end:
   `IE,EIDW,DUB,EIDW,Dublin,36430000,2025,"Dublin Airport news, 2026-01-16: 36.43 million in 2025, 1.7 million of them transfers (www.dublinairport.com/latest-news)"`
2. `pipeline/enrich_airports.py`, `HUB_OD_SHARE`: `"EIDW": 0.95,  # Dublin: 1.7 of 36.43 million transfer (2025, Dublin Airport)`

**Deleted.** Nothing.

**Check.** `venv/Scripts/python.exe trainworld/pipeline/test_turkey.py` still passes (it reads the table), and `enrich_airports.published()["EIDW"]` is 18,215,000 boardings for 2025. No game run: nothing changes in the game until Dublin's pack is run.

**Then, world data's:** `tier0 dub --airports` and cross_everyday for Ireland's unit. No joint solve. `data/work/dub.airports.audit.json` is not there, so light_pass's own list would pass Dublin by: name it. The pack
should then say 1 airport and at most 47,000 outings a day (18.2 million boardings x 0.95 / 366, times the pack's share). Its staff come at Dublin's next full rebuild (her 12-13: never a rebuild for staff alone).

**Others with the same gap.** 24 more airports over 0.5 million passengers sit in a zone with no airport trips, all for want of a count: ISB 6.9 million, KTI 5.0, VTE 3.1, RGN 2.8, VVI 2.6, SXM 2.1, KBL 1.9, PLS 1.8, YIA 1.6,
BWN 1.6, SBW 1.4, UBN 1.1, MUX 1.0, and SKT, HBE, AVV, SLL, SKB, PEW, LBD, GND, FPO, SVD, PBH under 1 (FR24 estimates). SXM and SBW have dated Wikidata figures now, so their next run finds them. The rest
need a row each; not part of this task.

**Stop if** T-3270 (Eurostat's counts) has landed first: then Dublin is in its rows.

## Production files

- `trainworld/pipeline/airport_passengers.csv#*`
- `trainworld/pipeline/enrich_airports.py#HUB_OD_SHARE`
