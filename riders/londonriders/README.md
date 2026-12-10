# londonriders

Animated London rail riders, the TfL counterpart of nycriders. Moved here from agent memory on 2026-11-30.

## How it is built

**Final architecture (2026-04-30)**: real schedules only, no synthesis.

Trip source priority (auto-detected by build.py):
1. `data/timetables/*.pdf` — railwaydata.co.uk PDF timetables, parsed via `railwaydata.py` (pdftotext + columnar parser). 2026 schedules. Covers 11 Tube lines + DLR. Primary for Tube/DLR.
2. `data/{ezl,og}.json.gz` — Network Rail SCHEDULE feed JSON, parsed via `cif.py`. Canonical for Elizabeth + 6 Overground lines. Fetch details under "Network Rail SCHEDULE feed" below.
3. `data/timetables/elizabeth-* /lo-* PDFs` — official TfL PDFs for EZL/OG, parsed via `tfl_pdf.py`. Now used only as fallback for any of those 7 lines that CIF didn't cover.
4. `data/tfl-txc-demo.zip` — TfL Journey Planner Timetables (TransXChange v2.1). 2010 demo file. Fallback.
5. `data/api_cache/tt_*.json` — TfL Unified API per-stop calls. Last-resort fallback.

Geometry: TfL Unified API `/Line/{id}/Route/Sequence/all` for branches + station list, plus OpenStreetMap (Overpass) for curved track centrelines.

OD demand: NUMBAT 2024 TWT per-line OD CSVs (`data/od_per_line/`). Per-line files only — `ssl.csv` and `ssp.csv` are aggregate views (empirically `ssl ≈ dis + ham + met`) that triple-count if added; excluded from `PER_LINE_TO_CODES`.

Pipeline (run in order):
1. `python fetch_schedules.py` — pulls TfL Unified API metadata to `data/api_cache/`. ~10 min, one-time.
2. `python fetch_track_shapes.py` — single Overpass query → `data/api_cache/osm_routes.json`.
3. `python build_geometry.py` — produces geometry.json (stations + branches + OSM polylines + per-line naptan↔mnlc map).
4. `python build.py` — auto-picks trip source, walks per-line OD CSVs, distributes vol across matching trips. Outputs trains.json.
5. View through `maps/serve.py` on localhost:8800 (register once with `python serve.py add`).

**Coverage as of 2026-05-10 with railwaydata 2026 PDFs + CIF**: ~90% overall.
- Tube + DLR: 88-99% per line (real 2026 schedules from railwaydata)
- Elizabeth: 62.6% (CIF)
- Overground per line (CIF): Liberty 100%, Lioness 93.6% (in bakwdc), Mildmay 83%, Suffragette 53%, Weaver 49%, Windrush 80.8%
- Lower coverage on Suffragette/Weaver likely a NUMBAT MNLC↔naptan join issue, not a schedule gap — both have full per-line schedules in CIF.

**Known data quirks (already handled)**:
- TfL `icsCode` ≠ NUMBAT `MasterNLC` — different ID systems. Map by normalized station name (NAME_OVERRIDES dict in build_geometry.py).
- TXC NaPTAN refs are platform-level (`9400ZZLUEAC1`) while API is station-parent (`940GZZLUEAC`). Convert via `9400`→`940G` and strip trailing platform digit (`txc.py:normalize_naptan`).
- TfL doesn't publish GTFS (FOI confirmed).
- railwaydata PDF code != header code in column row: `Table NTN _` but `Line NOR NOR ...`; `Table DLR1 _` but `Line DLR DLR ...`. Handle via `PDF_LINE_TO_INFO` (filename, internal_code, header_code).
- railwaydata abbreviates parens: `Paddington (H&C)` vs API `Paddington (H&C Line)-Underground`. Plus `(DLR)` parens for shared stations. PDF_NAME_OVERRIDES handles both.
- TXC OperatingProfile day flags: `MondayToFriday`/`MondayToSaturday`/`Tuesday`/`Wednesday`/`Thursday` accepted as "typical Tue/Wed/Thu".
- `qhr` in per-line OD CSVs is 1-indexed from MIDNIGHT (qhr=1 → 0000-0015).
- ssl.csv + ssp.csv triple-count District/SSL boardings; only individual line files in PER_LINE_TO_CODES.
- 2010 TXC demo references Tube stops via bus-stop NaPTAN at WAC's Waterloo (`490000254009`) and NOR's Woodside Park (`490000276005`); hardcoded in `TXC_NAPTAN_OVERRIDES`.

**No synthesis policy**: per user request, do not synthesize trains for missing lines (NUMBAT Link_Frequencies × mode-average speed was misleading). Only real scheduled trains count. Lines without schedule data stay at 0% coverage honestly.

## TfL has no GTFS

**TfL does not produce GTFS data** (confirmed by FOI-0893-2223, July 2022).
Old reference URLs like `https://tfl.gov.uk/cdn/static/cms/documents/tfl-gtfs.zip`
return S3 NoSuchKey — the file was a third-party conversion that has been
delisted.

For Elizabeth and Overground specifically, schedules ARE available via the
Network Rail SCHEDULE feed (openraildata.com, see "Network Rail SCHEDULE feed" below).
TfL still doesn't expose them; Network Rail does because both lines run on
National Rail infrastructure.

What TfL actually publishes:
- **TransXChange XML** ("Journey Planner timetables" on the open-data page)
  — UK national format, requires registration, not GTFS.
- **Unified API** (`api.tfl.gov.uk`) — JSON endpoints. Anonymous: 50 req/min;
  free Product subscription: 500 req/min. Sign up at api-portal.tfl.gov.uk.

For londonriders we pull the **Unified API directly** — no GTFS intermediate.
Endpoints used:
- `/Line/Mode/tube,dlr,elizabeth-line,overground` — 19 rail lines
- `/Line/{id}/Route/Sequence/all?serviceTypes=Regular` — branches + curved
  polylines (in `lineStrings`, JSON-encoded as strings)
- `/Line/{id}/StopPoints` — naptanId, commonName, icsCode, lat/lon
- `/Line/{id}/Timetable/{naptanId}` — real schedules: routes →
  stationIntervals (stop sequence + per-stop minute offsets) and
  schedules.knownJourneys (real Mon-Fri / Sat / Sun departure h:m).
  Reconstruct trips by combining knownJourney.intervalId with the matching
  stationIntervals entry.

`fetch_schedules.py` caches all responses to `data/api_cache/`; full fetch
is ~475 calls = ~10 min at the anonymous rate.

Critical gotcha: TfL `icsCode` (e.g. 1000011) is unrelated to NUMBAT MNLC
(e.g. 511). Map by normalized station name with override dict, not by ID.

## Network Rail SCHEDULE feed

Network Rail's SCHEDULE feed is the canonical source for Elizabeth Line and
London Overground schedules — neither TfL's Unified API nor TfL's PDFs were
viable (Unified API doesn't expose them; PDFs lose train continuity through
column-position ambiguity).

**Registration**: account at [datafeeds.networkrail.co.uk](https://datafeeds.networkrail.co.uk),
free for non-commercial use. After signup, must explicitly subscribe to the
SCHEDULE feed in the account page (separate from MOVEMENT/TD/VSTP). ~15 min for
entitlement to propagate.

**Business codes** (URL form, NOT ATOC code):
- Elizabeth Line: `EX` (ATOC `XR`)
- London Overground: `EK` (ATOC `LO`)
- The TOC list is at https://wiki.openraildata.com/index.php/TOC_Codes
  (page 403s on automated fetch; open in a browser)

**Download URLs** (per-TOC JSON full snapshot):
```
https://publicdatafeeds.networkrail.co.uk/ntrod/CifFileAuthenticate?type=CIF_EX_TOC_FULL_DAILY&day=toc-full
https://publicdatafeeds.networkrail.co.uk/ntrod/CifFileAuthenticate?type=CIF_EK_TOC_FULL_DAILY&day=toc-full
```
Use `curl -L -u user:pass`. Auth returns 302 to short-lived S3 URL. JSON
per-TOC snapshots are gzipped, a few hundred KB to ~5MB. CIF format
(add `.CIF.gz`) is all-TOCs-only; JSON allows per-TOC slicing.

**Failure mode to watch for**: bad TOC code returns 12k TIPLOC records and
zero schedules (silent fallback). If a downloaded file has only `TiplocV1`
records and no `JsonScheduleV1`, the TOC code is wrong (or subscription not
active).

**Record types** in newline-JSON:
- `JsonTimetableV1` — one header
- `TiplocV1` — global location reference (~12k entries; same in every TOC file)
- `JsonScheduleV1` — one train (the meat). Has `CIF_train_uid`, `atoc_code`,
  `CIF_stp_indicator` (P/O/N/C), `schedule_days_runs` (MTWTFSS bitmap),
  `schedule_start_date`/`end_date`, `schedule_segment.schedule_location[]`
  with `tiploc_code` + `public_arrival`/`public_departure` (HHMM, optional 'H'
  suffix = +30s).
- `JsonAssociationV1` — split/join links between two trains (rare for OG, ~77;
  ignored in v1 — physical through-running is preserved within single schedules).
- `EOF` — terminator.

**STP overlay resolution**: for each (UID, target_date), pick the schedule with
the lowest STP letter (C < N < O < P). C means cancelled — drop. Implementation
in `cif.select_schedules_for_date`.

**Train categories**: filter `CIF_train_category` — `OO` is ordinary passenger
service, `EE` is empty coach stock (no `public_*` times, gets dropped naturally
when we only keep stops with public times).

**TIPLOC → naptan join**: by station name. CIF uses heavy abbreviations
(`LIVRPL ST`, `KENTISH TN WEST`, `SHOREDTCH HGH ST`) and branch suffixes
(`CANONBURY ELL`, `BUSHEY DC`, `RICHMOND NLL`) that mark physical platform-set
within a station. `cif.normalize_tiploc_name` handles systematic patterns;
`TIPLOC_TO_TFL_NAME` overrides handle the irregulars.
