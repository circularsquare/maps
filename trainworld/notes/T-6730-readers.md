# T-6730 readers (grep on master, 12-17; owner in brackets)

Every place that reads something the plan (notes/T-6730-plan.md) moves, shares or deletes. Line numbers as found.

- `border`, `border_eps`, `open_area_border` [pipeline/longhaul.json; stays as the normalisers' weight]: intercity.rs:66,91-120,245;
  corridor_file.rs:86; marketRule.ts:23,54-62,417-427,534; borders.py:83-102; market_zones.py:285,313;
  longtrip_fit.py:40,139-165,192-202; purpose_fit.py:17; registry.json (market.rule)
- `border_floors` [longhaul.json, empty; goes]: intercity.rs:99-120,165,228-238; marketRule.ts:57,62,418; borders.py:72,102;
  longtrip_fit.py:139-142; test_longtrip_fit.py
- closed means 0 long trips [goes; commutes stay 0]: borders.rs:100-104 (`Borders::of`); marketRule.ts:438 (`borderX`);
  borderMults.ts:28 (`ownFactor`); borders.py:89-90 (`long_factor`); longtrip_fit.py:143,161 (`tables`, `directed`);
  tests.rs:955-970 (FI|RU long trips 0); t4632.rs:1-2 and its closed cases
- resort factor `px`, `pull_gamma`, `pull_gamma_x`, `pull_off` [market_pull.json; goes]: intercity.rs:75-80,148-149,179-185,950;
  corridor_file.rs:97-101; marketRule.ts:55,452-456,462,536,571,578; market_zones.py:66-71,145-147,216-223,633;
  longtrip_fit.py:122,139-145,162-173; test_longtrip_fit.py:24,88,124; gtmdview_plan.py:132-147,263-269,276;
  tools/gtmdview/index.html:467 (`air.pull_off`); worker_allowlist.py:55; wiki/between-cities.md:7
- `PairRule.pull` [goes]: selection.rs:1296-1297,1336-1337; market.rs, borders.rs:187-222, api.rs:162 (each `directed_by`
  caller passing `r.pull`)
- `market_resorts.json` [goes]: market_pull.py; market_resorts.py; purpose_fit.py:25,154-187
- `market_tourism.json` (`towns`, `beta`, `spots`, `spot_km`) [goes; market_tourism.csv stays]: market_zones.py:72-94,639;
  purpose_fit.py:25,154,186,766; test_market_tourism.py; worker_allowlist.py:56 (`market_tourism.py`);
  wiki/between-cities.md:9 (`{{pipeline/market_tourism.json:beta|0}}`)
- `zone_tw`, `tw_beta` [become `zone_v`, raw visitors a day]: build.rs:286-297; intercity.rs:351-355,537-538,596-597;
  longtrip_fit.py:84,102-103; tests.rs:782-826; market_zones.py (writer)
- far attraction `ta` [gains `tx` beside it]: api.rs:162; borders.rs:187,201,212,222; build.rs:262,405,422,447,896;
  corridor_file.rs:165; market.rs:65,72,393,405,411,425,442,453,691-692,769-770; selection.rs:1298,1336-1348;
  marketRule.ts:36,462,578; longtrip_fit.py:122,173; market_zones.py:257-258 (`Field`)
- the sandbox's cap at 1: borders.rs:132; marketRule.ts:443,512; borderMults.ts:31-48; CountryView.tsx:110
- `dep` and elsewhere: build.rs:194-198,267; api.rs:179-217; mem.rs:107; market_check.py:69
