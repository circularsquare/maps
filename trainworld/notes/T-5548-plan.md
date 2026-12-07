# T-5548 plan: no commuter cut at city lines, curves fitted to censuses (agent border-plan, 2026-12-07)

Her decision (DECISIONS 2026-12-07): no cut at city lines; each country's distance curve fitted to its travel census,
a default elsewhere; US state cut 0.23 -> 0.3; near-line fade and continuous-city list deleted; NJ/Camden counts are
not targets. Country borders keep their factors. Line numbers are master's (this tree is behind: 71 seamless rows here,
353 on master). "(est.)" marks my estimates; nothing here was run.

## Stage 1: delete the cut, the fade and the list; state cut 0.3 (one agent, code only, no solve)
- `pipeline/borders.json`: `pack_line_default` 0.5 -> 1 (or drop the key and the fallback at `joint_gravity.rs:264`),
  drop `"JP": 0.5` from `admin1_default`, `"US"` 0.23 -> 0.3; delete `domestic_taper_km`, `domestic_taper_off`, the
  `seamless` list (353 rows) and rewrite the `note`.
- `sim/src/bin/joint_gravity.rs` (1,902 lines): delete `--taper-km`, `--no-seamless`, `DEFAULT_TAPER_KM`, the taper
  build and use (240-282, 343-372), `taper_enabled`/`taper_factor`/`TaperTable`/`nearest_in_grid` (1712-1866),
  `load_seamless`/`region_index` if unused elsewhere (1867-1901), the `seamless` and `taper_km` report fields
  (903, 951-953), and their tests (1443-1640). About 350 lines go.
- Delete `pipeline/seams.py` (201), `pipeline/seam_record.py` (130), `pipeline/test_seams.py` (254); in
  `pipeline/world_run.py` the seams step, `join --reseam` and `seamless_stale` (about 100 lines at 9-10, 55,
  1642-1783, 1873-1914, 2159-2160).
- US 0.3: `pipeline/build_city.py:85` `BORDER_FACTOR_US` (also feeds `usa.py:325`); Washington keeps its own 0.45
  (`build_city.py:181`). Tests: `test_crossunit_borders.py:272-273`, `sim/src/demand/cross.rs:768-770`.
- Docs: demand-worldwide.md "Border factor" bullet, docs/zones.md seam text. Checks: `cargo test --bin joint_gravity`,
  pipeline tests. Nothing shipped moves until a pack is solved again (packs keep their solved factors).

## Stage 2: the trial switch and the measure (one agent, code only)
The trial that writes nothing exists (`--dry`, with `--report F` writing to scratch; `joint_gravity.rs:917-921`). What
Fable said is missing is a way to change a country's curve in a trial. Add `--curve-scale CC=s,..`: every solved pack
of country CC takes `decay_km x s` (power kept), written into its gravity block like `flat_km` (`:137`); the kept
value lives in a new `pipeline/commute_curves.json` (`{"JP": s, ...}`, default 1), read by every solve. One number per
country, as the 0.5 was; it scales each pack's own L, so Japan's 45 different curves keep their shapes. Note
`kernel::flat_near_km` takes `decay_km`, so check the flat near end does not move with it. Add to the report, per
country: commuters, commuters with a job in another pack of the same country, mean straight-line km (balanced plus
long layer). About 80-120 lines with tests (est.).

## Stage 3: census targets (one agent, Python, no solve; can run beside Stage 2)
`pipeline/commute_targets.py` -> `commute_targets.json`: per country, the census share of commuters whose job is in
another of our packs (census units mapped to packs), and its mean commute km where one is published. Usable today:
- Japan: 2020 census table 4 municipality flows (T-463's method, prefectures to packs, telework off). Best target.
- France: MOBPRO 2022 commune flows, on disk. Communes to packs.
- England and Wales: 2011 census WU01EW MSOA flows (2021's are lockdown, checks only).
- Germany: Pendleratlas, ten largest flows per Gemeinde only: a lower bound on the share, not a fit alone.
- Canada: 2021 flows (lockdown, low); 2016 flows not fetched (T-282). Check, don't fit.
- Mean only: China (Shanghai 10.2 km via press; CAUPD-Baidu ~45 city means not fetched, T-897), South Korea (20.4 km,
  mobile data), Brazil (Sao Paulo OD 2017), India (B-28 bands). Whether each mean is straight-line or route is unchecked.
- Default (no flows looked for): Italy, Netherlands, Spain (MITMA big-data flows found, not opened), Belgium, Austria,
  Poland, the Nordics, Scotland, NI and every tier 0 country. Fable's Italy 8% / Netherlands 11% are game shares.

## Stage 4: fit (one agent, dry trials only, then one landing of `commute_curves.json`)
Per census country: dry trials at 3-4 scales (1, 0.7, 0.5 ...), each in that country's own solve unit with neighbours
`--fixed`, interpolate s so the cross-pack share matches; mean-only countries match mean km. Japan first (about 75 min
a trial: 4-5 h), then France, Britain, Germany (Europe whole is about 5 h a solve; one unit less, est.). Default s =
median of the fitted countries. Income: untested for this. The one related test, T-314 (notes/archive T-314.md),
found the income-group median curve worse than the single world-best curve at placing commuters inside a city
(+3.9 against +1.9 points by city, +3.3 against +2.9 by country), on 7 mostly rich countries. Stage 4 tests it once:
fitted s against log GDP per head over the 8-9 countries above, leave one out; use income only if it beats the median.

## Stage 5: re-solve (one agent a group, folded with T-5549)
Japan (75 min) -> Europe (about 5 h, with T-5547's net commuting and T-5549's border check) -> China (2.4 h) -> the US
(new 0.3: `pack_gravity --border-factor 0.3` on each US pack, then the US joins; cost not measured) -> the rest of the
world (about two days of the machine). Her NYC save moves only at the US step: more commuters across the Hudson and
Delaware (PATH, NJ Transit, PATCO). Today 8.3% of New York's commutes cross a state line (8.5% counted, 23.9% with
no cut); at 0.3 about 10% (est.), PATH somewhat above today's 125,000 (est.). City-line removal does not touch the US
(two US packs in one state are one region, factor 1).

## What a player would see go wrong, and done-when
Wrong: lines between neighbouring cities (Tokyo-Gunma, Dortmund-Dusseldorf, Rotterdam-Amsterdam) crowded and city
cores emptier; 60-100 km commutes common in the trip explorer; Japan's between-metro commuters near double the census
(1.53M against 868,000 at no cut, the old trial); thin demand at city edges; Hong Kong-Shenzhen off its 595,000
(should not move: borders untouched).
Done when: grep finds no `seamless`, `taper`, `pack_line_default` in code; every census country's cross-pack share
within 1.5x of its census (TASKS goal), mean-only countries' mean km within 1.5x; Tokyo's home-square share and own
figures within 10% of today's; New York's cross-state share at 0.3 reported (no target); Stage 4's income test written
down either way.
