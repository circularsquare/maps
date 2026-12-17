# T-6730 plan: one long-trip factor per border, one visitors count per place

Build plan, 12-17 (planner t6730p), with all her 12-17 answers folded in (notes/T-6730.md) and the check's five fixes
(notes/T-6730-check.md). Numbers are the design round's (artifacts/trainworld/scratch/t6730, stage1-5 logs) and the
twtrips preview's (tools/gtmdview/plan-countries.json). Nothing here was run against the game.

**Goals:** none made less true. D3 ("Beaches and other attractions count as places people travel to") is watched:
today's 319 resort-factor places move to the hotel signal, and the after-check names any that end up with no
visitors. D5 is only touched in the trip explorer (L4). Track rules: 0 rows added, 0 removed (demand only).

## Simplest model and the invariant

**Invariant:** a border's trips are its stored factor times what the market would send across it with no border.
Nothing else reads the factor: domestic trips and every other border's trips stay put when it changes. A place's
visitors are one count a day, split home / abroad, added to its attraction where its hotels are.

- **One stored factor per directed country pair** (residents of A to B), 3 significant digits, multiplying the trip
  numerator. Directed because the two ways correlate 0.13 in the data. Fit is one division per pair.
- **The normalisers keep today's border weight** (`border` 0.26 x income^`border_eps`, `open_area_border` 0.5 inside
  the open area), as the weight foreign destinations compete at. Changed from the design round's constant 0.26:
  that moved domestic trips up to 20% (Serbia -20%, Pakistan -20%, Austria +27%) in countries the levels refit can't
  reach. Keeping today's weight leaves domestic trips as they are and T-6732's levels need no refit.
- **Level s = 2.74**, her number ("2.7x looks reasonable yeah"), stored, not re-derived.
- **Visitors added, not multiplied:** ground weight `a + beta x V_side`, far weight `ta + kappa x V_side`, V_side the
  part of a place's visitors from the origin's side (home or abroad). Replaces Japan's resort-town rule and the
  resort factor with one rule. Nothing simpler: a multiplier ties visitors to residents, which she ruled out.

## L1. The factor fit (pipeline and tools only)

`pipeline/border_fit.py` writes `pipeline/border_factors.json` (one owner): `factors` {"FR>MA": 4.83, ...}, `s`, and
per pair the source it was fitted to. Unit terms from `Field.normalisers(by_country=True)` at today's weight. Targets,
residents of A's legs a day to B, first that applies:
1. **Hand table** `pipeline/border_guesses.json`: the few dozen pairs with no figure, or a filled figure plainly off,
   ranked by the model's trips; each a written guess with its reason. Starts with Egypt-Libya, Tunisia-Libya,
   Iran-Afghanistan (pilgrims, migrants; GTMD 40 a day per million, model 4.9), Albania-Serbia (GTMD's crossings
   fill gives 9,740 a day per million, which looks like Kosovo counted under Serbia), and India-Pakistan both ways at
   the floor, 0.1 x the origin's median (her 12-17: open on paper, nearly shut; it is on the closed list).
2. **Closed border** (borders.json commute factor 0): the origin's median x 0.01 (her 12-17). Commutes and outings stay 0.
3. **Overnight figures on land borders:** StatCan (Canada-US), INEGI (Mexico-US), Eurostat `tour_dem_ttw` 2019 for
   every European origin (fetched once into data/raw; today only Germany's row is on hand, the rest use GTMD x 0.087).
4. **GTMD 2.0, 2019,** on pairs without a land border; one-way gaps filled from GTMD's crossings
   (`trips_s2[B,A] - vflow[B,A]`, 8,151 cells: France-Thailand's return, Morocco-France).
5. **Land border with no overnight figure:** the origin's median x 0.16 (the measured land pairs' median), capped at GTMD.
6. **Air floor** on pairs without a land border: FR24 per country pair / 1.3, split by GTMD's direction shares, minus
   each end's connecting share (Panama 0.63, Qatar 0.46, UAE 0.21).
7. **No figure:** origin's median x destination's inbound median / world median. The origin's median alone sent
   Sint Maarten's 13.4x to Poland (8,760 a day per million) and Antigua's 31.6x to Serbia.
8. **Floor** (her "in the fit"): no factor under 0.1 x its origin's median; lifts Africa's undercounted pairs and
   other borders open on paper but nearly shut.
9. **Survey pair floors:** the six international survey floors (London-Paris and five more) raise their border until met.
Then every factor x s. The twtrips preview is rebuilt from this file (`tools/gtmdview_plan.py` reads it instead of
the scratch outputs), so she sees the final Serbia and Poland rows before L3's pass.

## L2. Visitors (pipeline and tools only)

`pipeline/market_visitors.py` writes `pipeline/market_visitors.json` (one owner), replacing market_pull.py,
market_resorts.py and market_tourism.py (market_tourism.csv stays: it is the published counts).
- **Hotels:** OSM tourism=hotel and tourism=guest_house (nodes and ways) per r5 cell, read in one sweep of the
  Geofabrik extracts by `attractions_osm.py`'s reader (it already filters on `tourism`; keep these two values in a
  second output). About 2.5 h of machine time, downloads deleted as it goes (T-2667's sweep).
- **V, visitors a day:** Japan's 79 towns their published count / 365; everywhere else
  `r x max(0, H - country's hotels per resident x people)`. r is one world number, the median over the 79 towns of
  published V over their hotel excess. Checked, not fitted, on air arrivals at resort airports with no hub traffic.
- **Share from abroad f:** a hand list for the top ~50 places by V, each with a reason (Hurghada 0.95, her figure;
  Sharm, Mallorca, Antalya, Cancun, Phuket, Bali; Hakone and Atami low). Default: the country's inbound far legs over
  inbound plus domestic far legs (from L1's factors and today's market).
- **Where they land:** each r5 cell and each pack site takes its place's V by its share of the place's hotels; a
  Japanese town with no OSM hotel in its outline uses its point. Japan's `spots` and the 3 km `spot_km` go.
- kappa fitted on the field so the far term adds 2 x 0.8 x V legs a day over the world (0.8: Hakone's share from 25 km+).

## L3. The switch, with one market-only pass (sim/ and app/: the orchestrator's)

The rule reads both tables; the old resort pieces go; one pass bakes zones and rows; beta refitted after it
(T-3280's way: median of the 79 towns' own fits). Check fix 3: L1 runs before the pass, so `dep` and "elsewhere"
are baked with the final factors. A later factor change needs a market-only pass (about 2 h of machine time).

| Where | What |
|---|---|
| `pipeline/market_zones.py#normalisers#site_tourism#cell_excess#PULL` | weight unchanged; per-zone abroad parts weighted by factor / weight (`zone_ag`, `zone_at`); visitors into `a`, `ta`, `zone_tw`; resort excess goes |
| `pipeline/borders.py#long_factor#long_pair_floor#long_floor_matrix` | normaliser weight only; `border_floors` goes; trip factor read from border_factors.json |
| registry build (`market.rule`) | copies `border_factors` and `s` in; the sim and app stop importing longhaul.json (check fix 2) |
| `sim/src/demand/intercity.rs#Rule#pair_floor#border_factor#pull_gamma_of#longhaul_defaults` | `border_factors` lookup for trips; today's weight renamed the normaliser weight; pull fields go |
| `sim/src/demand/intercity/borders.rs#long_b#rule_b` | trip factor x the sandbox ratio, no cap at 1 |
| `sim/src/demand/intercity/corridor_file.rs#TripPrep::of` | nc x nc factor table; pull vectors go |
| `sim/src/demand/intercity/build.rs#*` | `dep` from `zone_ag`/`zone_at`; `zone_tw` as visitors |
| `sim/src/demand/intercity/api.rs#place_elsewhere_split` | foreign parts x factor / weight |
| `sim/src/demand/intercity/mem.rs#*`, `market.rs`, `selection.rs`, `t4632.rs`, `tests.rs` | new arrays counted; tests on the old fields rewritten |
| `app/src/game/marketRule.ts#ruleBorder#pairFloor#border#pullOf#acrossOf#borderShare#countrySums` | parity with the sim |
| `app/src/game/borderMults.ts#stepBorder#ratioOf#NO_BORDER` | factors over 1: no fallback to 1, ratio = v / own |
| `app/src/ui/inspector/CountryView.tsx#CountryView` | typed value no longer capped at 1 |
| `checks/t1148-market-rule.mjs`, `checks/market_check.py`, `tools/worker_allowlist.py` | parity, zone arrays, allowlist |
| `pipeline/longtrip_fit.py`, `longhaul_fit.py`, `purpose_fit.py`, `test_longtrip_fit.py`, `test_crossunit_borders.py`, `test_market_tourism.py` | readers of the old knobs and files |
| docs | regional.md 5.1 (border, closed, resort pieces), demand-worldwide.md "The world market's long trips" and "Resort towns", demand-market.md "Touristy zones", demand-plain.md, data-register.md (GTMD, Eurostat, StatCan, INEGI, OSM hotels), code-map.md, wiki/between-cities.md markers, DECISIONS.md (directed factor after the normalisers, s, the default and floor, visitors) |

## L4. Airport catchments in the explorer (tools only)

`tools/demandview/helper.py` and the twtrips Airports tab: a place's far trips split over airports within 150 km by
passengers x exp(-km / 50); the zone an airport lies in always takes a share, measured to the zone's land, not its
centre (DBV gives its own zone its share). Also her 12-17 twtrips ask: dots for tiny countries (Luxembourg) so they
can be clicked.

## Readers (grep, 12-17; owner in brackets)

- `border_eps`, `border`, `open_area_border` [pipeline/longhaul.json]: intercity.rs:66,91-120,245; corridor_file.rs:86;
  marketRule.ts:23,54-62,417-427,534; borders.py:83-102; market_zones.py:285,313; longtrip_fit.py:40,139-160,192-202;
  purpose_fit.py:17; registry.json (market.rule)
- `border_floors` [longhaul.json, empty]: intercity.rs:99-120,228-238; marketRule.ts:57,62,418; borders.py:72,102
- resort factor `px`, `pull_*` [market_pull.json]: intercity.rs:75-80,148-149,179-185,950; corridor_file.rs:97-101;
  marketRule.ts:55,452-456,536,571; market_zones.py:66-71,145-147,216-223,633; gtmdview_plan.py:132-147,263-269;
  market_resorts.json read at purpose_fit.py:154-187; worker_allowlist.py:55
- `zone_tw`, `tw_beta`, `spot_km` [market_tourism.json]: build.rs:286-297; intercity.rs:351-355,537-538,596-597;
  market_zones.py:72-94,639; test_market_tourism.py
- the sandbox's cap at 1: borders.rs:132; marketRule.ts:443,512; borderMults.ts:31-48; CountryView.tsx:110
- `dep` and elsewhere: build.rs:194-198,267; api.rs:179-217; mem.rs:107; market_check.py:69

## Deletes

- market_pull.py, market_pull.json, market_resorts.py, market_resorts.json, market_tourism.py (into market_visitors.py)
- `px`, `pull_gamma`, `pull_gamma_x`, `pull_off`, `pull_gamma_of`, `pullOf`, `cell_excess`, `PULL`, Japan's `spots`, `spot_km`
- `border_floors` and its fallbacks; the longhaul.json defaults compiled into the sim and app; `NO_BORDER`
- the sandbox's cap at 1 on a pair's long-trip factor (`min(1, b x)`: borders.rs once, marketRule.ts twice)

## What the player will see

Long trips abroad change country by country: from the design round, Britain about 2.2x today, the US 1.4x, Japan
0.57x, France 0.45x, Singapore 0.23x; Serbia up about 6x, Poland level. Trips at home stay as they are. Across a
closed border (the two Koreas) a trickle of long trips, 1% of the origin's usual; India-Pakistan a tenth. The country view's
Border multipliers list keeps its trips a day beside each factor (her ask; it is already there); most factors are
now above 1, up to about 180 for tourist islands. Tourist places draw far trips by their hotels: Hurghada, Sharm
and Mallorca many times more, Paris a little more; Japan's resort towns about as now, landing where their hotels
are (Kinosaki's onsen street, not Toyooka's centre). Zones full of hotels anywhere lean touristy at weekends, as
Japan's resort towns do now. In a sandbox, a factor can be typed above 1.

## Not asked for

- Should the sandbox stepper go above 1 (2, 5, 10, 20, 50, 100)? Without it, stepping up from 4.8 stays at 4.8.
- Floor at a tenth of the world median instead of the origin's? It would lift Africa as a whole, not only its odd pairs.
- In twtrips, colour after / (level x real), so an exactly fitted pair reads 1.0x?

## Edit time and derived state

Edit time: nothing per edit or preview; the nc x nc factor table is built once per composition as today (a lookup
replaces a power). Derived state: zone `dep`, "elsewhere" and the rows' near totals are baked with the factors in
the pass (owner border_fit.py's file); visitors baked into `a`, `ta`, `zone_tw` (owner market_visitors.json).

## Done when

- L1: every pair with a target at s x target within 1%; Serbia and Poland rows shown to her again from the file.
- L2: Japan's 79 towns' V equal the table; r and kappa printed; the 319 resort places listed with their V.
- L3, on the pass's output against master's in the same run: each country's domestic legs within 1%; each fitted
  pair within 5% of s x target; Hakone and Atami arrivals within 10% (32,556 and 9,511); the six survey floors met;
  cross-border flight pairs under their air count at most 7,470; no place's far pull up except by visitors.
- L4: DBV's catchment gives its own zone a share; the explorer's verdict counts printed before and after.

Done command (L3): `agent_cargo.py test --demand`; `npm run check --prefix trainworld/app`;
`node trainworld/checks/t1148-market-rule.mjs`; pytest on test_crossunit_borders.py, test_longtrip_fit.py and
the visitors test; `wiki_build.py`; `market_check.py`; `gates.mjs --change feature`. Fixtures: tests.rs's border
and closed-border tests and t4632.rs's border table cases. Tests must show: a factor change moves only its pair; a
closed pair gets median x 0.01; a sandbox value above 1 holds; visitors move only where trips end.

## Estimate and builders

Similar finished work: T-6732 (one landing plus a market pass, +410 / -1114 lines, two builder runs and an
after-check over about 14 h), T-6048 (42 min), T-4632 (46 min over two runs), T-2667's OSM sweep (2.5 h machine).
- L1 border fit: about 120 min, Opus (data correctness). Pipeline and tools only.
- L2 visitors: about 100 min plus the 2.5 h sweep, Opus. Pipeline and tools only.
- L3 switch: about 150 min plus a 1.5-2.3 h pass, Opus. Needs the trainworld orchestrator (sim/ and app/).
  If it runs over, split the app's sandbox pieces out; never split the border and visitor switches (two passes).
- L4 catchments and tiny-country dots: about 60 min, Sonnet. Tools only.
Order: L1 and L2 in parallel, then L3; L4 any time.

VERDICT: simplest
