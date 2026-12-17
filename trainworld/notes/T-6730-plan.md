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
- **Visitors added, not multiplied, stored once and split by side at use.** Each zone file carries `zone_v` (visitors
  a day landing in that zone, by its hotels; replaces `zone_tw` and `tw_beta`) and `v_abroad` (its place's share from
  abroad, f). build.rs bakes three weights per zone and place: `a` = people + beta x V(1-f) (ground trips are nearly
  all inside one country, so the ground part sees the home share only), `ta` = far people + kappa x V(1-f) for home
  origins, `tx` = far people + kappa x V f for foreign origins. Every far pair reads `ta` when both ends share a
  country, else `tx`, through one helper (`Market::far_attr`). The resort `pull` slot on each pair goes. Replaces
  Japan's resort-town rule and the resort factor with one rule. Nothing simpler: a multiplier ties visitors to
  residents, which she ruled out, and a single `ta` would send Hurghada's foreign visitors to Egyptians.

## L1. The factor fit (pipeline and tools only)

`pipeline/border_fit.py` writes `pipeline/border_factors.json` (one owner): `factors` {"FR>MA": 4.83, ...}, `s`, and
per pair the source it was fitted to. Unit terms from `Field.normalisers(by_country=True)` at today's weight. Targets,
residents of A's legs a day to B, first that applies:
1. **Hand table** `pipeline/border_targets.json` (also holds rule 3's StatCan and INEGI figures with their sources): the few dozen pairs with no figure, or a filled figure plainly off,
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

L1 files: `pipeline/border_fit.py#*` (new), `pipeline/border_factors.json#*` (new, written by it),
`pipeline/border_targets.json#*` (new), `pipeline/test_border_fit.py#*` (new: the rules' order, closed at x 0.01,
the floor, the two-sided default), `tools/gtmdview_plan.py#countries#main`, `tools/gtmdview/plan-countries.json#*`,
`tools/worker_allowlist.py#*`, `docs/data-register.md#*` (GTMD, Eurostat, StatCan, INEGI cells).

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
- Output per place: V, f, and its r5 cells' and pack sites' shares of V. Nothing in the game reads it until L3.

L2 files: `pipeline/attractions_osm.py#scan#harvest#_harvest#main` (hotels kept in a second output),
`pipeline/market_visitors.py#*` (new), `pipeline/market_visitors.json#*` (new), `pipeline/test_market_visitors.py#*`
(new: Japan's towns keep their published V, the excess is 0 at the country's rate, shares sum to 1 per place),
`tools/gtmdview_plan.py#places_json`, `tools/gtmdview/plan-places.json#*`, `tools/worker_allowlist.py#*`,
`docs/data-register.md#*` (OSM hotels).

## L3. The switch, with one market-only pass (sim/ and app/: the orchestrator's)

The rule reads both tables; the old resort pieces go; one pass bakes zones and rows; beta refitted after it
(T-3280's way: median of the 79 towns' own fits). Check fix 3: L1 runs before the pass, so `dep` and "elsewhere"
are baked with the final factors. A later factor change needs a market-only pass (about 2 h of machine time).

| Where | What |
|---|---|
Closed borders: the factor table holds them (median x 0.01), so every runtime "closed means 0 long trips" goes;
commutes and outings across them stay 0. Every file:line reader is in notes/T-6730-readers.md.

| Where | What |
|---|---|
| `pipeline/market_zones.py#Field#normalisers#site_tourism#cell_excess#PULL#TOURISM` | weight unchanged; per-zone abroad parts by factor / weight (`zone_ag`, `zone_at`); r5 cells carry home and abroad visitors, foreign cells counted at `tx`; `zone_v`, `v_abroad` written; resort excess goes |
| `pipeline/borders.py#long_factor#long_pair_floor#long_floor_matrix` | normaliser weight only; closed returns the table's factor, not 0; `border_floors` goes |
| registry build (`market.rule`) | copies `border_factors`, `s`, beta and kappa in; sim and app stop importing longhaul.json |
| `sim/src/demand/intercity.rs#Rule#ZoneRaw#Place#pair_floor#border_factor#pull_gamma_of#longhaul_defaults#pair_rule` | factor lookup for trips; today's weight named the normaliser weight; `zone_v`, `v_abroad`, `tx`; pull fields and `PairRule.pull` go |
| `sim/src/demand/intercity/borders.rs#Borders::of#long_b#rule_b` | no closed -> 0 on long trips; factor x sandbox ratio, no cap at 1 |
| `sim/src/demand/intercity/build.rs#*` | `a`, `ta`, `tx` baked from `zone_v`; `dep` from `zone_ag`/`zone_at`; touristiness from `zone_v` x 365; `Row` gains `tx` |
| `sim/src/demand/intercity/market.rs#*`, `selection.rs#*`, `corridor_file.rs#TripPrep::of#trip`, `api.rs#place_elsewhere_split` | far pairs read `far_attr`; selection's summed incoming far trips split by side (8 sums to 10); elsewhere's foreign parts x factor / weight |
| `sim/src/demand/intercity/mem.rs#*`, `tests.rs#*`, `t4632.rs#*` | new arrays counted; closed-border and resort tests rewritten (closed: long trips at median x 0.01, commutes 0) |
| `app/src/game/marketRule.ts#MarketRow#ruleBorder#pairFloor#borderX#border#pullOf#directed#acrossOf#borderShare#countrySums` | parity: `tx`, no closed -> 0 in `borderX`, no cap at 1 |
| `app/src/game/borderMults.ts#ownFactor#stepBorder#ratioOf#NO_BORDER` | closed pairs' own factor is the rule's; factors over 1 |
| `app/src/ui/inspector/CountryView.tsx#CountryView` | typed value no longer capped at 1 |
| `checks/t1148-market-rule.mjs`, `checks/market_check.py`, `tools/worker_allowlist.py`, `tools/gtmdview_plan.py`, `tools/gtmdview/index.html` | parity, zone arrays, allowlist, `pull_off` gone from the Visitors tab |
| `pipeline/longtrip_fit.py#place_tour#Market#tables#directed`, `longhaul_fit.py`, `purpose_fit.py`, `test_longtrip_fit.py`, `test_crossunit_borders.py`, `test_market_tourism.py` (becomes the visitors test) | `tx` column, closed and floor tables go, visitors from market_visitors.json |
| docs, wiki | regional.md 5.1, demand-worldwide.md "The world market's long trips" and "Resort towns", demand-market.md "Touristy zones", demand-plain.md, data-register.md, code-map.md, wiki/between-cities.md (its market_pull, market_tourism and longhaul markers), DECISIONS.md |

## L4. Airport catchments in the explorer (tools only)

`tools/demandview/helper.py` and the twtrips Airports tab: a place's far trips split over airports within 150 km by
passengers x exp(-km / 50); the zone an airport lies in always takes a share, measured to the zone's land, not its
centre (DBV gives its own zone its share). (Tiny-country dots are T-6841's.)

## Deletes

- market_pull.py, market_pull.json, market_resorts.py, market_resorts.json, market_tourism.py, market_tourism.json
  (all into market_visitors.py and its .json; market_tourism.csv stays as the published counts)
- `px`, `pull_gamma`, `pull_gamma_x`, `pull_off`, `pull_gamma_of`, `pullOf`, `PairRule.pull`, `cell_excess`, `PULL`,
  `TOURISM`, `zone_tw`, `tw_beta`, Japan's `spots`, `spot_km`
- `border_floors` and its fallbacks; the longhaul.json defaults compiled into the sim and app; `NO_BORDER`
- every "closed means 0 long trips": `Borders::of`, `borderX`, `ownFactor`, `long_factor`, longtrip_fit's `closed` table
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
the pass (owner border_fit.py's file); visitors stored once as `zone_v` and `v_abroad` (owner market_visitors.json),
baked into `a`, `ta`, `tx` at build. One added array per zone and per place (`tx`); `zone_tw` goes.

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
- L4 catchments: about 45 min, Sonnet. Tools only.
Order: L1 and L2 in parallel, then L3; L4 any time.

VERDICT: simplest
