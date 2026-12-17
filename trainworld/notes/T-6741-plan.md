# T-6741 plan: a demand explorer (map, dials, real data, disagreements)

**Call made mid-build, 12-17 04:25 (orchestrator, answering t6741's question 1):** Put the check in your scratch folder, not trainworld/tools/ (one-off scripts never go in the tree): artifacts/trainworld/scratch/t6741/check.py, run with venv python -I by full path, importing build.py by path. Use it to verify the new ISO function only; don't write data.json from it. Leave the data.json regeneration to me: say in your report the exact command to run (tools/gtmdview/build.py ...) and I run it at landing. Piping asks into helper.py by subprocess with a hidden window is fine. Question: "GTMD build.py is under a tools subfolder outside the trusted entry points. I propose generating only the new iso2 key in data.json with a temporary trainworld/tools/t6741_check.py calling the new build.py ISO function and verifying it there, then deleting the check. Alternative leave regeneration to you. My check will also pipe asks into helper.py directly by subprocess with hidden window. OK?"

**Call made mid-build, 12-17 04:32 (orchestrator, to t6741):** The mismatch was stale files, not a model fault: your tree's registry.json and market-rows.json (and the main tree's) were the pre-T-6732 versions left in the working copy after the sync committed the new ones straight to master. I restored both to master's (HEAD) in your tree; they now carry T-6732's domestic levels, matching longhaul.json. Rerun longtrip_fit.py --check, then finish stage 1 as briefed: the helper, the map, the comparison panel and the direct pipe checks. Leave the GTMD data.json regeneration and the serve.py activation to me at landing, as you said.

Her words: notes/T-6741.md. Her 12-16 note on the dials: an approximate model is welcome if the page says plainly
that the live figures are an approximation, of what, and shows the real run's figures beside them. Planner t6741p
(Opus, 12-16). Probes, read-only: artifacts/trainworld/scratch/t6741p/ (probe.py to probe4.py, their .log files).

## Simplest model

**One engine, already written: `pipeline/longtrip_fit.py`'s `Market` and `Scenario`**, on `market_zones.Field`.
It holds master's market rows and rule, works out any place's normalisers at its centre under changed constants
(`Field.with_rule`), and gives every pair's trips by the rule (`both_ways`, `rates`); `--check` holds it to
master (every pair 1.000). T-6716 gives it the per-country levels, T-6732 the S-curve handover and the resort
factor, so it follows the rule as it changes. The explorer is a thin page over it.
- **Not the TypeScript copy** (`app/src/game/marketRule.ts`): it has the rule at the place centres but no
  normalisers (they need the world field, 4 MB plus outlines), so no dial that moves them could be live, and the
  page would pull in the game's module graph (registry, signals, borders, fares).
- **Not the Rust copy**: the normalisers are made offline in Python; the sim only reads them.
- **The game's own city view can't be reused as code.** Its pairs (`map/intercityView.ts`, `game/zoneLengths.ts`
  `farTrips`) and its trips-by-length chart (`ui/inspector/TripGraph.tsx`) read the demand workers' solved
  corridors, which need the WASM and the city packs open. The explorer shows the same place-pair figures from the
  same rows by the same rule (`place_eachway`, which `placeTrips` mirrors), and borrows the chart's look: a log km
  axis with TripGraph's ticks. Lines on the map from 10 trips a day, the game's `MIN_PAIR_TRIPS`.
- **Copies after this task:** none added. One refactor: `Scenario.rates`' inner loop becomes `Scenario.legs(i)`
  (a place's legs: partner, km, domestic or not, ground part, far part), which `rates` then uses, so the
  explorer's bands and histograms and the fit's national rates are one loop.

## Architecture

- **Where:** `tools/demandview/` (served as `twdemand` on 8800 through `python serve.py add`):
  `index.html` (plain HTML and JS, MapLibre from unpkg as flights/ does, Positron with faint labels, light);
  `helper.py` (the engine process); `prep.py` (flights to places); `real.json` (its output, about 0.5 MB, committed
  like gtmdview's data.json).
- **No new port.** maps/CLAUDE.md allows no new per-map servers, so `serve.py` gains one small generic piece beside
  its ACTIONS: `HELPERS = {"twdemand": "trainworld/tools/demandview/helper.py"}`. `POST /<name>/_ask` (X-Maps-Run
  header, as ACTIONS) sends the JSON body as one line to that helper's stdin, starting it on the first ask, and
  returns its one-line JSON answer; one ask at a time per helper (a lock); the helper lives as long as serve.py.
- **The helper** loads `Market` and `Field` once (17-22 s, measured; mostly the pull outlines, which T-6732 cuts
  to 319 resort places), then works out every place's legs at master (about 25 s on one core, measured as
  `rates()` over all 4,839 places): about 45 s to the first answer after serve.py starts, nothing after that.
  It keeps, per place, its trips by km bin (25 km to 20,000 km, edges at 50, 100, 300, 700), domestic and abroad
  by destination country, each split ground and far; and each real pair's ground and far parts. Memory about
  0.5 GB (the world field and those sums; never the full 4,839 x 4,839 matrix). At most 2 processes, no core claim.
- **Asks:** `{"places"}` once (id, name, lon, lat, country, people, departures); `{"map", dials}` (each place's
  trips both ways, elsewhere, and in stage 2 its worst verdict; about 150 KB); `{"city", id, dials}` (its pairs
  both ways, about 1.5 s measured for Paris or Tokyo, its bins, its country's rows); `{"real", dials}`
  (every real row with the model's figure and verdict).
- **Day:** everything on the average day of the year, as survey_targets counts; the footer says the game's
  default weekday is 14% lower (longer trips' day rate 1.167).

## What is live, what is approximate, what needs the offline pass

Measured on today's rule (probe4.py: four dial moves; "real" = each 6 km zone its own normalisers and each near
pair zone to zone at its own distance, the way the pass makes them; "live" = the scenario method):

| Dial | Live, how fast | How close to the real rule |
|---|---|---|
| Per-country short and long multipliers (T-6732's kR, kT: default, US, JP, BR, Europe; any country can get its own) | under 1 s, whole map | exact: they multiply after the normalisers, so only sums the helper keeps are reweighted |
| Far decay power, handover window | about 20-40 s, whole map (4,839 normalisers, 15 s on one core, then the legs) | far part within 0.1% for Tokyo, Paris, Chicago, New York, Yakutsk (far decay 0.703 to 0.80, window 300-700 to 300-600) |
| Ground decay power, ground onset | same | ground departures within 0.3-3.5% (2.37 to 2.10); a near pair off by 1% (Paris - Oise, 58 km), 0.1% (Chicago - Lake County), 6% (New York - Philadelphia, 140 km), 12% (Tokyo - Shizuoka, 156 km): big places 100-250 km apart, whose zones spread around the centres' distance |
| Border factors (general factor and income power, open area, pair floors), resort factor | same | Paris within 0.9% ground, 0.7% on its near pair (open area 0.5 to 0.7); places far from a border unmoved |

- **What the live figures approximate:** what the next market pass (2.3 h, `market_zones --full`) would give at
  those dials, place by place. The page says so in one line under the dials whenever a dial differs from the last
  run: "Estimate at city centres. The game changes only after a full market run." Every figure then shows the
  last run's value beside it (the explorer at master, which is the game's: `--check`'s 1.000), and the ratio.
- **Offline only:** the attraction's constants (`with_rule` refuses eps, TH, u_ref_people, y_us: they change the
  rows' own attraction, made from the packs' sites); anything about which zones exist; rail's share and the modes
  (the explorer shows all-mode trips only); trips within a place.
- **Lies named on the page's footer:** national bands are banded by the places' centre distance (trip_bands bands
  each zone pair at its own); trips to places with no zone (elsewhere) have no distance.
- **Later, only if she wants it:** an exact one-city mode (that city's and its neighbours' zone normalisers
  again, then `market_pack` on them in a scratch tree): about half a minute, closes the 6-12% near-pair gap.

## The real data, by kind

The marks come from the files' own fields where they exist; one table in `helper.py` for the rest.

| Kind | What it counts | Bound |
|---|---|---|
| National survey rows (`survey_targets.json` `targets`, 53) | residents' one-way trips a day by distance band; `modes`, `scope`, `purposes` per row; its card's source | the row's `bound`: `floor`, or `within` (a full estimate). Bands that start under 100 km are shown, not judged: commutes and everyday outings live there, not this rule |
| Survey pairs (`pairs`, 28, and the pair sets: Japan MLIT 199, US NextGen 1,394) | trips a day between two places, both ways; `modes` per row (all, rail, air, rail and air...) | every one a `floor` (the file says so); a row of fewer modes is a floor of the all-mode total |
| Flights (`maps/flights/routes_fr24.json`, FR24, two May days) | air passengers by airport pair, both ways, including people changing planes; airports go to the nearest place centre within 75 km (`prep.py`) | a floor of all modes after dividing by 1.3 (the sample's lean, research/trips-abroad-by-border.md); judged per place (all its airports) and per pair, except at the 50 busiest airports, where changing planes muddles it |
| GTMD 2.0, 2019 (`tools/gtmdview/data.json`, already per million residents a day; its build gains the ISO2 code) | residents of one country visiting another, overnight and same-day, all modes, by residence | a full estimate for countries whose nearest in-game places are 300 km or more apart; a ceiling for nearer pairs, whose same-day hops include short ones (notes/T-6730.md) |
| Fit board (`tools/fitboard/fit.json`) | the live game's local trips and commutes against census | listed for the country with a link to /twfit/; not this rule, never judged |

When T-6730 turns GTMD and flights into survey rows, the explorer reads those rows instead and drops its own
reading of them, so there is still one conversion.

## Disagreement

For each judged row: the model's figure under the current dials, the ratio model / real, and the verdict.
A floor breaks only when the ratio is under 1; a ceiling only when over 1; a full estimate either way, beyond 10%
(estimates carry noise both ways; a floor has a side). **Scale, by how far the ratio is from 1:** step 1 under
1.25x, step 2 1.25-2x, step 3 2-4x, step 4 over 4x. Blue ramp where the model is under the data (too few trips),
orange-red where over; four shades each, darker with the step; a met row grey. One function in the helper gives
the verdict; the page only paints the step. On the map a place's dot takes its worst step over the rows it is an
end of (pairs, its flights total); the country list sorts by worst national row. Probe2's spread shows why the
scale reaches 4x: survey pair ratios today run 0.11x to 4.1x (10th to 90th percentile).

## Screens

- **Map:** every place in market-rows.json (4,839) as a dot sized by people, grey (stage 1) or by worst step
  (stage 2). Hover: name, people, trips a day. Click: lines to its partners from 10 trips a day, width by trips;
  its real pairs as dashed lines in their step colour.
- **Search box** top left: place names from the registry; Enter flies to it and selects it.
- **Side panel** (nycriders layout, sentence case, few words): name and country; people; trips a day with places
  and elsewhere; the pairs list (place, km, trips; a real figure beside it with its kind as a small tag: survey,
  rail, air, flights; and its ratio chip); the histogram (bars per km bin, log axis; the last run's bars as an
  outline when dials differ); then its country's rows: each kind, bound ("floor", "estimate", "ceiling"), real,
  model, ratio, in its colour; then its country's top GTMD partners the same way.
- **Dials panel** (stage 3), right edge, folded by default: the T-6732 rule's numbers (the multipliers per group,
  the two decay powers, the handover's two ends, the border's general factor, income power, open area factor,
  the resort factor within and across); each with its last-run value as a tick; "Reset" and "Copy settings" (JSON
  for an agent); while working, "calculating trips" and the seconds so far.
- Every string goes to her as a list once built (tool text, so a look, not a review gate).

## A player version, later (not built now)

The pairs and histogram at the shipped rule already exist in the game: the market rows and `placeTrips` run in the
browser, so a read-only "all cities" map could be a Cities view or a wiki page with no server. Live dials for players
would need the normalisers in the browser: moving `Field.normalisers` to Rust (the one copy, run natively by the
pipeline and as WASM by the page) and shipping the world field (about 4 MB), a fold worth doing only if she wants
players to tune. The real data would need a licence check per source: GTMD is CC BY 4.0, the survey figures are
published counts, but FR24 comes from her paid plan and likely can't be redistributed.

## Stages (each lands alone; none touches app/, sim/ or the game's data)

1. **The map at today's figures** (Astra; after T-6716 lands, since it changes `Market.directed` and `Scenario`).
   `serve.py` (HELPERS, `_ask`), `pipeline/longtrip_fit.py` (`Scenario.legs`, `rates` through it),
   `tools/demandview/` (index.html, helper.py, prep.py, real.json), `tools/gtmdview/build.py` and data.json (ISO2),
   served.json through `serve.py add`, docs/code-map.md (one line each). Real rows shown with kind, bound, real,
   model and ratio, uncoloured.
   Done when: `longtrip_fit.py --check` still prints every pair 1.000 and `-m unittest pipeline/test_longtrip_fit.py`
   passes with `rates` unchanged to 1e-9 for the US, JP, FR, GB; the helper's answer equals `Scenario.pair` at master
   within 0.1% on all 1,621 pair rows, and its 1,621 rows take under 5 s (probe2 took 196 s pair by pair);
   Yakutsk, Tokyo, Paris and Chicago (`cic`) are clickable from the search box with pairs and a histogram (today:
   Yakutsk 1,750 trips a weekday with places, 19 pairs over 10 a day, most at 2,000-5,000 km; Tokyo 3,386 pairs
   over 10; Paris 1,811); the national rows of the US, Japan, France and Britain show with their bounds; Yakutsk's
   flights show beside its model figure (2,440 a day after the 1.3 cut); one screenshot.
2. **Disagreement colours** (Astra). helper.py (verdicts, steps), index.html (ramps, dot colours, country order).
   Done when: each step's colour shows on a row whose ratio the helper prints; at today's rule Britain's NTS 100 km+
   floor (0.0315 against 0.0289, 0.92x) is step 1 blue, Japan's 300 km+ floor (0.0072 against 0.0053, 0.74x) step 2
   blue, France's 100 km+ floor (0.0382 against 0.0489) grey, and Yakutsk's dot blue from its flights (about 0.84x
   on the average day). France has no 100-300 km row in survey_targets (the long-distance module's 0.0147 lives only
   in notes/T-6732-plan.md), so it can't show there. These figures move when T-6716 and T-6732 land: the check is
   the colour each row's printed ratio gives, at whatever master is then.
3. **Live dials**, after T-6732 lands. **3a** (Opus): `longtrip_fit.py`'s scenario takes every dial in the table
   above (any rule constant `Field.with_rule` allows, plus T-6732's levels and resort factor), one path; tests
   that each dial at its master value gives master exactly. **3b** (Astra): helper.py (instant path for the
   levels, the whole-map path for the rest, two processes), index.html (dials panel, estimate line, last run
   beside every figure, histogram outline). Done when: Europe's long multiplier moved answers in under 1 s and
   only Europe's domestic figures move; the far decay moved answers in under 45 s with every place changed;
   each dial back at its tick gives master within 0.1%; probe4's four cities, rerun on the T-6732 rule, stay
   within the table's figures (far 0.1%, ground departures 4%, near pairs 15%), or the table is rewritten with the
   new figures before landing; the first market pass after 3b compares the estimate saved before it against its
   output for the four cities and the 28 hand pairs (reported, not gated).

Budget per stage: typecheck not needed (no app/); one screenshot from her 8800 page each; no benchmarks.
