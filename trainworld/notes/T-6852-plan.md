# T-6852 plan: demand rules in one doc with a rules table

Planner t6852p, 12-17. Read-only pass over the 11 demand docs, docs/track-rules.md, zones.md 4-5, the code where two docs
disagreed, and every reader of the old names. Her 12-17 follow-up: "get docs files count down to as few as makes sense".

**Simplest model.** Two files: `docs/demand-rules.md` (what the game does, hers and agents') and `docs/demand-engine.md`
(how it is computed, agents only). Every rule is stated once, as a row; every number a row states is the code's.
Sources and fits go to `docs/data-register.md` (already the per-country source table) and one notes file. Docs files
for demand: **11 -> 2** (plus zones.md, which keeps zone geometry and the joint solve's pipeline but loses its demand
rules). Goals: none made less true (D1-D5 untouched; this moves text, not behaviour).

## 1. Target layout

**docs/demand-rules.md**, modelled on track-rules.md:
- Head: the principle (demand simple on purpose; one worldwide rule, a local factor only where published figures show
  a gap; a complicating factor gets an ack) and her two ceiling tests A >= 85%, B >= 50% as the targets.
- **Part A, the model** (about 70 lines, plain words, replaces demand-plain.md): the three parts she named, short trips
  (commutes, everyday, attractions), long trips between places, borders; then how each trip picks a mode (perceived
  minutes, the ratio curve, walking first), the trains' room, the calendar. One worked example (walk vs drive), "why
  rail is hard to win in the suburbs", and a words list (trip vs ride, zone 2 km, market zone 6 km, place, perceived
  minute, halving distance). Halving distances, not e-fold scales, in all prose (both are in today's docs).
- **Part B, the table.** Columns `# | Rule | Source | Code | Check`. Rule: one plain sentence, at most 30 words and one
  condition, with its number. Source: the data or "her call, date". Code: file and symbol (paths under
  `sim/src/demand/` unless `app/` or `pipeline/`). Check: tests, or `none yet`. Ids `M1...` (no clash with track's
  R/E/D). Groups:
  1. Who travels and where to: commutes (~9 rows), everyday trips (~10), attractions and airports (~5).
  2. Between cities: long trips (~8), borders (~7), commutes and outings across a zone line (~3).
  3. Calendar: periods, weekends, holidays, superholidays, touristy tilt and lean (~11), plus two small tables (day
     rates by purpose; weekday period shares). The Saturday/Sunday period-share table goes to notes (it is derived
     by `research/weekend/tables.py`).
  4. Mode choice: weights, ratio curve and fade, walking, land parts, fares, car and parking, getting to stations,
     waits and changes, ferries and buses, long-trip modes (~38).
  5. Capacity and crowding: crowd curve, rounds, left behind, the 30-minute queue (~6).
- **Part C, keeping the table** (as track's): rows change only with behaviour; the gate (section 5).
- Estimate: **about 95 rows, 250 lines, 7,000-8,000 words** (track: 118 rows, 217 lines, 5,744 words).

**docs/demand-engine.md** (agents only): demand-kernel's computing steps, demand-market, demand-views, demand-runtime,
and the computing paragraphs of the other files, under subheadings (doc_lint wants them past 150 lines). About 1,600
lines after history and duplicates go (today those parts are about 30,000 words). Why one file, not two (engine and
runtime): agents read sections, not files, and every runtime section already names kernel sections; two files only
add cross-links.

**Out of the docs:** per-country sources (the 11 country sections of demand-worldwide, demand-sources' tiers and job
sources) -> `docs/data-register.md` cells; each rule's "why it may not carry over / check" -> `notes/demand-checks.md`
keyed by row id; fits and measurements (Hakone 3,038 -> 32,556, London-Paris 30,000/day, NY 2.4M legs) -> the task
notes that already hold them, or notes/demand-measurements.md.

## 2. Every file's fate

| File | Section | -> |
|---|---|---|
| demand.md | index | delete |
| demand-plain.md | Who travels; How each trip picks a mode; Why rail is hard; Anita's two tests | Part A |
| demand-plain.md | By train, By car, Between cities, Walking (bullets) | rows (they repeat demand-mode/kernel/regional) |
| demand-plain.md | "Last updated" task list | delete (history) |
| demand-sources.md | tiers table, jobs data, US school/university/airport sources | data-register |
| demand-sources.md | cells, res-8 merge | engine (pipeline) |
| demand-sources.md | institutions, work from home, rates, draws, parks, central 20%, school 0.9, university 0.8, airport and attraction rules, 500 m cut, 40-80 km taper | rows |
| demand-sources.md | stratified samples, per-sample weighting, everyday assignment, cross-pack share | engine |
| demand-timing.md | periods, commute timing, busiest-hour factors, kinds of day, day rates, superholiday, average day | rows + 2 tables |
| demand-timing.md | weekend scaled from the weekday solve, lean/tilt columns | engine |
| demand-mode.md | ratio curve, walking rule, no propensity, fare weight, fares, walking, walk tier, boarding cost, land parts, weights, fans, driving speeds, parking, school car x2, logit scale, walk/ride to station, bounds | rows |
| demand-mode.md | fare charging mechanics, commute walk samples, fans' lies, routes rasters, interface, lookup, map's walk minutes, exp-table offsets | engine |
| demand-kernel.md | curve, borders, pull cap, 500 m cut, long commutes, first-arrival 0.75, one service on shared track, real gaps, service span, change cost, change bars, start walk, one stop ridden, merges, complexes, buildings, islands, crowd curve, rounds, left behind, queue | rows |
| demand-kernel.md | 4 km blocks, flat near end of old packs, joint balance, search, leaves, skims, SIMD pair pass, loading | engine |
| demand-runtime.md | all | engine |
| demand-market.md | lean, touristy zones, weekend tilt | rows |
| demand-market.md | the rest | engine |
| demand-views.md | all | engine |
| regional.md | intro | Part A |
| regional.md 5.1 | departures, handover, domestic levels, border factor, closed, sandbox table, resort factor, resort towns, pairs < 250 km, landmasses, elsewhere, modes, car, ferries, crossings, plane, planned wait | rows (between cities; resort pieces until T-6730 L3) |
| regional.md 5.1 | sites, zone files, normalisers, market rows, chunks, routed-drive table | engine |
| regional.md 5.2-5.3 | 8+2 stations, rides 6+2 lines, drop-off at far end | rows |
| regional.md 5.2 "Seeing them", 5.4 | engine |
| demand-worldwide.md | header | delete |
| demand-worldwide.md | Canada ... Japan (11 country sections) | data-register + notes/demand-checks.md |
| demand-worldwide.md | Homes ... Intercity (each entry) | "what the game does": delete (it is the row); "why / check": notes/demand-checks.md |
| zones.md 4, 4a, 5 | demand rules (border factors, long commutes, runtime mode choice, outings) | rows; the solve stays in zones.md |
| SPEC.md 4-5 (lines 101-229) | demand summary with numbers | one paragraph + link to Part A |

## 3. Repeats and conflicts

About 30 rules are stated in 2-5 files (long commutes 1% 50-150 km: 4; pull cap 20x: 4; ferry fans: 4; car between
cities: 4; planned 30-minute wait: 4; plane rule: 3; commute border factors: 5; sandbox border table: 3). Eleven
disagree; the reading to keep:
1. **Car ownership.** Code $2.10 a trip + $0.1365 a km (kernel.rs:367). demand-mode says $2.00 + $0.13 ("$2.90-5.25, a
   day $13"); demand-plain's walk example uses $2.00 and $0.13. Keep the code.
2. **Fare weight.** demand-plain: GDP^-0.7, India 51, China 16. demand-mode and code (`MONEY_E` 0.5, T-2670): 4.4 x
   (GDP/$90k)^-0.5, India 25, China 11.2. Keep 0.5.
3. **Commutes across a zone line** (zones.md 488-496): a logit at 0.10, `asc_rail` 0.4 plus Japan +0.5, parking 5
   minutes. Code (intercity/pass.rs:568-583): the ratio curve, `asc_rail` 0, `park_min` 7. Keep the code.
4. **Long-trip modes.** demand-mode says the market "keeps its damped logit"; regional and worldwide say power 8
   (T-5573). Keep power 8.
5. **Japan resort towns.** regional and plain: beta 13, fitted on all modes (her 12-09). worldwide: "4 people",
   "fitted under Hakone's and Atami's rail counts". Keep 13 (L3 of T-6730 replaces it anyway).
6. **Unlisted country's border.** worldwide: "takes the default 0.5". kernel and zones: national 0.05, regions 1. Keep 0.05/1.
7. **The trains' room.** demand-mode: capped at crush "in the busiest hour" (T-1070). kernel and plain: the 30-minute
   queue (T-1255). Keep the queue.
8. **Buses.** demand-mode: "Buses are out of scope". Bus lines are modelled (T-1464). Delete.
9. **Commutes at the weekend.** regional and zones: 0.30 of a weekday. purpose.rs and timing: Saturday 0.37, Sunday
   0.24. Keep per day. Same for long trips: regional's 1.58 against 1.69 / 1.48.
10. **Attraction count.** plain: 12,700; sources: 13,300 Wikidata + 18,500 OSM. A count is data: data-register only.
11. **Everyday reach** in two units: e-fold scales (sources: 1.0/1.4/2.0/3.5/20 km) and halving distances (plain:
    0.7/1.0/1.4/2.4/14). Both right; rows use halving.

Model repeats to flag, not doc fixes (follow-ups only if worth it): the local car's road is straight x routed x 1.074
inside a pack but 1.25 x straight x ratio across a zone line; a station's far-zone rows count commuters at the long
trips' weekend factor (demand-market "known approximation", T-296). Stale code comments: api.rs:45 calls the rail
propensity "fitted on six cities" (it is 0).

## 4. Readers to change

- **CLAUDE.md** 76 (demand.md index), 85 (Files row for demand-plain), 221 ("updates docs/demand-worldwide.md"): all
  become "a demand rule change edits its row in docs/demand-rules.md (Part A if the shape changes)".
- **SPEC.md** 18, 19, 86, 91, 99, 105, 177, 186, 189, 191, 196, 221, 326. **TASKS.md** 16.
- **wiki** "Exact rule:" lines (wiki_build.py `check_headings` fails the build if a named heading is gone, so these
  change in the same landing as their heading): between-cities 33, driving 22, ferries 19, full-trains 19,
  how-people-choose 21, parking 17, perceived-minutes 23, rush-hours 23, station-buildings 19, station-upgrades 17,
  waiting-and-changing 27, walking-to-stations 15, who-travels 19. Then rebuild wiki/read (never hand-edited). The
  `{{path:CONST}}` markers point at code and are unaffected.
- **docs**: adding-a-city-by-hand 125, 188, 292; adding-a-country 336; architecture 539, 547, 554, 568, 593, 1135;
  code-tour 45; data-register 17-18, 35, 267, 322, 436, 451; track-and-service 506, 838, 990, 1000, 1067, 1070, 1813,
  2238, 2675, 2766, 2805, 2925, 2940, 2952, 2976, 3083, 3175, 3370; ui-demand-views 17, 39, 42, 157, 282, 394;
  ui-inspectors 99, 963, 1103, 1191; ui-map 694, 1075; ui-panels 216, 249, 365, 772, 1917; world 278; world-run 739;
  zones 322, 383, 405, 426, 493, 559, 666, 669, 758, 767, 780.
- **app/src** comments: game/attractions.ts 1, days.ts 1, demand.ts 375, marketRule.ts 2, trip.ts 1,
  ui/inspector/TripInspector.tsx 94, workers/demandClusters.ts 5, demandFocus.ts 2, demandSums.ts 557.
- **sim/src** comments: bin/pack_walk.rs 10, demand/api.rs 45, border_slice.rs 1, days.rs 1, intercity.rs 3,
  intercity/drives.rs 1, kernel/fans.rs 4, kernel/gravity.rs 754 and 1056, purpose.rs 101, routes.rs 1, trip.rs 8,
  track/span.rs 1, track/span/gaps.rs 1. Point at row ids (`docs/demand-rules.md M12`), which survive heading edits.
- **pipeline** comments: attractions_json.py 1, attractions_osm.py 2, canada.py 5 and 31, market_drives.py 1,
  market_pull.json 4, market_tourism.json 1, market_tourism.py 15, market_zones.py 73, merge_cells.py 332,
  net_commuting.json 2, nocar.py 1, purpose_fit.py 609, routes.py 32.
- **notes/T-6730-plan.md 114** (L3's docs list): becomes the between-cities rows.
- notes/ (about 300 old mentions) and research/ stay: history.
- No tool or check reads these docs' text today. The test-pointer gate (gates.mjs 173-178, track-rules.mjs 173-205)
  wants new non-track tests to name `docs/<file>.md "<Heading>"`; it checks only new tests, so old pointers would go
  stale quietly. None of today's sim test comments point at demand headings.

## 5. Complexity count and where it is checked

Track's count: `checks/track-rules.mjs` (`parseDoc` rows, `wordCount`, `rowIssues`: 30 words, one sentence, one
condition, at most 5 tests; `brokenLinks`: Code and Check symbols exist), run by `checks/gates.mjs`
`trackRulesGate` on any sim/app/doc change, and `ruleChanges` (called from agent-tree.mjs at landing) prints "Tell
Anita ... grew from X to Y words". Demand gets the same by parameterising that script: `--file docs/demand-rules.md`
(already accepted), an id prefix `M`, the third column read as Source (no kind check), Code paths rooted at
`sim/src/demand/`. Gated on changes under `sim/src/demand/`, `pipeline/` and the doc; the landing line reports demand
rows and words beside track's. The pointer gate also accepts `docs/demand-rules.md M12`. No "every new test named in a
row" rule for demand: too many demand tests are figures, and that check would not earn its load. Baseline after L4:
about 95 rows, 7,500 words.

## 6. Landings (each one landing, at most about 90 minutes, in order)

Each landing deletes the files it empties and fixes their readers in the same commit (the wiki build forces this).
1. **Engine doc** (Neon, ~60 min): demand-engine.md from demand-runtime, -kernel's computing steps, -market, -views,
   moved under subheadings with history and duplicates cut, no rule text rewritten; deletes demand-runtime,
   -market, -views; readers of those three.
2. **Rules page, Part A + Who travels + Calendar** (Opus, ~90 min): demand-rules.md Part A, groups 1 and 3, each
   number read against code (conflicts 1, 2, 9, 10, 11 settled the code's way); demand-sources, demand-timing,
   demand-plain and demand.md emptied into rows, engine and data-register and deleted; SPEC 4 shrunk; CLAUDE.md 76,
   85, 221; wiki who-travels, rush-hours, perceived-minutes.
3. **Mode choice + Capacity** (Opus, ~90 min): groups 4-5 (minus long-trip modes); demand-mode and demand-kernel
   emptied and deleted; worldwide's Mode choice, Other purposes, Timing, Network sections cut to notes/demand-checks.md
   (conflicts 4 local half, 7, 8); the other ten wiki lines.
4. **Between cities** (Opus, ~90 min), **after T-6730 L3**: group 2 from regional.md, zones.md 4/4a/5 and
   worldwide's Intercity, written as the rule L3 lands (conflicts 3, 5, 6); deletes regional.md; country sections ->
   data-register, then demand-worldwide.md deleted; SPEC 5; wiki between-cities.
5. **The gate** (Astra, tooling, ~45 min): section 5's checker change; demand-rules.md's Code/Check links made to pass.

Between cities lands after T-6730 L3, not with it: L3 rewrites the long-trip and border rules (one factor per
border, visitors instead of the resort factor, closed borders no longer 0), and her 12-17 replies are still moving it
(an added level instead of x2.74, a floor against each country's median, closed borders at 10%, bridges and tunnels
as land borders). Rows written now would be rewritten within days. Until L4, demand-rules.md's Between cities heading
says the rules are in regional.md 5.1. If L3 starts after landing 2, its builder writes into demand-rules.md's
heading block instead of regional.md (change plan line 114 then).

## 7. Builders and time

docs/orchestrator.md "Current settings" names no docs builder. Spec writing where a wrong number would sit quietly is
the "plans and specs" row, so Opus for landings 2-4; landing 1 is a mechanical move (Neon); landing 5 is tooling
(Astra). About **375 minutes** of agent time in all (60 + 90 + 90 + 90 + 45), plus a Neon close check each.

VERDICT: simplest. Two files is the floor: merging the engine into the rules page would bury her table under 1,600
lines of worker detail, and keeping engine and runtime apart adds only cross-links.
