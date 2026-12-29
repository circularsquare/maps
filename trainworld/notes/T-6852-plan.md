# T-6852 plan: demand rules in one doc with a rules table

**Call made mid-build, 12-29 06:31 (orchestrator, to t6852):** Opus read both old files against the new ones and the code: artifacts/trainworld/review/t6852-3a-opus.md in the main folder. Mend FIX 1 to 8 as each says; check each against the code line it names before you write it. demand-market.md may be touched for point 6. Add research/post-framing.md:140 to your list for the later pass, and the stale comment at sim/src/demand/api/service.rs:291. The two likely code bugs stay out of this landing. Then wiki check, docs lint and gates again, and report: this landing is complete, so end with 'Fate: left: 3b, the Rust comment pass, landings 4 and 5'.

**Call made mid-build, 12-29 07:33 (orchestrator, to t6852b):** Opus reviewed 3b against the old file: 4 fixes, in your tree's trainworld/notes/T-6852-review-3b.md (delete that copy before you report). First rebase onto today's master: node trainworld/checks/agent-tree.mjs rebase t6852b. T-1258 landed meanwhile (missing hospital beds are shared by population): keep master's M30 row, its medical sentence in SPEC.md section 4 and its China paragraph, and move the medical rule it added to demand-worldwide.md into its new home. Then make all four fixes as written, with item 1 read against pipeline/enrich_medical.py on master. T-315 may land too (US universities: enrich_universities.py, tier0.py, usa.py and perhaps docs): if it is on master when you rebase, carry its doc text over the same way. No link to a removed heading may remain (grep demand-worldwide.md#). Then gates, docs gates, wiki check, and report in ten lines, ending with your Fate line.

**Call made mid-build, 12-29 07:36 (orchestrator, to t6852b):** T-315 is on master now too (5e1bada7a): if your rebase was before it, rebase once more and carry over any demand-worldwide.md text it changed.

Planner t6852p, 12-17; Neon's check (notes/T-6852-check.md, pass with fixes) folded in. Read-only pass over the 11 demand docs, docs/track-rules.md, zones.md 4-5, the code where two docs
disagreed, and every reader of the old names. Her 12-17 follow-up: "get docs files count down to as few as makes sense".

**Simplest model.** Two files: `docs/demand-rules.md` (what the game does, hers and agents') and `docs/demand-engine.md`
(how it is computed, agents only). Every rule is stated once, as a row; every number a row states is the code's.
Sources and fits go to `docs/data-register.md` (already the per-country source table) and one notes file. Docs files
for demand: **11 -> 2** (plus zones.md, which keeps zone geometry and the joint solve's pipeline but loses its demand
rules). Goals: none made less true (D1-D5 untouched; this moves text, not behaviour).

## Where it stands, 12-28 (wins over the text below)

Read against today's docs, for the next landing only. Landings 3 to 5 keep their text and get the same look before they start.

- **Landing 1 as written here never landed.** `docs/demand-engine.md` is in no commit, and demand-runtime, demand-market and demand-views are all there. What came in since is other work: demand-plain.md went into the wiki (T-7700),
  demand-worldwide and demand-runtime were shortened (T-7697). TASKS.md says "Landing 1 is in"; that line needs correcting.
- **No demand-engine.md.** `docs/demand-runtime.md` already is the doc for how demand is computed. Computing text goes there, so nothing is moved only for its file name. Read "demand-engine.md" below as "demand-runtime.md".
- **No Part A.** The wiki says it in plain words, with figures from the code. The rules page starts with the principles that are at the top of `docs/demand.md` and a link to `wiki/index.md` "People and their trips".
- Docs with demand in them: 10 today (demand, sources, timing, mode, kernel, runtime, market, views, worldwide, regional), 8 after this landing.
- Conflicts 2, 9 and 10 are gone: demand-plain is deleted, and zones.md has the weekend's 0.37 and 0.24 (T-8069). Conflict 11 stands: rows say how far it takes for the chance to halve.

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
  zones 322, 383, 405, 426, 490, 493, 559, 666, 669, 758, 767, 780 (490 and 493 sit in the section landing 4 moves).
- **app/src** comments: game/attractions.ts 1, days.ts 1, demand.ts 375, marketRule.ts 2, trip.ts 1,
  ui/inspector/TripInspector.tsx 94, workers/demandClusters.ts 5, demandFocus.ts 2, demandSums.ts 557.
- **sim/src** comments: bin/pack_walk.rs 10, demand/api.rs 45, kernel.rs 916, border_slice.rs 1, days.rs 1, intercity.rs 3,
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
Anita ... grew from X to Y words". Demand gets the same by parameterising that script, one table of the two pages
(file, id prefix, third column's meaning, code root): `--file docs/demand-rules.md` is already accepted; what is
hardcoded to track today and must take the page as an argument:
- `rowId` (`[RED]\d+`), `rowIssues`' kind check (demand's third column is Source: no kind check);
- `resolveFile` (bare names go to `sim/src/track/`; demand's to `sim/src/demand/`, plus a `pipeline/` branch) and
  `tokens` (file tokens match only `.rs|.mjs|.ts|.tsx`; add `.py` and `.json`);
- `ruleChanges`' message text ("docs/track-rules.md grew from");
- agent-tree.mjs `TRACK_RULES` (line 997) and its three users: the row-keyed merge (468), `ruleChanges`' read
  (999-1000) and the landing notice (1087-1091). Each becomes a loop over the two pages.
- gates.mjs `trackRulesGate` (155-180): run per page; demand's on changes under `sim/src/demand/`, `pipeline/` and
  its doc; the summary line shows both counts.
- the pointer gate (`rulePointer`, `pointsToHeading`) also accepts `docs/demand-rules.md M12`.

No "every new test named in a row" rule for demand: too many demand tests are figures, and that check would not earn
its load. Baseline after landing 4: about 95 rows, 7,500 words.

## 6. Landings (each one landing, at most about 90 minutes, in order)

**One rule for every landing:** a reader (wiki "Exact rule:" line, doc link, code comment) is repointed in the
landing that empties the heading or deletes the file it names, never later; a wiki line naming several docs is
rewritten part by part as each part moves. Headings a wiki line names that a landing does not empty stay as they are
(landing 1 leaves demand-kernel.md's "Gravity between zones", "Access and station-to-station times" and "Loading and
crowding" in place). demand-rules.md's group headings, fixed from landing 2 on and named by the wiki: "Who travels
and where to", "Between cities", "Calendar", "Mode choice", "Capacity and crowding".

**Done commands, landings 1-4:** `node trainworld/checks/gates.mjs --change docs`;
`venv/Scripts/python.exe trainworld/tools/wiki_build.py` then `... wiki_build.py --check` (rebuilds wiki/read, then
checks every Exact rule heading); `venv/Scripts/python.exe trainworld/checks/doc_lint.py --base <into>`; and a Grep
over trainworld/ (notes/, research/ and ARCHIVE*.md left out) for the names of the files the landing deleted: no hits.
**Landing 5:** `node trainworld/checks/gates.mjs --change tooling`;
`node trainworld/checks/track-rules.mjs --file trainworld/docs/demand-rules.md`;
`node --test trainworld/checks/track-rules.test.mjs trainworld/checks/gates.test.mjs trainworld/checks/landings.test.mjs`.

**1. Engine doc** (Neon, ~60 min). demand-engine.md from demand-runtime, demand-market (minus lean and touristy
zones, left in place for landing 2), demand-views and demand-kernel's computing steps (search, leaves, skims, pair
pass, loading, joint balance, 4 km blocks, old flat near end), under subheadings, history and duplicates cut, no rule
text rewritten. Deletes demand-runtime, demand-views; demand-market only if nothing is left (else landing 2).
Production files: `docs/demand-engine.md#*` (new), `docs/demand-runtime.md#*`, `docs/demand-market.md#*`,
`docs/demand-views.md#*`, `docs/demand-kernel.md#Gravity between zones#Access and station-to-station times#Mode choice per subzone pair#Loading and crowding`,
`docs/demand.md#*` (index rows), `SPEC.md#3. World, zones and cities` (86), `docs/architecture.md#*` (539, 547, 554,
593, 1135), `docs/ui-demand-views.md#*` (17, 157, 282), `docs/ui-inspectors.md#*` (1103, 1191), `docs/ui-map.md#*`
(1075), `docs/ui-panels.md#*` (216, 249, 772, 1917), `docs/track-and-service.md#*` (2925), `docs/zones.md#*` (666,
669, 767, 780), comments `app/src/game/demand.ts` 375, `app/src/game/trip.ts` 1, `app/src/workers/demandFocus.ts` 2,
`app/src/workers/demandClusters.ts` 5, `sim/src/demand/trip.rs` 8. No wiki line names these files.

**2. Rules page: who travels, and the calendar** (Opus, about 90 min; the next landing). Rewritten 12-28.

*Result:* `docs/demand-rules.md` holds every rule on who travels, where to and on which day, once, as a row. demand.md, demand-sources.md and demand-timing.md are deleted.

1. **`docs/demand-rules.md`**, new, laid out as `track-rules.md`: the principles, moved word for word from `docs/demand.md`; the words the rows use; the table (`# | Rule | Source | Code | Check`, ids `M1...`); how the table is kept; and a list of
   the other demand docs, one line each, from demand.md's table. Two groups with rows, "Who travels and where to" (about 24) and "Calendar" (about 11, with three tables: weekday shares by period, day rates by purpose, weekend shares by period). No headings yet for groups
   without rows: each comes with its landing.
2. **Read each number in the code, not in the doc**: `demand/purpose.rs` `TABLE`, `demand/days.rs`, `shared/mod.rs` `PERIOD_HOURS` and `PEAK_HOUR_FACTOR`, `kernel::PULL_CAP`, `everyday::CENTRAL_SHARE`, `lengths::MIN_TRIP_KM`. I compared the day
   rates and both share tables with `purpose.rs`: they agree. Where a doc and the code disagree, the row says what the code does, and the report lists it.
3. **demand-sources.md**: rules to rows. The cells and how they are merged go to demand-runtime.md, under one heading "The cells". Where the United States' schools, universities, airports and institutions come from goes to `data-register.md`, as a section "The United States' sources" at its end (its line 18
   sends readers to demand-sources.md for that today).
4. **demand-timing.md**: rules and the tables to rows; how a weekend is scaled from the weekday's solve, and the columns for lean and touristy pairs, to demand-runtime.md under "Kinds of day".
5. **demand-kernel.md "Gravity between zones"**: its rules (reach, borders inside and outside a country, trips under 500 m, the pull cap) become rows and leave the text; the balancing, the 4 km blocks and the old flat near end stay. The heading stays too: the wiki and three tests in `joint_balance.rs` name it.
6. **demand-market.md isn't touched, but for its first line's link.** Lean, touristy zones and the holiday share are about trips between cities: landing 4. The calendar's rows name its two headings.
7. **Every reader below points at the new page in this landing**, at a row id where it means one rule. The first line of kernel, mode, runtime, views and market links to demand-rules.md. Five Rust comments name demand.md or demand-timing.md: `demand/api.rs` 45, `days.rs` 1, `routes.rs` 1, `trip.rs` 9, `bin/pack_walk.rs` 10.
   They change no code but would rebuild the sim, so they go in with the next sim landing, as T-8069's did: the report gives the lines, old and new.
8. `CLAUDE.md`: line 45's index and line 145's "Principles" name demand-rules.md. The sentence "A demand rule change updates docs/demand-worldwide.md, and the wiki page" becomes "edits its row here, and the wiki page". SPEC.md 18, 99, 177 and 191 get the new links; its text isn't shortened here.

*Cut, don't move:* task history, old values and what was tried before. A measurement worth keeping goes to `notes/demand-measurements.md`.

*Beside other work:* not at the same time as T-7697's row C (demand-worldwide's country sections).

*Stop and report if* a rule in these docs has no code behind it, or two rows can't both be true in the code: that is a finding for the world lead, not a wording to choose.

*Done:* the commands above for landings 1 to 4, and `git grep -n "demand-sources\|demand-timing\|demand\.md" -- trainworld ':!trainworld/notes' ':!trainworld/research' ':!trainworld/ARCHIVE*'`: only the Rust comments are left. The report gives the table's rows and words.

**3. Mode choice and Capacity** (Opus, ~90 min). Groups 4 and 5 (long-trip modes wait for landing 4). Empties and
deletes demand-mode and demand-kernel; worldwide's Homes, Commute flows, Mode choice, Other purposes, Timing and
Network sections: their "what the game does" text deleted, their "why / check" text to `notes/demand-checks.md` by row
id (worldwide keeps its header, country and Intercity sections). Conflicts 4 (local half), 7, 8.
Production files: `docs/demand-rules.md#Mode choice#Capacity and crowding`, `docs/demand-mode.md#*`,
`docs/demand-kernel.md#*`, `docs/demand-engine.md#*`, `docs/demand-worldwide.md#Homes#Commute flows#Mode choice#Other purposes#Network and stations`,
`notes/demand-checks.md#*` (new), `SPEC.md#6. Building and running` (221, 326), `docs/track-and-service.md#*` (990,
1000, 1067, 1070, 1813, 2238, 2675, 2805, 2952, 2976, 3083, 3175, 3370), `docs/ui-demand-views.md#*` (39, 42),
`docs/ui-inspectors.md#*` (963), `docs/ui-map.md#*` (694), `docs/data-register.md#*` (267), wiki (the demand-mode and
demand-kernel parts only; regional parts stay): `wiki/perceived-minutes.md`, `wiki/driving.md`,
`wiki/how-people-choose.md`, `wiki/walking-to-stations.md`, `wiki/waiting-and-changing.md`, `wiki/full-trains.md`,
`wiki/station-buildings.md`, `wiki/station-upgrades.md`, `wiki/ferries.md`, `wiki/parking.md`; comments
`sim/src/demand/kernel.rs` 916, `sim/src/demand/kernel/fans.rs` 4, `sim/src/demand/purpose.rs` 101,
`sim/src/demand/api.rs` 45 (also drop "fitted on six cities": it is 0), `sim/src/demand/routes.rs` 1,
`sim/src/bin/pack_walk.rs` 10, `sim/src/track/span.rs` 1, `sim/src/track/span/gaps.rs` 1, `pipeline/nocar.py` 1,
`pipeline/routes.py` 32; then `wiki/read/*` rebuilt.

**4. Between cities** (Opus, ~90 min), **after T-6730 L3**. Group 2 from regional.md, zones.md 4, 4a and 5's demand
rules and worldwide's Intercity, written as L3 left the code (conflicts 3, 4's long half, 5, 6); deletes regional.md;
country sections to data-register cells and notes/demand-checks.md; deletes demand-worldwide.md. zones.md keeps the
joint solve's pipeline; its stale runtime paragraph (488-496) goes.
Production files: `docs/demand-rules.md#Between cities#Mode choice`, `docs/regional.md#*`, `docs/demand-worldwide.md#*`,
`docs/zones.md#4. Commutes between zones#4a. Everyday outings across a zone line#5` (and 405, 559, 758),
`docs/demand-engine.md#*`, `docs/data-register.md#*` (35, 322, 436, 451 and country cells), `notes/demand-checks.md#*`,
`SPEC.md#5. Demand: the regional layer` (shrunk; 19, 196), `TASKS.md` line 16 (one-line edit),
`docs/adding-a-city-by-hand.md#*` (188, 292), `docs/adding-a-country.md#*` (336), `docs/track-and-service.md#*` (506,
838, 2766), `docs/ui-demand-views.md#*` (394), `docs/ui-inspectors.md#*` (99), `docs/world-run.md#*` (739), wiki
(their regional and zones parts): `wiki/between-cities.md` (regional.md and zones.md "Commutes between zones",
"Everyday outings across a zone line"), `wiki/driving.md`, `wiki/how-people-choose.md`, `wiki/walking-to-stations.md`,
`wiki/who-travels.md`, `wiki/perceived-minutes.md`; comments `app/src/game/marketRule.ts` 2,
`sim/src/demand/intercity.rs` 3, `sim/src/demand/intercity/drives.rs` 1, `sim/src/demand/border_slice.rs` 1,
`pipeline/canada.py` 5 and 31, `pipeline/market_drives.py` 1, `pipeline/market_zones.py` 73, `pipeline/purpose_fit.py`
609, and the JSON notes fields in `pipeline/market_pull.json`, `pipeline/market_tourism.json`,
`pipeline/net_commuting.json` (whichever L3 has not deleted); then `wiki/read/*` rebuilt.

**5. The gate** (Astra, tooling, ~45 min). Section 5's checker change; demand-rules.md's Code and Check cells made to
resolve. Production files: `checks/track-rules.mjs#rowId#parseDoc#rowIssues#resolveFile#tokens#ruleChanges#rulePointer#pointsToHeading`,
`checks/track-rules.test.mjs#*`, `checks/gates.mjs#trackRulesGate`, `checks/gates.test.mjs#*`,
`checks/agent-tree.mjs#TRACK_RULES` (and its users at 468, 999-1000, 1087-1091), `checks/landings.test.mjs#*`,
`docs/demand-rules.md#*` (cells only), `docs/orchestrator/landing.md` lines 66 and 90 (name both pages).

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

## Production files

Landing 4 only (3a and 3b are on master). Its plan: T-6852-plan4.md, the calls at its top.

- `trainworld/docs/demand-rules.md`
- `trainworld/docs/demand-market.md`
- `trainworld/docs/demand-runtime.md`
- `trainworld/docs/demand-views.md`
- `trainworld/docs/country-data.md`
- `trainworld/docs/data-register.md`
- `trainworld/docs/zones.md`
- `trainworld/notes/demand-checks.md`
- `trainworld/docs/regional.md`
- `trainworld/docs/demand-worldwide.md`
- `trainworld/SPEC.md`
- `trainworld/docs/adding-a-city-by-hand.md`
- `trainworld/docs/adding-a-country.md`
- `trainworld/docs/ui-demand-views.md`
- `trainworld/docs/ui-inspectors.md`
- `trainworld/wiki/between-cities.md`
- `trainworld/wiki/driving.md`
- `trainworld/wiki/how-people-choose.md`
- `trainworld/wiki/perceived-minutes.md`
- `trainworld/wiki/walking-to-stations.md`
- `trainworld/wiki/who-travels.md`
- `trainworld/wiki/read/between-cities.md`
- `trainworld/wiki/read/driving.md`
- `trainworld/wiki/read/how-people-choose.md`
- `trainworld/wiki/read/perceived-minutes.md`
- `trainworld/wiki/read/walking-to-stations.md`
- `trainworld/wiki/read/who-travels.md`
- `trainworld/app/src/game/marketRule.ts`
- `trainworld/pipeline/market_drives.py`
- `trainworld/pipeline/test_market_zones.py`
- `trainworld/pipeline/test_enrich_medical.py`
- `trainworld/pipeline/net_commuting.json`
