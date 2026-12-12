# T-5548: the no-cut working detail (where the cut lives, the settings change, Europe's steps and queue jobs)

The plan of record is notes/no-cut-plan.md (hers, plain); it wins where this differs, and the rule, the open questions
and her answers live only there. This file is the agents' detail behind it. The 12-08 worldwide plan this replaced is
notes/archive/t5500-5999/T-5548-plan.md; what happened for Japan: notes/T-5548.md F-K, Europe's measurements: L.

**Status 12-12** (T-6298): E1 (T-6173) and E-B (T-6174, 0.07 approved) done 12-11; the Morocco test (T-6177) let
Europe skip whole-unit rebuilds (her 12-11 "sure": re-solve the existing zones on merged packs, `--merged-solve`); E2
and E3 done (notes/T-5548.md L: pow 1.0, 16 km, no flat end); the no-cut solves for her yes are T-6263. Her 12-12
calls change three things below, marked where they apply: each country switches to no cut on its own once looked at
(not one switch for the world); each country has its own reach (10 km default); no region is rebuilt with a cut.

Sections 1-7 below are the helper's read-only plan (plan-eu-5548, 2026-12-11), read from the code, git log, the queue
and data/built/res9 that day. "(est.)" marks estimates.
Scripts and outputs: `%TEMP%\claude\dce1fefcc1d43aef\2e934148-d18c-4657-8c0a-e209e977fd67\scratchpad\plan-eu\`
(`eu_units.py`/`.json`: European units, members, res-9 copies, queue jobs on their rows; `gen_jobs.py` makes the JSON
in section 6; `check_jobs.py` runs rebuildq's `problems()` on the live queue plus these jobs in memory: 0 new problems).

## 1. What is done (from code and git)

| Piece | State | Where |
|---|---|---|
| L1, far-end length in the solver | **in** (12-08), off unless set; bit-identical when unset | 3aaade236; `sim/src/demand/far_end.rs` |
| Japan: curve B (pow 1.0, 10 km, no flat end) and no cut between Japanese packs | **in and shipped** | 519b36d91; jp-test, jp-b1..b5, jp-join done 12-09/10; t6048-jp-market 12-10 |
| Fix A (everyday outings weighed by real cell distance) | **in, worldwide, at runtime** (no rebuild needed) | T-5953, 12-09 |
| Trip counter (`trip_bands`: average day, domestic/abroad split, country parts) | **in** | T-5849, T-5975, T-5998 |
| Survey targets, one store in the game's trip | **in**, but Europe has only France's 300+ km row (EMP 2019) and a GB ONS row; **no European distance-band rows** | `pipeline/survey_targets.json` (T-5976) |
| V, the values commit (`pack_line_default` 1, `seamless` emptied, `commute_far_km`) | **not in.** borders.json: `pack_line_default` 0.5, `admin1_default` {US 0.23, JP 1.0}, 360 seamless pairs, no `commute_far_km`, taper 0 | `pipeline/borders.json` (committed copy = working copy) |
| Europe M0 (no-cut dry solves) | **partly**: France, Italy, Netherlands at no cut (12-08, 100 steps); no baselines; Germany and Britain never run; never written up (below) | `artifacts/trainworld/t5548/m0/*.f1i100.joint_report.json`; census targets in `artifacts/trainworld/scratch/t5548-m0/targets/` |
| Europe's fits against travel surveys | **not started** | |
| Published cross-border worker counts | **in the table** (20 rows: Luxembourg from FR/BE/DE 228.8k; Swiss cantons from FR/DE/IT/AT; CN to HK/MO) | `pipeline/net_commuting.json` (T-5547, a0d893dc8) |
| Border-commuter slice, cross-unit rescale fix, seam fixes | **coded, in no shipped European pack** (every European pack was last solved 11-28) | T-5539 21e992698, T-5538 f6e407e97, bd0112e81 |

Europe at no cut with today's curves, commuters between a country's own zones against its census (side check, plan
section 2; read today with `m0_analyse.py` on the 12-08 reports):

| | model / census | 0-50 km | 50-100 | 100-150 | 150+ | |
|---|---|---|---|---|---|---|
| France (MOBPRO 2022) | **1.18** | 1.29 | 1.34 | 1.53 | 0.57 | near too many, far too few (the 12-06 shape) |
| Italy (ISTAT 2011) | **2.64** | 2.57 | 2.63 | 3.09 | 2.15 | as far over as Japan was before B; solve settled only to 0.46% |
| Netherlands (CBS 2024, employee jobs) | **0.80** | 0.82 | 0.89 | 0.37 | 0.09 | in range; long pairs far under |

**Res-9 copies** (a join undoes every member of the unit it solves, and faults on a member with no copy): every
European unit has none except Spain's val-es (rebuilt 12-07, all 41 have copies). So every unit below needs a
whole-unit rebuild, except Spain, which needs only its held rows plus the join. **Hand packs**: par, lon and ber are
`built` hand packs with no plan units; `world_run.py run --rebuild` refuses them ("not a plan row"), so each goes
through Japan's seven-step hand chain (build_city, stations, places, routes, merge_cells, everyday_rates, pack_gate)
inside its country's job, before that country's `run`.

## 2. International borders (her 12-11 question: "did we already do that?")

Plainly: **partly coded, nothing of it live in Europe yet, and the border factor itself was never fitted.**

- **Live in the game now**: only the old flat rule. Every European border is at the default factor 0.05 (the
  explicit pairs in borders.json are all outside Europe's open borders: closed lines such as FI-RU 0, and MX-US,
  CN-HK, MY-SG).
- **Coded, in no shipped pack yet**: the published cross-border workers (T-5547) and the slice that places them
  (T-5539): Luxembourg's 229k from France, Belgium and Germany (the game has about 6k today), Geneva, Basel, Vaud,
  Ticino and the other Swiss cantons' 414k. Plus the rescale and seam fixes. They take effect only when Luxembourg's,
  Switzerland's and their neighbours' units are solved again, which is these rebuilds.
- **Fitted 12-11** (E-B, T-6174, her "ok yeah 0.07 is fine"): 0.07 for every open land border in Europe (Schengen
  inner land borders, the microstates, Ireland-Northern Ireland), Italy-Slovenia left at 0.05 (notes/T-6174.md).
- **One pass**: a border factor changes both countries' solves, so the fitted values go into borders.json in the same
  values landing (E4) as no cut and the curves, before the first European job. Then no unit is solved twice.
  Long-trip border rules (`longhaul.json`) are not part of this.

## 3. What is left, in order (each one run of at most about 90 minutes of agent time, or one queue job)

Steps 1-4 are done (status above); they stay below as the record of how each was done.

1. **E1 (T-6173), survey targets for Europe** [world data, Opus, about 75 min, no cores]. Distance bands from each national
   travel survey into `survey_targets.json` through `survey_targets.py`, in the game's trip (one-way legs, all
   residents, average day, straight-line km at 1.3x route): France EMP 2019, England NTS 2019 (NTS0308), Germany MiD
   2017, Netherlands ODiN 2019 (the register's pre-2020 rule), Italy ISFORT/Audimob if it publishes bands.
   Test small: France first (its EMP card exists), `test_survey_targets.py` passing, before the other four.
   Done when: each country's 0-2 ... 300+ rows are in, with `steps` written out.
2. **E-B (T-6174), open-border factors** [world data, Opus, about 75 min, no cores]. Published residents working across each
   open land border (Germany's Bundesagentur in-commuters by country of residence, Statbel, CBS, Statistik Austria,
   Oresund statistics, NISRA/CSO for Ireland, Eurostat where nothing national exists); the game's count at 0.05 from
   the 12-08 France, Italy and Netherlands no-cut reports and the packs' `gravity.joint` (T-4053's method); the factor
   each pair needs by T-2578's linear rule. Propose one open-land value if the pairs agree, else a few named pairs.
   Smallest test: France-Germany must come out near 0.05 again (T-4053's figure). Rows go beside net_commuting.json's,
   as targets for T-5549's check.
3. **E2, Europe's game bands now** [world data, Opus, about 45 min, 1 core]. `trip_bands --day average --country-parts`
   on each country's packs (France 55, England's packs of lon-gb, Germany 74, Netherlands 16, Italy 56) against E1.
   Smallest first: the Netherlands, then the rest. Between-pack commutes at no cut: J's scratch-root method
   (`artifacts/trainworld/scratch/t5548k/`: mkroot, solve, tb) for the Netherlands only (16 packs, about 15 min a
   solve on 1 thread, est.).
4. **E3, the dial sweep** [world data, Opus, about 90 min, 1 core]. Header copies per country (commute power, length,
   flat end), packs alone, as notes/T-5548.md H and J; then one dry no-cut joint solve with the chosen curves for the
   Netherlands and one for Italy (the census side checks, plan section 2 exits 1-4). Done when: a curve per surveyed
   country with its band table (each band within about 20%, 0-2 km looser), or a write-up of what no curve reaches.
   Results go in notes/T-5548.md as section L. **Then her yes** (no-cut-plan.md; the bar to ship is 40% a number, her
   12-12, on the fit board, T-6292).
5. **E4, the settings change** [world data, with the trainworld orchestrator's OK on `sim/src/demand/cross.rs` and
   `pipeline/test_crossunit_borders.py`; Opus, about 60 min, Neon review]. **Changed 12-12: Europe's countries only.**
   Each country switches on its own once looked at, so `pack_line_default` stays 0.5 for the countries not yet
   switched, and each European country takes an `admin1_default` entry of 1.0, as Japan's (a per-country switch that
   already exists). Plus E-B's open-border pairs in `national`, the pinned tests and the rule text (the table in
   section 8); each country's reach in one place, as K did for Japan (`build_city`'s hand configs for par/lon/ber, and
   the country rule tier0 reads for plan rows), with `kernel::flat_near_km` for the countries losing their flat end.
   Land with no join in flight (a join reads the main tree's borders.json). NYC: no change (no US value moves; check
   with one dry tyo-jp solve that `by_pack` is unchanged, as L1's landing check did). Drop t1193-stale, -dry, -in, -rest
   (T-1193 is moot: no country is re-solved with a cut any more) and the six t5548-*-dry jobs (they ran by hand in M0).
   **Other readers of `borders.json["national"]`** (Neon check, notes/archive/t5500-5999/T-5548-europe-check.md), to verify when E-B's
   factors go in: `sim/src/bin/cross_everyday.rs` scales cross-border everyday outings by the same factor (so E-B moves
   outings too, not only commutes: say so in her figures); `pipeline/market_zones.py` writes the table into
   registry.json (`market.national.pairs`), which the sandbox border multipliers read (`app/src/game/borderMults.ts`);
   `pipeline/tier0.py` reads it for points outside a pack's boundary during builds. Pinned tests: `cross.rs` pins
   `FR|DE` 0.05 and `pack_line_default` 0.5, `test_crossunit_borders.py` pins `FR|DE` 0.05: move both if E-B moves
   France-Germany.
6. **E5, smallest test of the landed values** [world data, 1-2 cores, about 30 min]: dry joint solves
   (`joint_gravity --dry`, the queue jobs' `--packs`/`--fixed`) of zur-ch and lum-lu: the log's "border slice ...
   placed X/Y" line for every hub, the solve settling under 0.5%, no-cut flows between Swiss packs. Then lift the jobs.
7. **The queue jobs** (section 6, to be rewritten for the re-solve first), first eu-ch, then eu-lu, eu-prep, the
   country runs with no join, and eu-join.
8. **T-5549's check** (section 4), then T-5548's band check on the shipped packs (`trip_bands` again, as E2).

## 4. T-5549's check at the end

- What: for every hub in net_commuting.json and every pair E-B fitted, commuters one way across the border in the
  shipped game against the published count; within 25%.
- Read: the units' new joint reports (`data/work/<unit>.joint_report.json`, `by_pack` home x work) and each join's
  "border slice" log lines. First answer T-4053's open point: each side's solve holds the other fixed, so a pair can
  differ between the two reports (mol to lum was 884 in lum-lu's and 523 in par-fr's); the check reads whichever file
  the game's market reads for that pair.
- Needs a small script (T-4053's "For Step 2" items 1-2; about 45 min of agent time) after eu-join (every neighbour of
  lum-lu and zur-ch is solved there). China's HK and Macau rows wait for China.
- Expected: the slice hubs near their counts by construction unless the feeder cap (half a zone's workers) binds;
  a miss there means the cap, not the factor.

## 5. For her

Her questions, her answers and what players will see live in notes/no-cut-plan.md (12-12, T-6298); the questions
this section held on 12-11 are all answered there or listed as open. The airports whose staff figures ride along:
Milan, Venice, Bristol, Belfast, Katowice, Athens, Stockholm, Prague, Bucharest, Oslo, Split, Pristina, Gran Canaria
and three Spanish airports.

## 6. Queue jobs (for the world-data orchestrator to paste)

**Out of date, do not paste as is (T-6298, 12-12).** Written for whole-unit rebuilds before her 12-11 yes to skip them
(T-6177: re-solve on merged packs, `--merged-solve`, about 12-15 h). Before anything is pasted it needs rewriting for
that: which rows still build (the held airport rows), every run with `--merged-solve`, and a hold naming Europe's own
switch (12-12: each country switches on its own), not a worldwide "values landing".

Shape (orchestrator's call 12-11, speed survey #2 in notes/archive/t5500-5999/T-5548-europe-speed.md): eu-ch and eu-lu stay whole jobs
with their own join (the small test; they ship first). eu-prep builds the station caches the three hand chains need
(Neon check: `pack_gate stations` exits without `<extract>.stations.fgb`, as jp-b1 did 12-09; none of England's,
Ile-de-France's or Brandenburg's exist). Every larger country job builds and gates with `--no-join`, and one final
eu-join solves all their units in turn, then runs the market step, drives and freeze once. Rows sit gated and
registered with their own gravity until eu-join; take no publish freeze from Europe in between.

Insert the block right after t4823-vn, in this order (the runner considers only the top ready job). All carry `hold`
until E4 is committed and she has said yes on the curves and border factors; every one is `after` t4823-vn.

Est. per job, from the speed survey's measured phases: a `--no-join` job about 35 min fixed (rates-test compile 10-13,
market heal about 13, first extract read 6-17) plus about 1 min a row on 6 cores; a hand chain 90 min (tyo's took 96,
one core); a whole job with its join about 85 min fixed plus the solve; eu-join about 8 h (seams, groups, every
unit's solve: par-fr 70 min, val-es 72, ber-de 45, mil-it 35, the rest 5-20; one market step over every zone, drives,
the corridors wait, freeze).

| Job | Unit | Rows | est min | Folds | Note |
|---|---|---|---|---|---|
| eu-ch | zur-ch | 10 | 105 | | whole job: test small (slice for Geneva, Basel, Ticino; no cut) |
| eu-lu | lum-lu | 1 | 90 | | whole job: Luxembourg's 229k |
| eu-prep | (osm caches) | 0 | 60 | | 4 cores, writes osm only |
| eu-gb | lon-gb | 62 (lon by hand) | 185 | t4876-lon-gb | `--no-join`; after eu-prep |
| eu-fr | par-fr | 55 (par by hand) | 180 | | `--no-join`; after eu-prep |
| eu-de | ber-de | 74 (ber by hand) | 225 | t5571-de-w1, -w2 | `--no-join`; after eu-prep and t5571-de-plan; rse built alone first, giver before mun |
| eu-nl | rot-nl | 16 | 50 | | `--no-join` |
| eu-it | mil-it | 56 | 90 | t4876-mil-it | `--no-join` |
| eu-be | bru-be | 11 | 45 | | `--no-join` |
| eu-at | vie-at | 9 | 45 | | `--no-join` |
| t4876-mad-es (edited) | val-es | 3 | 40 | | Spain has every res-9 copy, no widening: add `--no-join` before `--jobs`, replace its hold with the one below, `"after": ["t4823-vn"]`; val-es solves in eu-join |
| eu-pl | war-pl | 44 | 80 | t4876-war-pl | `--no-join` |
| eu-ro | buc-ro | 21 | 55 | t4876-buc-ro | `--no-join` |
| eu-gr | ath-gr | 14 | 50 | t4876-ath-gr | `--no-join` |
| eu-se | sto-se | 11 | 45 | t4876-sto-se | `--no-join` |
| eu-cz | pra-cz | 11 | 45 | t4876-pra-cz | `--no-join` |
| eu-no | trd-no | 11 | 45 | t4876-trd-no | `--no-join` |
| eu-hr | pri-hr | 6 | 40 | t4876-pri-hr | `--no-join` |
| eu-xk | psh-xk | 2 | 40 | t4876-psh-xk | `--no-join` |
| eu-gra | gra (gra, laz) | 2 | 40 | t4876-gra | `--no-join` |
| eu-join | all of the above but CH, LU | | 480 | | `join --countries GB,FR,DE,NL,IT,BE,AT,PL,RO,GR,SE,CZ,NO,HR,XK,ES`; after every `--no-join` job and t4876-mad-es |

**Total about 2,035 min, about 34 h on 6 cores (est.)**; about 26-28 h with the speed survey's #3 (compile sim/
once per content) and #4 (hand chains beside their country's builds), which are tooling outside this plan.

Edits beside the paste:
- `folded_into` on the 13 jobs in the folds line below (each held job's rows are in its target's `--rows`).
- `t5571-de-w2`: set `"after": ["t5571-de-plan"]` (its `t5571-de-w1` is folded too, and a folded job's `after` must be
  done or in the target's chain). `t5571-de-plan`: replace its hold with the one below and give it
  `"after": ["t4823-vn"]`.
- `t4876-mad-es`: as in the table.
- Task ids: all say T-5549 and `--rebuild T-5549`. Her 12-10 rule is one task per country for rebuild work across
  countries: file one per country with `tasks.py add` and put its id in both `task` and `--rebuild` of that job;
  eu-join and eu-prep keep T-5549.
- Not included: other European units with no held job (Finland, Hungary, Portugal, Ireland, Denmark, Bulgaria,
  Serbia, Bosnia, Slovakia, Albania, the Baltics, Moldova, Belarus, Slovenia, North Macedonia, Montenegro, Ukraine
  kyi-ua with t3375-kyi): each switches at its own re-solve once looked at (12-12; was "at their next rebuild").
- `rebuildq.py check` after pasting. In memory today, with these edits: 0 new problems (the one standing problem,
  t4876-hoc-vn, is Vietnam's).

Hold text for all of them:
`T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended`

## 7. The alternative, taken 12-11

Speed survey #1, no whole-unit rebuilds (a join that solves merged packs for members with no res-9 copy, plus a
header step if a curve changes): Europe in about 12-15 h instead of 34, building only the 23 held rows. The Morocco
test (T-6177) found the merged-pack solve identical to the full one to the person; her 12-11 "sure" took it, so it
replaces "every European unit built again on today's code". The header step that writes a new reach into each pack
is the same tool as T-6012's. Folding small countries into shared jobs is dropped: the one Europe join saves more and
keeps her one-task-per-country rule.

VERDICT: simplest

## 8. Where the cut lives, every country (moved here 12-12 from the archived 12-08 plan, fates updated)

Read 12-08 (T-5548 plan section 1); file names checked 12-12, line numbers left out (they drift). Live values today:
`pipeline/borders.json` `pack_line_default` 0.5, `admin1_default` US 0.23 and JP 1.0, `domestic_taper_km` 0.

| Piece | Where | Fate (her 12-12 rules) |
|---|---|---|
| Zone-line cut 0.5 | `borders.json` `pack_line_default`; read in `sim/src/bin/joint_gravity.rs` and `pipeline/seams.py` | Each country switches with an `admin1_default` entry of 1.0, as Japan's, once looked at; the default goes to 1 (the key stays: `seams.py` indexes it) when no country is left on it |
| Continuous-city list | `borders.json` `seamless`; `seams.py`, `test_seams.py`, `seam_record.py`, the seams step in `world_run.py`, `joint_gravity.rs` and its tests, `tools/worker_allowlist.py`; queue jobs t1193-* | Moot for a switched country (its lines are 1). Code deleted at cleanup; T-1193 and its jobs closed |
| Near-line fade | `joint_gravity.rs` (`--taper-km`), `borders.json` `domestic_taper_km`, `domestic_taper_off`; `seam_record.py` | Off (0) since built. Code deleted at cleanup |
| US state cut across packs | `borders.json` `admin1_default` US 0.23, `joint_gravity.rs` | 1.0 at the US's no-cut re-solve (her 12-12); was to be 0.3 (12-07) |
| US state cut inside a pack | `build_city.py` `BORDER_FACTOR_US` 0.23 (Washington's own 0.45), used by `usa.py`; applied in `sim/src/demand/pack.rs` and `kernel/gravity.rs` | Set at build, so the US switch needs each pack's gravity re-solved on its own zones (`pack_gravity --keep-zones`, the T-6012 tool) or a rebuild |
| Value-pinning tests | `sim/src/demand/cross.rs`, `pipeline/test_crossunit_borders.py`, `joint_gravity.rs` tests | Move with each settings change |
| Each country's reach | Japan: `build_city.DECAY_JP` and `kernel::flat_near_km`; plan rows: the country rule tier0 reads; hand packs: `build_city` configs | One number per country (her 12-12), pow 1.0, no flat near end; about 10 km where a country has no figures |
| The solver's far end | `joint_gravity.rs` `--far-km`, `borders.json` `commute_far_km` (L1, 12-08) | Unused so far: Japan's and Europe's reaches are set in the pack's own curve |
| Rule text | `docs/demand-worldwide.md` "Commutes between zones", `docs/demand-kernel.md` 1, `docs/demand-plain.md`, `SPEC.md` 4, `docs/zones.md` 4, `docs/world-run.md` "Seamless pairs", `docs/adding-a-city-by-hand.md`, `docs/code-map.md` | Rewritten as each country switches; the code paths' lines at cleanup |

Untouched: country borders (but Europe's 0.07), `border_pairs.json`, `net_commuting.json`, everyday outings inside a
country (already 1), long trips, the app.

## Appendix: the paste (one job per line), then the folds

```json
[
{"id": "eu-prep", "task": "T-5549", "kind": "rebuild", "what": "OSM station caches for the three hand chains' extracts (England, Ile-de-France, Brandenburg), so eu-gb, eu-fr and eu-de's station steps find them (jp-b1 faulted on this 12-09)", "cmd": ["{py}", "-I", "trainworld/pipeline/osm_features.py", "europe/france/ile-de-france", "europe/united-kingdom/england", "europe/germany/brandenburg"], "cores": 4, "min": 2, "writes": ["osm"], "need_gb": 6, "after": ["t4823-vn"], "est_min": 60, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-check.md gaps"},
{"id": "eu-ch", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "after": ["t4823-vn"], "what": "the whole solve unit of Switzerland, zur-ch (10 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), then its join and a freeze", "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "zur,vux,brx,aag,stg,luz,gee,vai,tci,tgu", "--rebuild", "T-5549", "--jobs", "{cores}", "--port", "6393"], "need_gb": 1, "est_min": 105, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds nothing; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-lu", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "after": ["t4823-vn"], "what": "the whole solve unit of Luxembourg, lum-lu (1 row), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), then its join and a freeze", "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "lum", "--rebuild", "T-5549", "--jobs", "{cores}", "--port", "6393"], "need_gb": 0.5, "est_min": 90, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds nothing; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-gb", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "rows": ["lon"], "after": ["t4823-vn", "eu-prep"], "what": "the whole solve unit of Britain, lon-gb (62 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), gated with no join (eu-join solves all of Europe once)", "cmd": ["{py}", "-I", "trainworld/tools/chain.py", "{py}", "-I", "trainworld/pipeline/build_city.py", "lon", "--then", "{py}", "-I", "trainworld/pipeline/world_run.py", "step", "pack_gate", "stations", "lon", "--extracts", "europe/united-kingdom/england", "--then", "{py}", "-I", "trainworld/pipeline/world_run.py", "step", "places", "lon", "--then", "{py}", "-I", "trainworld/pipeline/routes.py", "lon", "--extracts", "europe/united-kingdom/england", "--workers", "{cores}", "--then", "{py}", "-I", "trainworld/pipeline/world_run.py", "step", "merge_cells", "lon", "--then", "{py}", "-I", "trainworld/pipeline/everyday_rates.py", "lon", "--then", "{py}", "-I", "trainworld/checks/pack_gate.py", "lon", "--then", "{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "man,lee,bir,not,new,gla,liv,por,she,car,bel,bry,dev,sta,lei,clc,was,ead,sul,nrw,cah,eae,nor,woc,bop,mda,eat,lic,weh,cie,wil,ceh,oxf,hak,fli,glo,miu,smr,ess,cnw,eak,bek,cum,abe,shr,cea,ese,hih,eao,wew,cet,nom,chy,nrh,eal,mkx,mit,ney,bef,arw,iso", "--rebuild", "T-5549", "--no-join", "--jobs", "{cores}", "--port", "6393"], "need_gb": 4, "est_min": 185, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds t4876-lon-gb; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-fr", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "rows": ["par"], "after": ["t4823-vn", "eu-prep"], "what": "the whole solve unit of France, par-fr (55 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), gated with no join (eu-join solves all of Europe once)", "cmd": ["{py}", "-I", "trainworld/tools/chain.py", "{py}", "-I", "trainworld/pipeline/build_city.py", "par", "--then", "{py}", "-I", "trainworld/pipeline/world_run.py", "step", "pack_gate", "stations", "par", "--extracts", "europe/france/ile-de-france", "--then", "{py}", "-I", "trainworld/pipeline/world_run.py", "step", "places", "par", "--then", "{py}", "-I", "trainworld/pipeline/routes.py", "par", "--extracts", "europe/france/ile-de-france", "--workers", "{cores}", "--then", "{py}", "-I", "trainworld/pipeline/world_run.py", "step", "merge_cells", "par", "--then", "{py}", "-I", "trainworld/pipeline/everyday_rates.py", "par", "--then", "{py}", "-I", "trainworld/checks/pack_gate.py", "par", "--then", "{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "lil,mar,lyo,bor,tou,nic,loi,clv,vxx,pas,int,pum,huv,ise,maf,mrt,sei,hea,dbs,ill,bsr,tan,pys,pyi,crm,mol,sbk,fin,drx,mie,vee,ois,gar,hat,lor,mob,doe,ved,loe,ain,eur,hte,coe,vau,som,cte,soe,yne,ais,cex,hup,htc,ces,loz", "--rebuild", "T-5549", "--no-join", "--jobs", "{cores}", "--port", "6393"], "need_gb": 4, "est_min": 180, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds nothing; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-de", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "rows": ["ber"], "after": ["t4823-vn", "eu-prep", "t5571-de-plan"], "what": "the whole solve unit of Germany, ber-de (74 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), gated with no join (eu-join solves all of Europe once); rse is built alone first without Erding (the giver before mun, T-5571)", "cmd": ["{py}", "-I", "trainworld/tools/chain.py", "{py}", "-I", "trainworld/pipeline/build_city.py", "ber", "--then", "{py}", "-I", "trainworld/pipeline/world_run.py", "step", "pack_gate", "stations", "ber", "--extracts", "europe/germany/brandenburg", "--then", "{py}", "-I", "trainworld/pipeline/world_run.py", "step", "places", "ber", "--then", "{py}", "-I", "trainworld/pipeline/routes.py", "ber", "--extracts", "europe/germany/brandenburg", "--workers", "{cores}", "--then", "{py}", "-I", "trainworld/pipeline/world_run.py", "step", "merge_cells", "ber", "--then", "{py}", "-I", "trainworld/pipeline/everyday_rates.py", "ber", "--then", "{py}", "-I", "trainworld/checks/pack_gate.py", "ber", "--then", "{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "rse", "--rebuild", "T-5549", "--no-join", "--jobs", "{cores}", "--port", "6393", "--then", "{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "dor,fra,col,ham,mun,stu,mah,nur,han,dus,reb,drd,stn,bdz,rge,bif,stc,eru,oru,ssx,bun,pss,bmb,frr,lig,rse,bmx,heo,aui,sbr,wur,hle,gix,ere,dad,rst,guh,mde,rut,gex,sdx,fud,klh,but,osk,oba,auu,hid,myn,lne,lut,mcn,vop,vix,trb,kss,zwi,nex,wer,hrz,clp,bic,rve,ing,pab,gtt,wei,ems,asb,luk,bkn,kle,obr", "--rebuild", "T-5549", "--no-join", "--jobs", "{cores}", "--port", "6393"], "need_gb": 5, "est_min": 225, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds t5571-de-w1, t5571-de-w2; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-nl", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "after": ["t4823-vn"], "what": "the whole solve unit of the Netherlands, rot-nl (16 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), gated with no join (eu-join solves all of Europe once)", "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "rot,ams,utr,nro,ane,zul,wed,zui,flv,vew,nrf,twe,kop,ove,noe,nox", "--rebuild", "T-5549", "--no-join", "--jobs", "{cores}", "--port", "6393"], "need_gb": 1, "est_min": 50, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds nothing; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-it", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "after": ["t4823-vn"], "what": "the whole solve unit of Italy, mil-it (56 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), gated with no join (eu-join solves all of Europe once)", "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "mil,rom,nap,tur,bea,frn,gno,bbp,bre,udn,pgi,pdo,caw,bai,pae,trv,rvn,pma,ltn,rgg,sle,psc,cmx,ver,tno,vic,bnt,ven,ano,ssi,aez,lec,cgr,mod,psx,nvr,agg,avl,mct,scu,cos,cbc,alx,pav,reg,cun,lxx,mes,trn,fog,boz,mav,tra,son,veb,vao", "--rebuild", "T-5549", "--no-join", "--jobs", "{cores}", "--port", "6393"], "need_gb": 3, "est_min": 90, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds t4876-mil-it; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-be", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "after": ["t4823-vn"], "what": "the whole solve unit of Belgium, bru-be (11 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), gated with no join (eu-join solves all of Europe once)", "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "bru,ant,lie,crr,get,ktj,nmu,hss,bge,leu,tuh", "--rebuild", "T-5549", "--no-join", "--jobs", "{cores}", "--port", "6393"], "need_gb": 1, "est_min": 45, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds nothing; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-at", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "after": ["t4823-vn"], "what": "the whole solve unit of Austria, vie-at (9 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), gated with no join (eu-join solves all of Europe once)", "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "vie,liw,grx,ins,moi,kla,saz,nrd,wev", "--rebuild", "T-5549", "--no-join", "--jobs", "{cores}", "--port", "6393"], "need_gb": 1, "est_min": 45, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds nothing; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-pl", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "after": ["t4823-vn"], "what": "the whole solve unit of Poland, war-pl (44 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), gated with no join (eu-join solves all of Europe once)", "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "war,kat,kra,poz,lod,nwo,msw,kic,bio,zio,osr,rzs,lbl,jee,byg,opl,olz,sze,szi,tro,ink,stz,bik,kli,kox,wab,gda,ryb,chk,skw,trz,rad,pio,lsy,osw,elb,cze,ksk,pws,sed,sdl,pil,gru,ssk", "--rebuild", "T-5549", "--no-join", "--jobs", "{cores}", "--port", "6393"], "need_gb": 2, "est_min": 80, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds t4876-war-pl; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-ro", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "after": ["t4823-vn"], "what": "the whole solve unit of Romania, buc-ro (21 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), gated with no join (eu-join solves all of Europe once)", "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "buc,tmi,prv,iai,sbx,doj,mmr,clj,suv,bcx,vlc,mbg,glt,bov,buz,cns,tem,ags,bih,cls,tce", "--rebuild", "T-5549", "--no-join", "--jobs", "{cores}", "--port", "6393"], "need_gb": 1, "est_min": 55, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds t4876-buc-ro; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-gr", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "after": ["t4823-vn"], "what": "the whole solve unit of Greece, ath-gr (14 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), gated with no join (eu-join solves all of Europe once)", "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "ath,the,lri,evo,irl,grv,lam,sbm,evs,aci,klm,les,ker,chl", "--rebuild", "T-5549", "--no-join", "--jobs", "{cores}", "--port", "6393"], "need_gb": 1, "est_min": 50, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds t4876-ath-gr; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-se", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "after": ["t4823-vn"], "what": "the whole solve unit of Sweden, sto-se (11 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), gated with no join (eu-join solves all of Europe once)", "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "sto,vag,skn,osg,jok,upp,das,vab,vrm,kae,got", "--rebuild", "T-5549", "--no-join", "--jobs", "{cores}", "--port", "6393"], "need_gb": 1, "est_min": 45, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds t4876-sto-se; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-cz", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "after": ["t4823-vn"], "what": "the whole solve unit of Czechia, pra-cz (11 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), gated with no join (eu-join solves all of Europe once)", "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "pra,str,krv,jio,mok,use,jic,olo,plz,zli,kjv", "--rebuild", "T-5549", "--no-join", "--jobs", "{cores}", "--port", "6393"], "need_gb": 1, "est_min": 45, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds t4876-pra-cz; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-no", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "after": ["t4823-vn"], "what": "the whole solve unit of Norway, trd-no (11 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), gated with no join (eu-join solves all of Europe once)", "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "osl,vea,svg,trd,stf,vef,inn,nod,age,meo,tlk", "--rebuild", "T-5549", "--no-join", "--jobs", "{cores}", "--port", "6393"], "need_gb": 1, "est_min": 45, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds t4876-trd-no; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-hr", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "after": ["t4823-vn"], "what": "the whole solve unit of Croatia, pri-hr (6 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), gated with no join (eu-join solves all of Europe once)", "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "gdz,ose,spi,vaz,pri,krz", "--rebuild", "T-5549", "--no-join", "--jobs", "{cores}", "--port", "6393"], "need_gb": 0.6, "est_min": 40, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds t4876-pri-hr; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-xk", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "after": ["t4823-vn"], "what": "the whole solve unit of Kosovo, psh-xk (2 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), gated with no join (eu-join solves all of Europe once)", "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "psh,pzr", "--rebuild", "T-5549", "--no-join", "--jobs", "{cores}", "--port", "6393"], "need_gb": 0.4, "est_min": 40, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds t4876-psh-xk; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-gra", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "after": ["t4823-vn"], "what": "the whole solve unit of Gran Canaria and Lanzarote, gra (2 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), gated with no join (eu-join solves all of Europe once)", "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "gra,laz", "--rebuild", "T-5549", "--no-join", "--jobs", "{cores}", "--port", "6393"], "need_gb": 0.6, "est_min": 40, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds t4876-gra; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-join", "task": "T-5549", "kind": "rebuild", "what": "Europe's joint solves, once, for every gated row of GB, FR, DE, NL, IT, BE, AT, PL, RO, GR, SE, CZ, NO, HR, XK, ES (each unit solved in turn), then one market step, drives and a freeze: ships Europe's no cut, curves, border factors and cross-border workers together", "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "join", "--countries", "GB,FR,DE,NL,IT,BE,AT,PL,RO,GR,SE,CZ,NO,HR,XK,ES", "--jobs", "{cores}", "--port", "6393"], "min": 2, "writes": ["packs", "registry"], "locks": "own", "after": ["eu-gb", "eu-fr", "eu-de", "eu-nl", "eu-it", "eu-be", "eu-at", "eu-pl", "eu-ro", "eu-gr", "eu-se", "eu-cz", "eu-no", "eu-hr", "eu-xk", "eu-gra", "t4876-mad-es"], "need_gb": 4, "est_min": 480, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md section 6; speed survey #2 (notes/T-5548-europe-speed.md)"}
]

[{"id": "t4876-lon-gb", "folded_into": "eu-gb"}, {"id": "t5571-de-w1", "folded_into": "eu-de"}, {"id": "t5571-de-w2", "folded_into": "eu-de"}, {"id": "t4876-mil-it", "folded_into": "eu-it"}, {"id": "t4876-war-pl", "folded_into": "eu-pl"}, {"id": "t4876-buc-ro", "folded_into": "eu-ro"}, {"id": "t4876-ath-gr", "folded_into": "eu-gr"}, {"id": "t4876-sto-se", "folded_into": "eu-se"}, {"id": "t4876-pra-cz", "folded_into": "eu-cz"}, {"id": "t4876-trd-no", "folded_into": "eu-no"}, {"id": "t4876-pri-hr", "folded_into": "eu-hr"}, {"id": "t4876-psh-xk", "folded_into": "eu-xk"}, {"id": "t4876-gra", "folded_into": "eu-gra"}]
```
