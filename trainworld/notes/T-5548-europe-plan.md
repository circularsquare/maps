# T-5548 / T-5549, Europe's stage: what is done, what is left, the queue jobs

Read-only plan (helper plan-eu-5548, 2026-12-11, written while t4823-vn runs). Plan of record: notes/T-5548-plan.md
(sections 3-6, with its 12-08 "Target changed"); what happened for Japan: notes/T-5548.md F-K. Everything below was
read from the code, git log, the queue and data/built/res9 today, not from the plan's wording. "(est.)" marks estimates.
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
- **Still to fit**: the factor for open (Schengen) land borders and Ireland-Northern Ireland. T-4053 measured only
  France-Germany (about right at 0.05) and France-Belgium (about 1.5x short, so about 0.07); Germany-Netherlands,
  Belgium-Netherlands, Germany-Poland, Austria-Germany, Austria-Slovakia, Denmark-Sweden and the rest are unmeasured.
  Step E-B below fits it.
- **One pass**: a border factor changes both countries' solves, so the fitted values go into borders.json in the same
  values landing (E4) as no cut and the curves, before the first European job. Then no unit is solved twice.
  Long-trip border rules (`longhaul.json`) are not part of this.

## 3. What is left, in order (each one run of at most about 90 minutes of agent time, or one queue job)

Vietnam holds the world pool's 6 cores until about 19:30 (est.). E1 and E-B need no cores (web and arithmetic); E2
and E3 need 1 core each, so all four fit beside Vietnam.

1. **E1, survey targets for Europe** [world data, Opus, about 75 min, no cores]. Distance bands from each national
   travel survey into `survey_targets.json` through `survey_targets.py`, in the game's trip (one-way legs, all
   residents, average day, straight-line km at 1.3x route): France EMP 2019, England NTS 2019 (NTS0308), Germany MiD
   2017, Netherlands ODiN 2019 (the register's pre-2020 rule), Italy ISFORT/Audimob if it publishes bands.
   Test small: France first (its EMP card exists), `test_survey_targets.py` passing, before the other four.
   Done when: each country's 0-2 ... 300+ rows are in, with `steps` written out.
2. **E-B, open-border factors** [world data, Opus, about 75 min, no cores]. Published residents working across each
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
   Results go in notes/T-5548.md as section L. **Then her yes** (section 5).
5. **E4, the values landing** [world data, with the trainworld orchestrator's OK on `sim/src/demand/cross.rs` and
   `pipeline/test_crossunit_borders.py`; Opus, about 60 min, Neon review]: borders.json `pack_line_default` 1,
   `seamless` emptied, E-B's open-border factors, the pinned tests and rule text (plan section 1's table); Europe's
   curves in one place each, as K did for Japan (`build_city`'s hand configs for par/lon/ber, and the country rule
   tier0 reads for plan rows), with `kernel::flat_near_km` if a country loses its flat end. Land only after
   t4823-vn ends and with no join in flight (a join reads the main tree's borders.json). NYC: no change (no US value
   moves; check with one dry tyo-jp solve that `by_pack` is unchanged, as L1's landing check did).
   Note: `pack_line_default` 1 also takes the cut off every other country at its next join (Bangladesh's and Peru's
   included), as the plan of record says. Drop t1193-stale, -dry, -in, -rest at this landing (plan section 4).
6. **E5, smallest test of the landed values** [world data, 1-2 cores, about 30 min]: dry joint solves
   (`joint_gravity --dry`, the queue jobs' `--packs`/`--fixed`) of zur-ch and lum-lu: the log's "border slice ...
   placed X/Y" line for every hub, the solve settling under 0.5%, no-cut flows between Swiss packs. Then lift the jobs.
7. **The queue jobs** (section 6), first eu-ch.
8. **T-5549's check** (section 4), then T-5548's band check on the shipped packs (`trip_bands` again, as E2).

## 4. T-5549's check at the end

- What: for every hub in net_commuting.json and every pair E-B fitted, commuters one way across the border in the
  shipped game against the published count; within 25%.
- Read: the units' new joint reports (`data/work/<unit>.joint_report.json`, `by_pack` home x work) and each join's
  "border slice" log lines. First answer T-4053's open point: each side's solve holds the other fixed, so a pair can
  differ between the two reports (mol to lum was 884 in lum-lu's and 523 in par-fr's); the check reads whichever file
  the game's market reads for that pair.
- Needs a small script (T-4053's "For Step 2" items 1-2; about 45 min of agent time) once lum-lu, zur-ch and every
  neighbour of theirs (FR, BE, DE, IT, AT) are rebuilt. China's HK and Macau rows wait for China.
- Expected: the slice hubs near their counts by construction unless the feeder cap (half a zone's workers) binds;
  a miss there means the cap, not the factor.

## 5. For her

- **Europe's commute curves** (E3's result, like Japan's B), with each country's band table before and after. Big
  figure change: the jobs stay on `hold` until she says yes.
- **Countries with no travel survey** (Spain, Poland, Switzerland, Austria, Belgium and the rest): keep their curves,
  or take the surveyed countries' new rule too? I'd follow whatever E3 shows: if every surveyed country loses its flat
  near end for the same reason Japan did, the fault is general and all of Europe should take it now, else each
  country is rebuilt twice. Needed before the first European job.
- **Italy**: at no cut it sends 2.6 times the census between its zones. If no curve gets it near, that is hers
  (her 12-07 rule).
- **Open-border factor** (E-B): the value and which pairs, with the shift in each country's crossings.
- **If her answers are not in when Vietnam ends** (about 19:30): may Bangladesh (t3033-bd-w2, about 10 h) run in the
  gap, so the cores don't sit idle? It touches no European row.
- Machine time to tell her: about 63 hours of the queue on 6 cores (est.), about 2.5 days; Britain, France, Germany,
  the Netherlands, Italy, Belgium, Austria, Switzerland and Luxembourg are the first 42 h.

What she would see in the game, once each country's job ships: commuters no longer stop at the lines between a
country's zones (more trips between the Ruhr cities, across the Randstad, around Milan and Venice, at the edges of
London and Paris); trip lengths closer to each country's travel survey; tens of thousands more people commuting into
Luxembourg from France, Belgium and Germany and into Geneva, Basel and Ticino from France and Italy (and none running
the wrong way); more trips across the easy borders E-B raises; Munich's airport (Erding) inside Munich's zone; the
airport staff fixes at Milan, Venice, Bristol, Belfast, Katowice, Athens, Stockholm, Prague, Bucharest, Oslo, Split,
Pristina, Gran Canaria and three Spanish airports.

## 6. Queue jobs (for the world-data orchestrator to paste)

Order: test small first (Switzerland, then Luxembourg: the two places the cross-border counts land), then by player
priority and size (Britain, France, Germany, the Netherlands, Italy, Belgium, Austria, Spain), then the rest. Insert
the block right after t4823-vn, in this order (the runner considers only the top ready job). All carry `hold` until
E4 is committed and she has said yes on the curves and border factors; every one is `after` t4823-vn.

Est. per job: about 75 min fixed (extracts, join, market step, freeze: Cyprus's one-row job took 100 min, a
join-only job 70-80) plus about 4.5 min a row on 6 cores (Russia 2.7, Morocco 1.9, Japan's zones 5.5) plus the solve
(par-fr 70, ber-de 45, mil-it 35 min) and 90 min for a hand chain (tyo's took 96).

| Job | Unit | Rows | est min | Folds | Note |
|---|---|---|---|---|---|
| eu-ch | zur-ch | 10 | 130 | | test small: slice for Geneva, Basel, Ticino; no cut |
| eu-lu | lum-lu | 1 | 90 | | Luxembourg's 229k |
| eu-gb | lon-gb | 62 (lon by hand) | 485 | t4876-lon-gb | |
| eu-fr | par-fr | 55 (par by hand) | 480 | | |
| eu-de | ber-de | 74 (ber by hand) | 560 | t5571-de-w1, -w2 | after t5571-de-plan; rse built alone first (`--no-join`), giver before mun |
| eu-nl | rot-nl | 16 | 160 | | |
| eu-it | mil-it | 56 | 360 | t4876-mil-it | |
| eu-be | bru-be | 11 | 135 | | |
| eu-at | vie-at | 9 | 125 | | |
| t4876-mad-es (as is) | val-es | 3 built, 41 solved | 135 | | Spain has every res-9 copy: no widening; replace its hold with the one below and add `"after": ["t4823-vn"]` |
| eu-pl | war-pl | 44 | 225 | t4876-war-pl | |
| eu-ro | buc-ro | 21 | 150 | t4876-buc-ro | |
| eu-gr | ath-gr | 14 | 130 | t4876-ath-gr | |
| eu-se | sto-se | 11 | 120 | t4876-sto-se | |
| eu-cz | pra-cz | 11 | 120 | t4876-pra-cz | |
| eu-no | trd-no | 11 | 120 | t4876-trd-no | |
| eu-hr | pri-hr | 6 | 100 | t4876-pri-hr | |
| eu-xk | psh-xk | 2 | 85 | t4876-psh-xk | |
| eu-gra | gra (gra, laz) | 2 | 85 | t4876-gra | |

Total 3,795 min, about 63 h on 6 cores (est.).

Edits beside the paste:
- `folded_into` on the 13 jobs in the folds line below (each held job's rows are in its target's `--rows`).
- `t5571-de-w2`: set `"after": ["t5571-de-plan"]` (its `t5571-de-w1` is folded too, and a folded job's `after` must be
  done or in the target's chain). `t5571-de-plan`: replace its hold with the one below and give it
  `"after": ["t4823-vn"]`.
- Task ids: all say T-5549 and `--rebuild T-5549`. Her 12-10 rule is one task per country for rebuild work across
  countries: file one per country with `tasks.py add` and put its id in both `task` and `--rebuild` of that job.
- Not included: other European units with no held job (Finland, Hungary, Portugal, Ireland, Denmark, Bulgaria,
  Serbia, Bosnia, Slovakia, Albania, the Baltics, Moldova, Belarus, Slovenia, North Macedonia, Montenegro, Ukraine
  kyi-ua with t3375-kyi): they take the new values at their next rebuild (her 12-07). Kyiv's job could ride as a 20th.
- `rebuildq.py check` after pasting. In memory today: 0 new problems (the one standing problem, t4876-hoc-vn, is
  Vietnam's).

Hold text for all of them:
`T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended`

## 7. Simpler options

- **One job for several small countries** saves about 75 min of fixed cost per job folded (about 12 h over the ten
  smallest), but bends her one-task-per-country rule: hers.
- **A joint solve on merged packs** (no res-9 copy needed). merge_cells keeps every zone's sums, and the M0 dry solves
  on merged packs matched Japan's shipped solve (1.176M against about 1.17M). If the other join steps
  (cross-pack outings, pair files) don't need res-9 cells either, the countries whose curves don't change would need
  only their held rows and a join: about 13 h saved, about 25 h if curve changes can go in by a header re-solve
  (notes/T-5548.md K's cheaper jp-all). Unchecked: a 30-minute read-only look at world_run's join and
  `cross_everyday` would say. Tooling, so only if she asks.

VERDICT: simplest as planned; simpler exists only through tooling (merged-pack solves) or folding countries into
shared jobs, both her call.

## Appendix: the paste (one job per line), then the folds

```json
[
{"id": "eu-ch", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "after": ["t4823-vn"], "what": "the whole solve unit of Switzerland, zur-ch (10 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), then the join and a freeze", "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "zur,vux,brx,aag,stg,luz,gee,vai,tci,tgu", "--rebuild", "T-5549", "--jobs", "{cores}", "--port", "6393"], "need_gb": 1, "est_min": 130, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds nothing; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-lu", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "after": ["t4823-vn"], "what": "the whole solve unit of Luxembourg, lum-lu (1 row), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), then the join and a freeze", "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "lum", "--rebuild", "T-5549", "--jobs", "{cores}", "--port", "6393"], "need_gb": 0.5, "est_min": 90, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds nothing; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-gb", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "rows": ["lon"], "after": ["t4823-vn"], "what": "the whole solve unit of Britain, lon-gb (62 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), then the join and a freeze", "cmd": ["{py}", "-I", "trainworld/tools/chain.py", "{py}", "-I", "trainworld/pipeline/build_city.py", "lon", "--then", "{py}", "-I", "trainworld/pipeline/world_run.py", "step", "pack_gate", "stations", "lon", "--extracts", "europe/united-kingdom/england", "--then", "{py}", "-I", "trainworld/pipeline/world_run.py", "step", "places", "lon", "--then", "{py}", "-I", "trainworld/pipeline/routes.py", "lon", "--extracts", "europe/united-kingdom/england", "--workers", "{cores}", "--then", "{py}", "-I", "trainworld/pipeline/world_run.py", "step", "merge_cells", "lon", "--then", "{py}", "-I", "trainworld/pipeline/everyday_rates.py", "lon", "--then", "{py}", "-I", "trainworld/checks/pack_gate.py", "lon", "--then", "{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "man,lee,bir,not,new,gla,liv,por,she,car,bel,bry,dev,sta,lei,clc,was,ead,sul,nrw,cah,eae,nor,woc,bop,mda,eat,lic,weh,cie,wil,ceh,oxf,hak,fli,glo,miu,smr,ess,cnw,eak,bek,cum,abe,shr,cea,ese,hih,eao,wew,cet,nom,chy,nrh,eal,mkx,mit,ney,bef,arw,iso", "--rebuild", "T-5549", "--jobs", "{cores}", "--port", "6393"], "need_gb": 4, "est_min": 485, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds t4876-lon-gb; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-fr", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "rows": ["par"], "after": ["t4823-vn"], "what": "the whole solve unit of France, par-fr (55 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), then the join and a freeze", "cmd": ["{py}", "-I", "trainworld/tools/chain.py", "{py}", "-I", "trainworld/pipeline/build_city.py", "par", "--then", "{py}", "-I", "trainworld/pipeline/world_run.py", "step", "pack_gate", "stations", "par", "--extracts", "europe/france/ile-de-france", "--then", "{py}", "-I", "trainworld/pipeline/world_run.py", "step", "places", "par", "--then", "{py}", "-I", "trainworld/pipeline/routes.py", "par", "--extracts", "europe/france/ile-de-france", "--workers", "{cores}", "--then", "{py}", "-I", "trainworld/pipeline/world_run.py", "step", "merge_cells", "par", "--then", "{py}", "-I", "trainworld/pipeline/everyday_rates.py", "par", "--then", "{py}", "-I", "trainworld/checks/pack_gate.py", "par", "--then", "{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "lil,mar,lyo,bor,tou,nic,loi,clv,vxx,pas,int,pum,huv,ise,maf,mrt,sei,hea,dbs,ill,bsr,tan,pys,pyi,crm,mol,sbk,fin,drx,mie,vee,ois,gar,hat,lor,mob,doe,ved,loe,ain,eur,hte,coe,vau,som,cte,soe,yne,ais,cex,hup,htc,ces,loz", "--rebuild", "T-5549", "--jobs", "{cores}", "--port", "6393"], "need_gb": 4, "est_min": 480, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds nothing; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-de", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "rows": ["ber"], "after": ["t4823-vn", "t5571-de-plan"], "what": "the whole solve unit of Germany, ber-de (74 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), then the join and a freeze; rse is built alone first without Erding (the giver before mun, T-5571)", "cmd": ["{py}", "-I", "trainworld/tools/chain.py", "{py}", "-I", "trainworld/pipeline/build_city.py", "ber", "--then", "{py}", "-I", "trainworld/pipeline/world_run.py", "step", "pack_gate", "stations", "ber", "--extracts", "europe/germany/brandenburg", "--then", "{py}", "-I", "trainworld/pipeline/world_run.py", "step", "places", "ber", "--then", "{py}", "-I", "trainworld/pipeline/routes.py", "ber", "--extracts", "europe/germany/brandenburg", "--workers", "{cores}", "--then", "{py}", "-I", "trainworld/pipeline/world_run.py", "step", "merge_cells", "ber", "--then", "{py}", "-I", "trainworld/pipeline/everyday_rates.py", "ber", "--then", "{py}", "-I", "trainworld/checks/pack_gate.py", "ber", "--then", "{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "rse", "--rebuild", "T-5549", "--no-join", "--jobs", "{cores}", "--port", "6393", "--then", "{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "dor,fra,col,ham,mun,stu,mah,nur,han,dus,reb,drd,stn,bdz,rge,bif,stc,eru,oru,ssx,bun,pss,bmb,frr,lig,rse,bmx,heo,aui,sbr,wur,hle,gix,ere,dad,rst,guh,mde,rut,gex,sdx,fud,klh,but,osk,oba,auu,hid,myn,lne,lut,mcn,vop,vix,trb,kss,zwi,nex,wer,hrz,clp,bic,rve,ing,pab,gtt,wei,ems,asb,luk,bkn,kle,obr", "--rebuild", "T-5549", "--jobs", "{cores}", "--port", "6393"], "need_gb": 5, "est_min": 560, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds t5571-de-w1, t5571-de-w2; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-nl", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "after": ["t4823-vn"], "what": "the whole solve unit of the Netherlands, rot-nl (16 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), then the join and a freeze", "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "rot,ams,utr,nro,ane,zul,wed,zui,flv,vew,nrf,twe,kop,ove,noe,nox", "--rebuild", "T-5549", "--jobs", "{cores}", "--port", "6393"], "need_gb": 1, "est_min": 160, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds nothing; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-it", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "after": ["t4823-vn"], "what": "the whole solve unit of Italy, mil-it (56 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), then the join and a freeze", "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "mil,rom,nap,tur,bea,frn,gno,bbp,bre,udn,pgi,pdo,caw,bai,pae,trv,rvn,pma,ltn,rgg,sle,psc,cmx,ver,tno,vic,bnt,ven,ano,ssi,aez,lec,cgr,mod,psx,nvr,agg,avl,mct,scu,cos,cbc,alx,pav,reg,cun,lxx,mes,trn,fog,boz,mav,tra,son,veb,vao", "--rebuild", "T-5549", "--jobs", "{cores}", "--port", "6393"], "need_gb": 3, "est_min": 360, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds t4876-mil-it; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-be", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "after": ["t4823-vn"], "what": "the whole solve unit of Belgium, bru-be (11 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), then the join and a freeze", "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "bru,ant,lie,crr,get,ktj,nmu,hss,bge,leu,tuh", "--rebuild", "T-5549", "--jobs", "{cores}", "--port", "6393"], "need_gb": 1, "est_min": 135, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds nothing; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-at", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "after": ["t4823-vn"], "what": "the whole solve unit of Austria, vie-at (9 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), then the join and a freeze", "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "vie,liw,grx,ins,moi,kla,saz,nrd,wev", "--rebuild", "T-5549", "--jobs", "{cores}", "--port", "6393"], "need_gb": 1, "est_min": 125, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds nothing; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-pl", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "after": ["t4823-vn"], "what": "the whole solve unit of Poland, war-pl (44 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), then the join and a freeze", "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "war,kat,kra,poz,lod,nwo,msw,kic,bio,zio,osr,rzs,lbl,jee,byg,opl,olz,sze,szi,tro,ink,stz,bik,kli,kox,wab,gda,ryb,chk,skw,trz,rad,pio,lsy,osw,elb,cze,ksk,pws,sed,sdl,pil,gru,ssk", "--rebuild", "T-5549", "--jobs", "{cores}", "--port", "6393"], "need_gb": 2, "est_min": 225, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds t4876-war-pl; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-ro", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "after": ["t4823-vn"], "what": "the whole solve unit of Romania, buc-ro (21 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), then the join and a freeze", "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "buc,tmi,prv,iai,sbx,doj,mmr,clj,suv,bcx,vlc,mbg,glt,bov,buz,cns,tem,ags,bih,cls,tce", "--rebuild", "T-5549", "--jobs", "{cores}", "--port", "6393"], "need_gb": 1, "est_min": 150, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds t4876-buc-ro; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-gr", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "after": ["t4823-vn"], "what": "the whole solve unit of Greece, ath-gr (14 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), then the join and a freeze", "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "ath,the,lri,evo,irl,grv,lam,sbm,evs,aci,klm,les,ker,chl", "--rebuild", "T-5549", "--jobs", "{cores}", "--port", "6393"], "need_gb": 1, "est_min": 130, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds t4876-ath-gr; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-se", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "after": ["t4823-vn"], "what": "the whole solve unit of Sweden, sto-se (11 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), then the join and a freeze", "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "sto,vag,skn,osg,jok,upp,das,vab,vrm,kae,got", "--rebuild", "T-5549", "--jobs", "{cores}", "--port", "6393"], "need_gb": 1, "est_min": 120, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds t4876-sto-se; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-cz", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "after": ["t4823-vn"], "what": "the whole solve unit of Czechia, pra-cz (11 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), then the join and a freeze", "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "pra,str,krv,jio,mok,use,jic,olo,plz,zli,kjv", "--rebuild", "T-5549", "--jobs", "{cores}", "--port", "6393"], "need_gb": 1, "est_min": 120, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds t4876-pra-cz; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-no", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "after": ["t4823-vn"], "what": "the whole solve unit of Norway, trd-no (11 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), then the join and a freeze", "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "osl,vea,svg,trd,stf,vef,inn,nod,age,meo,tlk", "--rebuild", "T-5549", "--jobs", "{cores}", "--port", "6393"], "need_gb": 1, "est_min": 120, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds t4876-trd-no; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-hr", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "after": ["t4823-vn"], "what": "the whole solve unit of Croatia, pri-hr (6 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), then the join and a freeze", "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "gdz,ose,spi,vaz,pri,krz", "--rebuild", "T-5549", "--jobs", "{cores}", "--port", "6393"], "need_gb": 0.6, "est_min": 100, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds t4876-pri-hr; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-xk", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "after": ["t4823-vn"], "what": "the whole solve unit of Kosovo, psh-xk (2 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), then the join and a freeze", "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "psh,pzr", "--rebuild", "T-5549", "--jobs", "{cores}", "--port", "6393"], "need_gb": 0.4, "est_min": 85, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds t4876-psh-xk; every member lacks a res-9 copy since 12-07, so the whole unit builds"},
{"id": "eu-gra", "task": "T-5549", "kind": "rebuild", "min": 2, "writes": ["packs", "registry"], "locks": "own", "backup": false, "after": ["t4823-vn"], "what": "the whole solve unit of Gran Canaria and Lanzarote, gra (2 rows), built again under the no-cut rule, Europe's commute curves and border factors (T-5548), with the published cross-border worker counts (T-5547), then the join and a freeze", "cmd": ["{py}", "-I", "trainworld/pipeline/world_run.py", "run", "--rows", "gra,laz", "--rebuild", "T-5549", "--jobs", "{cores}", "--port", "6393"], "need_gb": 0.6, "est_min": 85, "hold": "T-5548 Europe plan (notes/T-5548-europe-plan.md): lift only after the values landing (no cut, Europe's curves, Schengen factors) is committed and t4823-vn has ended", "note": "notes/T-5548-europe-plan.md; folds t4876-gra; every member lacks a res-9 copy since 12-07, so the whole unit builds"}
]

[{"id": "t4876-lon-gb", "folded_into": "eu-gb"}, {"id": "t5571-de-w1", "folded_into": "eu-de"}, {"id": "t5571-de-w2", "folded_into": "eu-de"}, {"id": "t4876-mil-it", "folded_into": "eu-it"}, {"id": "t4876-war-pl", "folded_into": "eu-pl"}, {"id": "t4876-buc-ro", "folded_into": "eu-ro"}, {"id": "t4876-ath-gr", "folded_into": "eu-gr"}, {"id": "t4876-sto-se", "folded_into": "eu-se"}, {"id": "t4876-pra-cz", "folded_into": "eu-cz"}, {"id": "t4876-trd-no", "folded_into": "eu-no"}, {"id": "t4876-pri-hr", "folded_into": "eu-hr"}, {"id": "t4876-psh-xk", "folded_into": "eu-xk"}, {"id": "t4876-gra", "folded_into": "eu-gra"}]
```
