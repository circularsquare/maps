# T-1258 — Medical visits where few hospitals are mapped

**Call made mid-build, 12-29 06:49 (orchestrator, answering t1258's question 1):** Your pick is right: keep the jobs fallback, only when a pack has no mapped facility and nothing is spread. Use today's exact test (total <= 0) together with spread visits <= 0, never visits.sum(), so a single omitted facility still behaves as now. Your tree was cut just before the rewritten plan was committed, my mistake. Read the current one, which has rule (d) in full, at C:/Users/anita/projects/maps/trainworld/notes/T-1258-plan.md and its check at C:/Users/anita/projects/maps/trainworld/notes/T-1258-check.md; ignore the copies in your tree and don't edit them. If you built anything from the old plan (such as deleting the jobs fallback), bring it in line. Question: "The plan on disk predates (d) and deletes the jobs fallback. pack_gate.py requires medical outings everywhere. For packs with zero facilities and national target at or below cap_max_beds, (d) alone leaves zero draw. Keep the existing jobs fallback only when there is no facility and no excess (my pick so only 89 CN and 25 KP change), or delete it and accept zero draw, or another rule?"

## Simplest model

**Spread only the estimated beds left over beyond the capacity of one maximum-sized hospital.** Use the existing 4,000-bed ceiling, worldwide, without a country switch or a neighbour lookup.

For each pack, calculate `spread_beds = max(0, national_beds − allocated_beds − cap_max_beds)`.

Give each spread bed 1,000 annual visits, distributed by resident population into the existing `medical_visits` array. Preserve mapped facilities and their existing sizes. Where nothing spreads, preserve today's draw, including the jobs fallback for completely empty packs.

The reasoning is that one neighbouring hospital could plausibly explain a local shortfall. A shortfall larger than any single hospital the model allows is stronger evidence of missing destinations.

**On the edge.** The 4,000-bed ceiling is an existing number, but using it as an allowance for neighbouring care is a new modelling judgement. There is no evidence that exactly one neighbouring hospital serves each pack. The advantage is substantial protection against small-pack mistakes without another geographic model.

This replaces the unconditional spread in `trainworld/notes/T-1258-plan.md:9–22` and addresses the objections in `trainworld/notes/T-1258-check.md:19–23`.

## 1. Worldwide audit

I read 4,953 local medical headers and summed their binary `pop` arrays in double precision. For each pack, the shortfall is the positive difference between estimated beds and hospital count times the existing site cap.

Sources are `trainworld/pipeline/enrich_medical.py:156–172,191–221,233–246` and `trainworld/pipeline/hospital_beds.json:35–39`. The figures measure possible capacity under the game rule, not actual hospital beds.

The percentage is the affected packs' combined shortfall divided by **all packs' estimated beds in that country**. Residents and beds are rounded independently.

| Country | Affected / total packs | Residents | Beds left | National share | No hospital |
|---|---:|---:|---:|---:|---:|
| Afghanistan | 18/48 | 10,573,339 | 3,701 | 27.22% | 18 |
| Bangladesh | 6/141 | 2,678,438 | 2,464 | 1.62% | 6 |
| Brazil | 1/178 | 101,706 | 256 | 0.05% | 1 |
| China | 221/716 | 332,548,120 | 838,746 | 10.59% | 24 |
| Egypt | 22/73 | 15,945,928 | 16,903 | 14.01% | 22 |
| Honduras | 1/15 | 434,447 | 230 | 4.31% | 1 |
| Indonesia | 7/207 | 2,719,400 | 2,226 | 0.59% | 6 |
| India | 22/781 | 26,720,597 | 19,986 | 0.90% | 11 |
| Iraq | 1/38 | 173,059 | 183 | 0.38% | 1 |
| North Korea | 27/29 | 20,866,062 | 231,086 | 70.87% | 14 |
| Philippines | 2/99 | 244,015 | 237 | 0.22% | 2 |
| Pakistan | 42/196 | 30,292,555 | 19,084 | 13.00% | 42 |
| Syria | 1/15 | 180,030 | 257 | 0.86% | 1 |
| **Total** | **371/4,953 worldwide** | **443,477,695** | **1,135,359** | | **149** |

Outside China, 150 packs contain 110,929,575 residents. Of those packs, 125 lack hospitals and 98 lack any mapped medical facility.

### Ten largest shortfalls worldwide

| Pack | Country | Residents | Hospitals | Beds left | Name source, `trainworld/pipeline/zones_shipped.json` |
|---|---|---:|---:|---:|---:|
| Phyongsan `phy` | KP | 1,163,098 | 0 | 14,888 | 3293 |
| Sinchon `sch` | KP | 1,120,403 | 0 | 14,341 | 3729 |
| Xingyi `xgy` | CN | 2,539,131 | 0 | 14,295 | 4732 |
| Huichon `hut` | KP | 1,099,412 | 0 | 14,072 | 1703 |
| Hamhung `hmh` | KP | 1,328,696 | 2 | 14,007 | 1625 |
| Tanchon `tco` | KP | 1,064,217 | 0 | 13,622 | 4230 |
| Sunchon `sny` | KP | 1,135,056 | 1 | 13,029 | 4011 |
| Enshi `enh` | CN | 2,799,269 | 2 | 12,760 | 1227 |
| Chongjin `chj` | KP | 1,211,890 | 2 | 12,512 | 783 |
| Qi `qaa` | CN | 2,204,004 | 0 | 12,409 | 3500 |

### What the distribution suggests

- **Strong evidence of thin mapping** in North Korea and rural China. North Korea's high national rate also magnifies its shortfall (`trainworld/pipeline/hospital_beds.json:456–459`).
- **Widespread local gaps** in Afghanistan, Egypt and Pakistan. Their many completely empty packs suggest missing mapping, although their national capped capacity is ample.
- **Mixed coverage** in India, Indonesia and Bangladesh. India includes Mehsi, 3.26M residents served by one mapped hospital, alongside much smaller gaps.
- **Isolated gaps beside substantially better supplied packs** include Villanueva beside San Pedro Sula, Ar-Rastan beside Homs, Tooz Khurmato beside Kirkuk, Barili beside Cebu City and Borba beside Manaus.
- Those neighbouring packs have 28, 37, 42, 50 and 80 hospitals respectively. Borba's enormous geography makes adjacency particularly weak evidence of accessible care. Mapun in the Philippines is an isolated island case.
- Names and centres are in `trainworld/pipeline/zones_shipped.json:5,312,571,739,1627,2093,2578,2839,3691,4399,4591`. The arrays cannot establish actual referral patterns or prove a country well mapped.

## 2. Compare the rules

For (c), I used same-country pack boundaries touching or within 0.00001 degrees, including the pack itself, from `trainworld/data/packs/<id>.boundary.geojson`. Sum each member's existing capped capacity and estimate separately. Spread the pack's own shortfall only if the neighbourhood is short too. This is a reproducible geographic proxy, distinct from the simulation's 80 km reach.

| Rule | China packs | Residents | Other packs | Residents |
|---|---:|---:|---:|---:|
| (a) Every positive pack shortfall | 221 | 332,548,120 | 150 | 110,929,575 |
| (b) Also require national capacity shortage | 0 | 0 | 27 | 20,866,062 |
| (c) Also require neighbouring capacity shortage | 61 | 99,351,445 | 31 | 21,591,786 |
| **(d) Spread only beds beyond one 4,000-bed allowance** | **89** | **144,403,125** | **25** | **19,785,174** |

Counts describe packs receiving the new spread. Neighbouring packs' eventual trip figures may change indirectly.

- **(a)** Helps Xundian and Dancheng, but puts 230,000 additional annual visits on Villanueva's homes despite four existing facilities and nearby San Pedro Sula.
- **(b)** Helps Phyongsan but misses all China. China has 26.09M beds of theoretical capped capacity against 7.92M estimated. Only North Korea passes this test.
- **(c)** Helps Dancheng and Xingyi but excludes Xundian. Its neighbouring packs include Kunming's 79 hospitals, giving 198,000 possible beds against 88,178 estimated across the group. Outside China it selects North Korea's 27, Al Fashn, Mapun, Pulau Morotai and Simeulue.
- **(d)** Helps Xundian, Dancheng, Xingyi and Phyongsan. All 25 non-Chinese cases are North Korean. It leaves every other country's medical weights unchanged in this snapshot. It spreads 203,490 estimated beds in China and 126,250 elsewhere.

Choose **(d)**. It addresses both requested fixtures, avoids the observed small-pack problem and needs no new source, neighbour graph, build ordering or stored eligibility flag. Its cost is missing genuine smaller gaps, including Mehsi and many rural Chinese packs. Gulin remains the counterexample where sufficient capacity is concentrated geographically.

## 3. Implementation

1. In `trainworld/pipeline/enrich_medical.py:195–221`, calculate rate, target and cap before the empty-hospital case. Return zero allocated beds, zero raw beds, zero capped sites and zero scale for an empty list. Calculate `target / raw.sum()` only for positive raw totals.
2. In `trainworld/pipeline/hospital_beds.py:164–177`, skip `if not hosp` before sizing and `max()`. The survey remains a report of mapped hospitals. The gate already handles an empty list at `trainworld/checks/pack_gate.py:513–525`.
3. In `trainworld/pipeline/enrich_medical.py:224–301`, retain the population vector, calculate the spread once at full precision and add it proportionally after checking mapped locations. Require positive population before dividing by it.
4. Calculate `located_share` from mapped visits alone before spreading, using 1.0 when mapped total is zero. Preserve the existing omission refusal. An omitted hospital still consumes its allocation.
5. Use the existing jobs fallback only when both mapped draw and spread are empty. Never add jobs on top of a spread. Keep facility counts and audit records mapped-only, report final draw separately and make dry reporting agree.
6. Keep the existing array and metadata structure. No synthetic hospitals, new destination sampler, country list, runtime branch, save conversion or track rules.
7. Correct the module explanation and `trainworld/docs/demand-worldwide.md:423–440`, `trainworld/docs/country-data.md:258–259` and `trainworld/SPEC.md:109–130`.

**M30**, replacing `trainworld/docs/demand-rules.md:72` under its one-sentence limit at line 34:

> Annual visits total 1,000 per hospital bed, 10,000 per clinic, 4,000 per doctor and 3,000 per dentist, with missing beds beyond 4,000 shared by population.

## 4. What the player will see

People in places with very few mapped hospitals can make medical visits closer to home. Fewer long medical journeys should reach distant cities. Some outings disappear because their new destination is less than 500 m away. Mapped hospitals still attract visits, but their share of visits can fall.

I estimated this in memory using current merged cell coordinates and populations, existing medical weights, the proposed spread, and nearby Chinese packs' destinations within 80 km. Each origin draws in proportion to `medical_visits × exp(−distance/2000)`. I removed draws below 500 m without redistributing them.

| Fixture | Under 500 m, before → after | Mean retained distance, before → after |
|---|---:|---:|
| Xundian `xud` | 0.19% → 17.19% | 39.27 → 3.26 km |
| Dancheng `dnc` | 0.02% → 5.37% | 21.88 → 3.74 km |

At the packs' 0.044 weekday rate, approximately 13,531 and 4,648 additional daily outings respectively fall below the cutoff. Xundian also had 1.29% of origin weight without a reachable destination in this approximation before spreading.

These are estimates from direct cell draws. The real zone sampler, merging, distance fade and cross-pack calculation can change them. The 2 km decay belongs to `trainworld/sim/src/demand/purpose.rs:225–235`, despite the stale 5 km metadata at `trainworld/pipeline/enrich_medical.py:294`. The cutoff and fade are at `trainworld/sim/src/demand/everyday.rs:237–243,283–299,440–443` and `trainworld/sim/src/demand/lengths.rs:31`.

Fixture inputs are `trainworld/data/packs/xud.json:20–38,132–136,544–550,612–620` and `trainworld/data/packs/dnc.json:20–38,132–136,644–648,710–725`, with their matching binary arrays.

## 5. Tests and acceptance

Add allocation tests to `trainworld/pipeline/test_enrich_medical.py` using the existing mocks at lines 16–27 and 120–134. Cover empty hospitals, clinic-only packs, completely empty packs, exactly 4,000 left, above 4,000, sufficient capacity, mapped omission coverage, repeat enrichment and the empty survey.

Run `venv/Scripts/python.exe trainworld/pipeline/test_enrich_medical.py`. No implementation or test run was performed during this read-only review.

Done when the tests pass, mapped caps and unchanged cases hold, and the rebuilt rural fixtures show fewer zero-share residents and fewer cross-pack medical outings, with most retained medical outings staying in their own county.

Measure county membership using `trainworld/data/raw/tier0/china_townships/townships.fgb` and the county field described in `trainworld/pipeline/china.py:67–73,159–163,207–216`. Compare identical origins before and after. Report retained volume, under-500 m loss and retained distance alongside county share. If county membership cannot be established, leave that goal unverified. The actual task is `trainworld/TASKS.md:475–478`.

## 6. Next scheduled rebuild

Re-enrich the affected original resolution-9 packs, currently 89 Chinese and 25 North Korean packs. Regenerate their audits, merge cells again and rebuild dependent pack products. `trainworld/pipeline/packio.py:73–80` refuses ordinary replacement on merged packs, and `trainworld/pipeline/merge_cells.py:80–97` uses medical weights to decide merging.

Rerun affected solve units, including those drawing on changed fixed neighbours. Regenerate cross-everyday pairs and kept shares in both pack copies, market products and normal gates, settlement and freeze. See `trainworld/pipeline/cross_everyday.py:9–13,76–83`, `trainworld/pipeline/market_zones.py:841–849` and `trainworld/docs/world-run.md:17–37`.

No new hospital pool, national rates, extracts or downloads. No additional work on the player's edit path. Runtime costs after merging remain unmeasured.

One pipeline landing for code, tests and documentation, estimated 70–90 minutes excluding the scheduled rebuild and county verification. No files changed or data downloaded.

VERDICT: simplest
