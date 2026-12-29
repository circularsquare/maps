**Not built as planned (world data orchestrator, 2026-12-29).** The rule moves two cities, has a cliff at 10 million people and lifts Moscow's Central Okrug from 17.2% to 19.4% of the city's jobs, where a published study says about 40%. The proxy looks too flat in most big cities, so a diagnosis (notes/T-791.md) first tests it against places with published counts.

# T-791 plan — Put more jobs in big cities’ business districts

**One landing, Gemini Neon, 55–70 minutes.** Read-only planning against master `6ec000f57`. Paths below start at the repository root.

**Difference from the requested result:** The proposed rule makes Moscow more concentrated, but the measured improvement falls short of the published central district figure. I could not verify a complete Mosstat workplace table. This is a general proxy improvement, with the remaining uncertainty stated below.

No goal moves further away. No player refusal, rollback, save conversion or track change.

## Simplest model and invariant

**One invariant:** In a planned city of at least 10 million people whose jobs come entirely from the proxy, the share of jobs assigned by population follows the country's reported share of own-account and family workers, up to 50%. Below 20%, the difference goes to non-residential buildings.

- Keep the existing blend everywhere else. Keep the existing default when the country has no figure.
- The size definition follows the [UN definition of a megacity](https://www.un.org/en/desa/latest-urbanization-data-reveal-world%E2%80%99s-most-populous-cities), using the population already stored in the plan.
- Keep the OSM weight unchanged below 20%. Increasing it would change the place cap as well.
- No centre coordinates, distance multiplier, business district detector, separate Moscow rule or redistribution pass.
- Simply removing the population floor worldwide would also change small towns. Raising the height exponent would favour tall buildings over mid-rise centres. Neither addresses the requested scope as directly.
- **On the edge:** the distinction at 10 million is a judgement. The evidence supports changing large cities, but does not establish a sharp transition at that population.

The starting principles are `trainworld/docs/demand-rules.md:6-18`. The existing floor is documented in `trainworld/docs/country-data.md:86-90` and implemented in `trainworld/pipeline/plan_config.py:99-106`.

**Track rules:** 0 added, 0 removed, 0 rewritten. No track rule applies. `trainworld/GOALS.md:19-21`, `trainworld/docs/track-rules.md:1-8`.

## What the local packs show

Measured from the shipped binary cell arrays, using `trainworld/pipeline/read_pack.py:28-40`. Figures are cumulative percentages of each pack's jobs, by straight-line distance. The last column is the population share for comparison.

| City and job source | Within 5 km | Within 10 km | Within 20 km | People within 5 km |
|---|---:|---:|---:|---:|
| Moscow, proxy | 13.62 | 31.92 | 70.42 | 5.75 |
| London, BRES | 33.19 | 45.04 | 64.08 | 6.21 |
| New York, LODES | 21.24 | 32.97 | 50.07 | 6.51 |
| Tokyo, economic census | 15.36 | 28.55 | 45.30 | 3.01 |
| Beijing, proxy | 10.60 | 30.10 | 62.51 | 6.56 |
| Istanbul, proxy | 14.64 | 33.57 | 64.11 | 7.75 |
| Cairo, proxy | 11.55 | 31.31 | 58.62 | 10.56 |
| Jakarta, proxy | 14.08 | 31.12 | 54.04 | 4.93 |
| New Delhi, proxy | 9.79 | 28.71 | 68.48 | 4.27 |

- Centres used were the Kremlin, Charing Cross, Times Square, Tokyo Station, Tiananmen, Taksim, Tahrir, the National Monument and Connaught Place respectively. These are measurement choices only.
- Moscow's stored origin is northeast of the Kremlin. Using it as the business centre would distort the comparison. `trainworld/pipeline/zones_shipped.json:2829`.
- Pack sources are `trainworld/data/packs/mos.json:293-307`, `lon.json:314`, `nyc.json:314`, `tyo.json:307`, `bei.json:307`, `ist.json:307` and `cai.json:307` in that same directory.
- The packs have different commuter sheds. Moscow's central jobs-to-residents concentration is 2.37 times the pack average, against London's 5.34, New York's 3.26 and Tokyo's 5.10. This is stronger evidence than comparing their raw percentages alone.

## Moscow by okrug

I intersected the local cells with the twelve Moscow outlines in `trainworld/data/raw/admin_totals/RU/ru_units.gpkg`, whose source and construction are described in `trainworld/tools/country/russia_census.py:6-16,32-36`.

Percentages below are of jobs **inside Moscow's twelve okrugs**, excluding the surrounding pack. The last two columns replay the saved signals before airport staffing.

| Okrug | Shipped | Master replay | Proposed replay |
|---|---:|---:|---:|
| Central | 17.18 | 17.17 | 19.35 |
| Northern | 10.20 | 10.21 | 10.52 |
| North-Eastern | 9.36 | 9.36 | 8.74 |
| Eastern | 10.22 | 10.22 | 9.79 |
| South-Eastern | 10.19 | 10.19 | 10.14 |
| Southern | 12.93 | 12.93 | 13.08 |
| South-Western | 8.57 | 8.57 | 8.37 |
| Western | 8.82 | 8.83 | 8.43 |
| North-Western | 5.96 | 5.96 | 5.31 |
| Zelenogradsky | 1.42 | 1.42 | 1.25 |
| Novomoskovsky | 4.06 | 4.05 | 4.01 |
| Troitsky | 1.10 | 1.10 | 1.01 |

- A [published Moscow agglomeration study](https://journals.rudn.ru/economics/article/view/23899/en_US) reports 40% of the capital's jobs in the Central Administrative Okrug. Its underlying figures and coverage are older. I would not treat that as a current Mosstat target.
- The local Russian census table contains residents, not workplace counts. `trainworld/docs/data-register.md:172`. I found no complete published current okrug workplace series that I could verify without downloads.
- **Caps moved zero Moscow jobs** in the master replay. They also move zero under the proposed blend. The existing airport adjustment moved 23,891 in the shipped build, separately. `trainworld/data/packs/mos.json:307`, `trainworld/pipeline/tier0.py:837-855`, `trainworld/pipeline/enrich_airports.py:337-377`.

## Which cities change

I checked planned rows against the current country hooks, hand configurations and locally cached World Bank series.

| Shipped city | Building / OSM / population today | Proposed | Measured effect |
|---|---|---|---|
| Moscow | 30 / 50 / 20% | 45.07 / 50 / 4.93% | 797,772 jobs change cell in the replay |
| Johannesburg | 30 / 50 / 20% | 38.34 / 50 / 11.66% | 245,471 jobs' allocation weight transfers from population to buildings |

- Moscow's replay within 5, 10 and 20 km changes from 13.65 / 32.01 / 70.61% to **15.40 / 34.91 / 71.66%**.
- Within 1 km of Moscow City business district, jobs rise from 34,613 to 39,343. The busiest individual signal cell rises from 9,007 to 12,831.
- Johannesburg's saved signal file is absent. Its figure is the change in allocation weight, not a measured count of jobs changing cell. Its shipped total is 2,943,303. `trainworld/data/packs/joh.json:302-314`.
- All other identified shipped cities retain their weights. Seoul has a hand configuration (`trainworld/pipeline/build_city.py:359-372`). Taipei lacks the national figure. Beijing, Cairo and Istanbul already exceed the floor. Published workplace counts remain untouched.
- Moscow and Johannesburg's stored planned populations are 17,734,628 and 11,493,993. `trainworld/pipeline/world_plan.json:2447-2455,11532-11540`.
- Kinshasa and Luanda lack local packs and cached figures. Their future eligibility is uncertain.

## What the player will see

After a rebuild, more people will travel to work in central Moscow and its business districts. Residential neighbourhoods will supply fewer workplace destinations. The same rule will shift Johannesburg's jobs towards non-residential buildings. Existing services may carry different numbers of passengers. The cities' total jobs stay the same.

**Nothing changes on today's map when this code lands.** Moscow needs its own rebuild, as `trainworld/TASKS.md:516-519` says. Keep the build separate from this worker and respect the Russia hold in `trainworld/notes/someday.md:41`.

## Not asked for

Would you like a separate investigation into published workplace counts for Moscow’s twelve districts, given how much of the central concentration the general rule still misses?

## Changes

- `trainworld/pipeline/plan_config.py`, `job_blend` — own the new lower end of the blend. Accept the qualifying planned population, preserving the existing behaviour for callers without one. Keep the existing rounding and upper interpolation.
- `global_config` and `with_country_keys` — establish eligibility once when the country hooks are known. Keep the blend lazy. Supply the planned population only for a qualifying pure proxy. Preserve country overrides and hand settings.
- Keep `tier0.blend_of` as the sole resolver. The existing caps, source description, cell weights and airport staffing consume the resolved blend unchanged.
- Update the current rule in the country data, world run and hand-build documentation. Add its placement rule to the demand table under “Who travels and where to”. The wiki currently describes commute pull, without stating this allocation formula (`trainworld/wiki/read/who-travels.md:5-7`).

## Readers and single owners

Search of Python callers on master. Every path below starts with `trainworld/`.

| Thing and owner | Readers found |
|---|---|
| Planned blend — `pipeline/plan_config.py:99` `job_blend` | `pipeline/plan_config.py:164`, `pipeline/admin_totals.py:345` |
| Global config — `pipeline/plan_config.py:150` | `pipeline/plan_config.py:147,186`, `pipeline/test_guests.py:219` |
| Country keys — `pipeline/plan_config.py:129` | `pipeline/plan_config.py:147`, `pipeline/build_city.py:544`, `pipeline/test_guests.py:206` |
| Configured `job_blend` — `pipeline/tier0.py:830-834` resolves it | `pipeline/plan_config.py:194`, `pipeline/tier0.py:709,1083,1093` |
| Resolved host blend — `pipeline/tier0.py:1093` | `pipeline/tier0.py:1094,1097,1102,1104-1105,1111` |
| Capped shares — `pipeline/tier0.py:837` | `pipeline/tier0.py:863,1104` |
| Cell allocation — `pipeline/tier0.py:857` | `pipeline/tier0.py:1097,1102`, `pipeline/admin_totals.py:346,350`, `pipeline/guests.py:92` |

The diagnostic in `admin_totals.dry_jobs` compares a published table with its country proxy. Preserve its current country-only call. Hand-set blends at `pipeline/build_city.py:328,384` stay independent.

## Deletes

Remove the unconditional 20% minimum for qualifying planned proxies. Remove the superseded wording from the three documentation locations. No parallel allocation system, city list, catch-up pass, migration or compatibility path. Saves store player inputs and use versioned packs (`trainworld/SPEC.md:402-404`).

## Edit time and derived state

- **Edit time OK.** One build-time choice using an existing population and cached national figure. No new cell pass, whole-world scan, cache bypass, save work, preview or edit work.
- **Derived state none added.** Existing signal caches remain valid because the OSM weight and place cap stay fixed. Regenerate jobs and downstream demand through the usual rebuild. No new cache or invalidation rule.

## Production files

- `trainworld/pipeline/plan_config.py` — `job_blend`, `global_config`, `with_country_keys`
- `trainworld/pipeline/test_industrial_jobs.py` — `Rule`, new blend and eligibility tests
- `trainworld/docs/country-data.md` — Jobs
- `trainworld/docs/world-run.md` — A planned city
- `trainworld/docs/adding-a-city-by-hand.md` — Jobs at work
- `trainworld/docs/demand-rules.md` — Who travels and where to
- `trainworld/notes/T-791.md` — **new**, measurements, sources and rebuild instructions

## Done command and tests

From the worker tree root:

- `venv/Scripts/python.exe trainworld/pipeline/test_industrial_jobs.py`
- `node trainworld/checks/gates.mjs --change feature`

Both commands returned Gemini and Claude permission through the allowlist's `verdict` function. The standalone checker could not discover a writable temporary directory in this read-only session, so I supplied the existing temporary directory in memory. Master's industrial suite passed all three tests. I did not run the writing gates.

- **Fixture:** extend `trainworld/pipeline/test_industrial_jobs.py:14-18,25-48` and copy the signal and mock pattern from `trainworld/pipeline/test_guests.py:31-59`. Cite `docs/country-data.md` “Jobs”.
- Test the reported Russian share, Johannesburg's share and the 10-million boundary. Check exact conservation, unchanged OSM weight, unchanged cap and unchanged published-count, missing-data, above-floor and smaller-city cases.
- Test the resolved planned config with and without a jobs hook, including repeated resolution. Preserve existing guest and hand settings.
- **Done when** those tests pass and a same-input Moscow replay increases both Central Okrug and Moscow City jobs over master, conserves all jobs and passes the existing job-cell limits (`trainworld/checks/pack_gate.py:87-93,800-805`). Stop and report any failure. Do not tune to the published 40%.
- **Budget:** pipeline-only, following `trainworld/notes/T-7689-plan.md:151-159`. No game checks, Rust suite, benchmark, map build, solve or freeze. No existing game-check result is owed. Have the world orchestrator check Johannesburg's spatial result at its rebuild before shipping.

## Estimate and builder

**Gemini Neon, 55–70 minutes, one landing.** T-7721 took 8 minutes and T-7495 took 69 minutes from launch to landing (`trainworld/notes/launches.jsonl:2317,2151`, `trainworld/notes/landings.jsonl:1683,1526`). Allow most of the time here for eligibility tests, the replay and documentation. The rebuild is separate operational work.

The remaining uncertainty is how much closer Moscow should be to its published concentration and whether Johannesburg's result looks sensible. Neither justifies adding a second allocation model.

VERDICT: simplest
