# T-8749 plan: zone builds ask QLever for Wikidata's figures

Planned 2027-01-01 by world data, against today's master. Track rules, edit time, controls and saves: don't apply. No string, no changelog item.

## Finding
- `query.wikidata.org` answered 403 to `tier0.wikidata_students` in batch 5 (Chennai, Kochi). Any zone with a university or airport whose answer isn't saved fails its build the same way.
- QLever (`https://qlever.dev/api/wikidata`) is a public copy of Wikidata. `attractions_json.py` and `world_field_build.py` ask it already, under `netget.UA`.
- Proof (scratch/batch5/wdq.py, 01-01): tier0's own student question for 400 universities with saved answers gave 399 the same and one newer (2026 in place of 2025). The question needs its prefixes declared there; Wikidata's server knew them by itself.

## Model and invariant
**Every pipeline question to Wikidata goes through one function, `netget.wikidata(query, **kw)`, which asks QLever.**
- It puts the standard prefixes (wd, wdt, p, ps, pq, pqv, rdfs, wikibase, xsd) before the query, posts it with `netget.UA` and `Accept: application/sparql-results+json` through `netget.request` (so the retries, `cached_only` and `require_download` stay as they are), and returns the answer's rows (`results.bindings`).
- The saved answers keep their files, keys and form, so nothing is asked again.
- Why nothing simpler: changing only the address would fail on the missing prefixes, and adding them in four places makes four copies.

## Steps
1. `netget.py`: `WIKIDATA = "https://qlever.dev/api/wikidata"`, the prefixes and `wikidata()`.
2. `tier0.py`: `wikidata_students`, `wikidata_parents` and `wikidata_labels` call it; `WIKIDATA` there goes, and the source lists name `https://www.wikidata.org` (a source is the data, and the license is Wikidata's CC0).
3. `enrich_airports.py`: `wikidata_rows` calls it in place of its own post and retry loop; `WIKIDATA` there goes, the same for its source lists.
4. Tests that name `tier0.WIKIDATA` or `air.WIKIDATA` take `netget.WIKIDATA`. No new test: the existing offline ones cover the callers.
5. `docs/data-register.md`: where it says how Wikidata is asked, name QLever (one line; nothing if it doesn't say).
6. **Proof, network, a few small questions**: in scratch, without writing to `data/`: `wikidata_students`, `wikidata_parents` and `wikidata_labels` for 200 saved ids each, and `wikidata_rows` for 200 airport codes through `fill_wikidata_boardings`' own rule, each against the saved answers. Report same, different, lost and new. More than 2% lost or different without a newer date: stop and report. Watch three things QLever may write in another way: a number's type, a date's form (`statement_year`, `?prec`), and `wikibase:rank`.

## Not in this task
`attractions_json.py` keeps its own `run` (t8722 is changing that file; it can call the shared function later). `tools/place_names_rules.mjs` asks Wikidata's server by hand, outside any build.

## Production files
- `trainworld/pipeline/netget.py`
- `trainworld/pipeline/tier0.py`
- `trainworld/pipeline/enrich_airports.py`
- `trainworld/pipeline/test_light_pass_airports.py`
- `trainworld/docs/data-register.md`

## Readers
`education_osm` (universities), `campus_pools.py`, `wikidata_prefill.py`, the airport step and the solve's airport answers read the saved files, whose form doesn't change. Deletes: the retry loop in `wikidata_rows`, two constants.

## Done
Pipeline tests, ruff and gates pass; the proof's table is in the report. Estimate: 30 minutes, Sonnet. Land any time after batch 5's build has ended, before batch 6.

VERDICT: simplest
