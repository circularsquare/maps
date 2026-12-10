# Audit: a plan to speed up noritetsu's data builds

noritetsu (`noritetsu/` under your working folder) is a public map of every passenger rail line in the world, with a ride tracker. Its data is built per country by Python: `noritetsu/build_model.py` (which calls `along.py`, `rinf.py`, `ownership.py` and the `*_register.py` readers) and then `noritetsu/build_tiles.py`. A full rebuild of 120 countries takes hours; Russia's build alone takes about an hour and uses about 17 GB of memory.

Another model read the code and wrote a plan of speedups: `artifacts/noritetsu/build-speed-plan-2026-12-03.md`. Nothing was measured or changed. Read the plan, then read the code it names and audit it. You change nothing and run no builds.

The hard rule: a speedup must give **byte-identical output files** (lines.json, stations.json, foot, ways, along, aliases, geom/*.json, .pmtiles). A faster build that changes the map is not a speedup.

For each of the plan's 10 proposals:
1. Is the slow pattern really in the code as described? Quote the function and lines.
2. Would the proposed change give byte-identical output? Look hard for ways it wouldn't: dict or set iteration order, float summation order, ties in sorts, filters applied per section pair that a dedupe could skip, chunk boundaries, results that depend on which copy of a duplicate is kept, GEOS/shapely behaviour that differs between scalar and vectorized calls, numpy dtype changes.
3. Is the gain guess plausible, given the code and the timings in the plan?
4. Verdict: go, go with changes (say exactly which), or drop.

Then: anything bigger the plan missed, and the order you'd do the "go" items in. Keep compute low in mind: the changes will be tested on 1-2 cores, small countries first.

Answer in markdown: one section per proposal, then "Missed", then "Order". Be concrete, cite file:line. End with the line "AUDIT DONE".
