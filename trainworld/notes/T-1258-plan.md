# T-1258 plan — Medical visits where few hospitals are mapped

One pipeline landing, one Gemini Neon worker, **65–80 minutes**. Rebuilding the world waits for its normal schedule.

**Scope and uncertainty.** I checked master `bfe43e78d`. The requested `t7697e` tree has gone, but its country-data landing is `f223c7d02` (`trainworld/notes/landings.jsonl:2153`), and that document is unchanged on master. The proposed fallback addresses missing hospital capacity. It cannot guarantee that most outings stay inside an administrative county. The game draws destinations across pack boundaries, and a pack can contain several counties. The acceptance check must distinguish those two claims.

No goal needs relaxing. No new refusal, rollback, control or save conversion.

## Simplest model and invariant

**Each pack distributes its national estimate of hospital beds once, first to mapped hospitals up to their existing caps, then across residents for the beds left over.**

- Keep the existing national rate, pooled hospital estimates, proportional redistribution and site caps.
- Give every remaining bed the existing 1,000 annual visits. Share those visits in proportion to cell population. Add them directly to `medical_visits`.
- A pack with no hospitals has its whole estimate left over. A pack with enough mapped capacity has nothing left over. Clinics, doctors and dentists retain their existing sizes.
- Use the same rule everywhere. Population is already available in every populated pack. It reaches inhabited places where neither jobs nor facilities are mapped.
- A country switch, county-seat lookup, estimated hospital records and a second destination draw would each require additional information. The existing cell array holds the entire answer.
- Simply lifting the hospital cap would concentrate still more visits at the few mapped sites.

This follows `trainworld/docs/demand-rules.md:6–18`, `trainworld/docs/country-data.md:7–30,231–259` and `trainworld/docs/demand-worldwide.md:423–440`.

**On the edge.** The national total is a defensible measure of missing capacity, but it misses uneven mapping where enough hospitals exist together in one corner. Do not introduce another fallback to cover that case in this landing.

## What master actually has

Read-only counts from the local `trainworld/data/packs/` headers, binary arrays and market files. No downloads.

| Measure | Current local result |
|---|---:|
| Packs with medical data worldwide | 4,953 |
| Packs whose hospital caps cannot accommodate the national estimate | 371, containing 443.48M residents |
| Mainland CN packs | 716, containing 1,406.22M residents |
| CN packs that would receive the fallback | 221, containing 332.55M residents |
| CN packs with no mapped facility | 21 |
| CN packs where most zones keep zero medical visits | 7 |
| Residents of zero-share zones across CN | 48.67M |
| Of those, residents reached by this fallback | 29.61M |
| Of those, residents outside this fallback | 19.06M |

The capacity count uses each header's hospital count and population with `trainworld/pipeline/hospital_beds.json:35–37,208–211` and the existing national-rate lookup. It is an estimate from rounded header populations.

- Across CN, the 8.25M recorded daily medical outings crossing packs travel approximately **19.4 km median, 39.8 km at the 90th percentile**.
- From the 221 affected packs, 3.81M such outings travel **22.8 km median, 42.3 km at the 90th percentile**.
- These are outing-weighted straight-line distances between the recorded 6 km market squares. They exclude within-pack trips. Their source is `trainworld/pipeline/market_zones.py:841–849` and `trainworld/sim/src/demand/cross.rs:724–741`.
- For residents of zero-share zones in those 221 packs, the population-weighted mean distance to the nearest own-pack medical cell is **68.3 km**. That is a different measure from actual trip distance.
- Xundian (`xud`) has one hospital for 1.81M people. Its zero-share zones contain 953,258 residents, averaging 92.4 km from the nearest own-pack medical cell.
- Gulin (`gli`) has 11 hospitals and enough total capacity, yet 1.34M residents in zero-share zones. Keep it as the counterexample.

The earlier figures in `trainworld/TASKS.md:507–510`, `trainworld/notes/someday.md:39` and `trainworld/notes/T-1150.md:522–530` describe an older build. `cnu` is absent locally.

## Done when

Before building, record these acceptance conditions.

- The medical enrichment tests pass, including conservation of hospital draw, the existing caps and the unchanged well-covered case.
- In the affected rural fixture, most medical outings from the affected population stay in their own county. Compare against master using the same origins and county definitions.
- The affected fixture's share of residents with zero own-pack medical draw falls, and its medical outings crossing packs fall against master.
- Check the destinations for an obviously wrong result, especially a concentration in an empty cell or disappearance of a mapped hospital.
- If actual county membership cannot be established from the local township outlines, report that limitation and leave the county goal unverified. A pack-share improvement alone cannot close it.

The county check is the uncertain part. The local outlines exist at `trainworld/data/raw/tier0/china_townships/townships.fgb`. County identifiers come from `trainworld/pipeline/china.py:67–73,162–163,209–215`. Use them for measurement only.

## Changes

1. `pipeline/enrich_medical.py`, `size_hospitals` — calculate the national target even with no hospitals. Return the existing scale figures with zero allocated beds in that case. Preserve the existing allocation when hospitals exist.
2. `pipeline/enrich_medical.py`, new `medical_draw` — combine located facility visits and the remaining national hospital estimate in the existing cell array, using the population array already read by `main`. Calculate the remainder from the allocation at full precision before writing floats.
3. `pipeline/enrich_medical.py`, `main` — retain facility location checks before adding the spread. Keep the audit's facilities, omitted records and location coverage about mapped facilities alone. Include the spread in the final draw total. Make dry reporting describe the same allocation.
4. Keep the existing treatment of an off-cell mapped hospital. Its omission must still count against the location check. The fallback must never hide a broken lookup.
5. Update the module explanation, medical rule, demand summary and China's coverage note. No wiki page currently states the hospital sizing rule.

## Readers and single owners

Paths below start at `trainworld/`. These are the grep results for the affected allocation, cell array, audit and entry point.

| Thing and single owner | Readers |
|---|---|
| National hospital allocation — `pipeline/enrich_medical.py:195` | `pipeline/enrich_medical.py:237,239,245`, `pipeline/hospital_beds.py:171,174,176–177` |
| Medical enrichment entry point — `pipeline/enrich_medical.py:224` | `pipeline/build_city.py:1104`, `pipeline/canada.py:607`, `pipeline/enrich_all.py:36`, `pipeline/tier0.py:1187`, `pipeline/enrich_medical.py:307` |
| Existing cell array — `pipeline/enrich_medical.py:284` | `pipeline/merge_cells.py:88`, `checks/pack_gate.py:122,712`, `sim/src/demand/cross.rs:184,196`, `sim/src/demand/everyday.rs:1271,1343` |
| Cell-array test fixtures | `sim/src/demand/everyday/tests.rs:608`, `sim/src/demand/trip/tests.rs:28` |
| Medical audit and bed metadata — `pipeline/enrich_medical.py:286–301` | `pipeline/hospital_beds.py:40,45`, `checks/pack_gate.py:514–525,590–591` |
| Existing jobs-only fallback — `pipeline/enrich_medical.py:277–283` | `pipeline/enrich_medical.py:278,287`, `docs/demand-worldwide.md:435–436` |

The archived reader `notes/archive/t1000-1499/t1163_border.py:70` needs no change. The array's format and meaning remain compatible. The hospital survey continues to report mapped hospitals.

## Deletes

- Delete the separate no-facilities jobs spread, its special coverage message and its documentation.
- Delete the empty-hospital early return that discards the national target.
- Keep no alternative jobs spread, minimum-site threshold, China override or replacement hospital list.
- No save model changes. Saves already contain player inputs and recompute demand from versioned packs (`trainworld/SPEC.md:402–405`).

## What the player will see

After the affected places are rebuilt, people living far from mapped hospitals can make medical visits closer to home. Fewer will have to travel to another city solely because medical facilities are missing from the map. Real mapped hospitals still attract visits. The number of medical outings people make stays the same.

## Not asked for

Should we also investigate places like Gulin, where enough hospitals are mapped overall but nearly all are in one part of the pack?

That investigation stays outside this build.

## Rules, edit time and derived state

- **Track rows added 0, removed 0, rewritten 0.** No track rule applies (`trainworld/docs/track-rules.md:1–5`). Track 4, 8 and 9 remain unchanged (`trainworld/GOALS.md:8–34`).
- Amend existing demand row M30, `trainworld/docs/demand-rules.md:72`, preserving the existing four sizes. Proposed wording, 27 words.
  > Annual medical visits follow beds (1,000 each), clinics (10,000), doctors (4,000) and dentists (3,000). Beds left after hospital caps are spread by population.
- **Edit time** — one vector allocation during pack enrichment. No new scan over stops, pairs or lines, cache bypass, preview work or save pass. Existing destination sampling and purpose counts remain. A changed draw can change the merged cells and crossing pairs at rebuild, so unchanged runtime cost is unproven.
- **Derived state** — no new persistent state. The existing medical array owns destination weights. Recreate its existing downstream products through the normal build.
- Preserve the border factors and trip rates. Demand and world data 6 remains an acceptance constraint (`trainworld/GOALS.md:52–58`).

## Production files

- `trainworld/pipeline/enrich_medical.py` — `size_hospitals`, `main`, `medical_draw` (new).
- `trainworld/pipeline/test_enrich_medical.py` — `MedicalDraw` (new test class).
- `trainworld/docs/demand-rules.md`
- `trainworld/docs/demand-worldwide.md`
- `trainworld/docs/country-data.md`
- `trainworld/SPEC.md`

## Tests and done command

Copy the facility mocking and geometry helpers from `trainworld/pipeline/test_enrich_medical.py:16–27,78–135`. Cite **School, airport, medical and attractions** (`trainworld/docs/demand-worldwide.md:372`) in the new test comments.

- One capped hospital distributes precisely its missing bed draw, with the hospital still capped.
- No hospitals, including a clinic-only pack and a completely empty facility list, uses the same allocation.
- Enough hospital capacity leaves the existing draw unchanged.
- An omitted facility cannot improve reported mapped coverage through the spread.
- Repeating enrichment produces the same draw without accumulating the fallback.

Done command from the maps root:

`venv/Scripts/python.exe trainworld/pipeline/test_enrich_medical.py`

Master passed all four existing tests. The worker allowlist permits the command for Gemini and Claude under `t1258`. I checked it with the temporary-directory path supplied in memory because this read-only session prevents Python's normal temporary-directory probe.

Use `xud` from `trainworld/data/built/res9/xud.json` and `.bin` as the real sparse fixture, with `dnc` for no hospital and `gli` for sufficient capacity. If it doesn't reproduce in 2 runs, stop and report the shape you need.

Pipeline-only worker tests. No game run, benchmark, WASM build or standing check. The budget table has no dedicated pipeline row (`trainworld/CLAUDE.md:114–127`). The actual county comparison and downstream pair comparison need the world-data rebuild owner. I have not verified a worker-allowed command for that comparison or run the proposed model.

## Rebuild and estimate

- Code and tests can land now. Do not edit shared packs or download data.
- At the next scheduled rebuild, enrich the affected original resolution-9 packs, then rerun merging, the affected solve units' cross-everyday draw, kept shares, market products and normal gates. Include affected neighbours. A header-only update would leave stale demand (`trainworld/pipeline/packio.py:73–80`, `trainworld/pipeline/merge_cells.py:80–98`, `trainworld/docs/world-run.md:32–36`).
- The hospital pool, source extracts and national rate table need no rebuild. Other countries can take the worldwide rule on their next rebuild.
- Keep the code landing separate from the rebuild verification. If the county comparison fails, T-1258 remains open. Do not add a second allocation rule in response.
- **Gemini Neon, 65–80 minutes** for code, tests and docs. T-6920 took 29 minutes from launch to landing (`trainworld/notes/launches.jsonl:1513`, `trainworld/notes/landings.jsonl:1075`). T-7837 took 14 minutes for a smaller extract fix (`trainworld/notes/launches.jsonl:2477`, `trainworld/notes/landings.jsonl:1826`). This estimate includes additional conservation tests and documentation. It excludes the scheduled data run.

**Review status.** The allocation is the simplest model I found. The county outcome and rebuild measurement remain unverified, so this is not yet a complete acceptance check. No files were changed.

VERDICT: simplest
