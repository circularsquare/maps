VERDICT: simplest

1. Single-file pipeline update reusing existing tables and helpers (`FIGURES`, `STILL_STANDING`, `LEFT_OUT`, `KINDS`, `ICONS`, `NATURE`, `is_famous`, `famous_nature`, `gone_ids`) in [attractions_json.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/attractions_json.py), with no parallel model or fallback; `PATTERN` and `NATURE_PATTERN` both change so `GONE_CACHE` and `NATURE_CACHE` invalidate automatically ([attractions_json.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/attractions_json.py#L349-L391)).
rule: Attractions are standing, visitable sights sized by their published yearly visitor count or Wikipedia readership, with valleys needing a published count and uncounted peaks of 6,000 m or more drawing nobody; exceptions: official closing date (`P3999`) shuts only `BUSINESS` (keep: without it, ~20 standing churches/cathedrals closed under Soviet/Chinese rule vanish), `STILL_STANDING`/`LEFT_OUT` hand entries (keep: without them, standing places like Bibi-Heybat Mosque vanish and shut/demolished places or whole coasts appear), `FIGURES` `AREA_MAX` exemption for Mount Siguniang and Mesa Verde (keep: without it, low nearby population cuts their published counts), valleys with another `NATURE` class like canyon or national park stay without `FIGURES` (keep: without it, Grand Canyon/Antelope Canyon would drop).

2. edit time ok
Offline Python pipeline, unit tests, and docs only ([T-8722-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8722-plan.md#L164-L170)); no `sim/`, `app/`, or `app/src/game/attractions.json` edits in this landing.

3. derived state: none
No runtime cache or state kept in sync across edits; `it["climb"]` is computed once in `nature_places` from Wikidata `P2044` heights and read once in `famous_nature` ([aj3.py](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/attrrun/aj3.py#L939-L990)).

4. visible: as asked
controls: none new
Code-only landing (`app/src/game/attractions.json` is not written until the later data run, [T-8722-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8722-plan.md#L182)); no UI, strings, or controls added.

5. limits: ok
No speed/memory stop numbers and no track rules touched. Narrowing `P3999` in `gone_ids` to `BUSINESS` ([aj3.py](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/attrrun/aj3.py#L415-L417)) keeps closed businesses out while genuinely shut non-businesses are handled by `P576`, `GONE_STATES`, `DESTROYED`, or the 7 added `LEFT_OUT` entries ([T-8722-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8722-plan.md#L75-L85)), and removing `Q1138494` ("historic county of England") from `NATURE` fixes a misclassified Q-id.

6. gaps: none
- Readers: `git grep` across `trainworld/` confirms only [test_attractions.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_attractions.py) calls `gone_ids`, `is_famous`, `famous_nature`, or `pageviews`; `app/src/game/attractions.ts` only reads `attractions.json` and `ICONS` key order ([attractions.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/attractions.ts#L12-L16)), which is unchanged.
- Master claims & allowlist: all named symbols, `aj3.py`, `test_aj3.py` (24 tests: 20 existing + 4 new), and doc headings (`M31a`/`M35` in [demand-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-rules.md#L78-L82), "Which places are attractions" in [data-register.md](file:///C:/Users/anita/projects/maps/trainworld/docs/data-register.md#L518)) exist. Done commands (`test_attractions.py`, `py_compile`, `ruff check`) are allowed for both Gemini and Claude ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L195-L205), [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L282)). Note: the optional `diff` inspection command on [T-8722-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8722-plan.md#L6) is allowed for Claude ([claude_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/claude_agent.py#L72)) but not Gemini (which can read both files directly); `attractions_json.py` itself is not in `PIPELINE_READS` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L49-L60)), matching Done-when step 1 ("No data run").
- New tests: [test_attractions.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_attractions.py#L1-L2) already cites `docs/data-register.md "Which places are attractions"`.

## Goals

Task [T-8722](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L33-L36) has no `{goal:...}` head tag; the plan names D3 ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L56): "Beaches and other attractions count as places people travel to.").
goal D3: true after this plan (code-only landing leaves `attractions.json` unchanged; stays true).
goals: none further away

CHECK: PASS
