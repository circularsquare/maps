VERDICT: simplest

1. Each landing replaces or strips the source in place and deletes the old path (`packio.RETIRED_LAYER`, `brazil.survey*`, GISCO NUTS), or reuses the existing `osm` adapter in [realnet.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realnet.py#L137-L154) and `brazil.plan_jobs` in [brazil.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/brazil.py#L388), with one unified `fill_licence_ok` rule in [osm_units.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/osm_units.py#L462-L489).
   rule: Every shipped asset, pack layer, outline piece, and real-network start comes from a source whose licence allows the download; exceptions: Sao Paulo's three everyday-rate averages ([everyday_rates.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/everyday_rates.py#L45-L47)) and IPUMS commute reach (keep, pending owner reply if needed).

2. edit time ok — no landing touches `sim/` track editing, `app/` edit loops, or runtime demand calculation; all changes are static assets or offline `pipeline/` data builds.

3. derived state: `pipeline/europe_units.json` (Landing 6), derived once from GISCO NUTS + OSM relations and stored as a static table so GISCO can be deleted; not refreshed on edits because European zone groupings are fixed.

4. visible: as asked — all player-facing changes (`snap.wav` click, older 2016 satellite imagery on paid builds, round frequencies on replaced start lines, demand shifts in Sao Paulo/Monaco/Kyrgyzstan) follow directly from replacing unlicensed sources. Landing 1 lets Anita audition candidate snaps first; NY bullets remain open for Anita.
   controls: none new

5. limits: ok — no fixed speed/memory stop rules, no penalties or test limits loosened, no track rules changed.

6. gaps:
   - **Missed code readers/callers:**
     - Landing 6 misses [census_targets/write.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/census_targets/write.py#L67-L75), which imports `NUTS` from `plan_sources` and reads `RAW / "worldplan" / NUTS[0]`; deleting the GISCO file breaks it.
     - Landing 3b misses `"jobs_url"` in [build_city.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/build_city.py#L348) (points to Metro SP OD) and `survey(city)` in [brazil.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/brazil.py#L584-L586) (`__main__`), and does not note that `brazil.plan_jobs` ([brazil.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/brazil.py#L388)) takes a 5th `ufs` argument. Also, keeping Sao Paulo's three averages in [everyday_rates.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/everyday_rates.py#L45-L47) still writes `"Sao Paulo OD 2017 microdata"` into every Brazilian pack header, so `NOTICE.md` line 71 cannot simply drop it if those stay.
     - Landing 2 deletes `checks/test_pack_gate_hashes.py` without removing its row in [checks/INDEX.md](file:///C:/Users/anita/projects/maps/trainworld/checks/INDEX.md#L163).
   - **Missing / unfinished plan text:**
     - Landing 5b (Paris from OSM) is in the Section 3 table and [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L112) as a free-download blocker, but has **no prose paragraph** in Section 3 and no row in Section 1.
     - Line 83 says `"Bullets: see the question below."` — there is no question about NY bullets below (only a mention in Section 4).
     - `T-3853-credits.md` section 1's **#1 worst blocker** — China's ASPECT population grid (716 zones, [T-3853-credits.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-3853-credits.md#L17)) — is silently omitted from the plan and Section 4, with no separate task in `TASKS.md`.
     - `Production files` ([T-8532-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8532-plan.md#L93-L97)) only lists Landing 1.
   - **Worker allowlist:** [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L20-L21) and lines 49–60 refuse workers from running `pipeline/` write scripts or writing `data/packs`. The plan notes world-data session ownership for Landing 4, and should state the same for the pack/data-writing steps of Landings 2, 5, 5b and 6.

## Extra questions

- **What really ships (code & register):** Almost all claims check out: EOX 2024 ([basemap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/basemap.ts#L121), [ui-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-map.md#L27)), NUTS absent from packs ([osm_units.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/osm_units.py#L462-L479)), `fill_licence_ok` only called for `NUTS3` ([osm_units.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/osm_units.py#L221)), Kyrgyzstan's 6 zones and GHSL Ak-Suu 0.37 / Tup 2.06 ([country_rules.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/country_rules.py#L861-L875), [data-register.md](file:///C:/Users/anita/projects/maps/trainworld/docs/data-register.md#L64)), `nocar` unread by sim/app ([setup.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/api/setup.rs#L98), [packio.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/packio.py#L17)), Monaco's 38,857 / 65,117 in `nic` ([guests.csv](file:///C:/Users/anita/projects/maps/trainworld/pipeline/guests.csv#L2), [guests.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/guests.py#L97-L101)), Sao Paulo's survey jobs & `everyday_rates.py` median math (errands 0.497->0.508, social 0.291->0.328; medical also moves 0.044->0.040/0.041), `snap.wav` ([samples.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/samples.ts#L4), [NOTICE.md](file:///C:/Users/anita/projects/maps/trainworld/tools/opensource/files/NOTICE.md#L13)), and NY/London/Paris feeds ([realnet.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realnet.py#L110-L231)).
  - **One overstatement:** Section 1's London row says *"only National Rail (aubin.app) is in doubt"* while admitting in the same cell that Tube and DLR come from `railwaydata.co.uk` PDFs with unread terms (403); [lic-transit.md](file:///C:/Users/anita/projects/maps/trainworld/notes/licences-before-money/lic-transit.md#L28-L29) also marks TfL's own terms unread (403).
- **Landing order:** Mostly right (1 independent; 2 strips `nocar` + res9 before removing `RETIRED_LAYER`; 3 before 4; 6 and 7 gated on selling), **except 5b (Paris)**: Paris blocks *any* download (free or paid), whereas Landing 5 (NY/London) blocks *paid* only — so 5b should come before 5, not after.
- **Riders for live players:**
  - Landings 1, 2, 6, 7: zero rider change.
  - Landing 3+4: **Sao Paulo (`sao`) is understated** — dropping `"wfh": 0.091` ([build_city.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/build_city.py#L350)) switches `sao` from a flat 9.1% to PNAD 7.9% **plus** `vulnerable_at_home` 0.5 ([work_from_home.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/work_from_home.py#L4-L13), [data-register.md](file:///C:/Users/anita/projects/maps/trainworld/docs/data-register.md#L290)), changing total commuters as well as job locations, and solving `sao` in Brazil's Sudeste group can shift cross-boundary commutes to neighbouring zones. **Nepal (15 zones) and Turkmenistan (9 zones)** are unmeasured: replacing 177 outline pieces in Nepal and falling back to Turkmenistan's regional level (Section 5, unchecked) can shift boundary cells/riders.
  - Landings 5 & 5b: existing live player saves are untouched; for **new games**, Paris (5b) replaces the *entire* IDFM network (Metro, RER, Transilien, Tram) with OSM + default `OSM_TPH` frequencies ([realnet.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/realnet.py#L286)), which is not described in Section 1 or 3.

## Goals

No `{goal:...}` tag on `T-8532` in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L111).
goals: none further away

CHECK: PASS WITH FIXES
