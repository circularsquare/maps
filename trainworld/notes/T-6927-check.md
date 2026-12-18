VERDICT: simplest
- One owner (`zone_size(rule)` in [plan_zones.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/plan_zones.py)) returns `(floor(km2), cap(km2), dead_keep)`—flat for CHN/TWN/IND and the land curve for every other country—and deleting the 38 redundant `"floor": 500_000, "cap": 1_500_000` copies in [country_rules.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/country_rules.py#L67-L285) leaves one source of truth with no repair stage.

edit time ok
- Pipeline only; no `app/` or `sim/` code is touched. Inside `zone_groups`, summing `km2[i]` over a zone's units is already done in `full(z)` ([plan_zones.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/plan_zones.py#L264-L266)).

derived state: none
- Floor and cap are computed directly from unit areas (`km2` in `zone_groups`, `zby[i].geom.area / 1e6` in `mend_zones`); nothing new is stored or kept in sync.

visible: as asked
- Nothing changes until a country's next rebuild (Syria, Lebanon and Jordan take it on their first build); dense countryside zones then follow Anita's five points and 3x cap, with metro-neighbour leftovers explicitly kept out of scope under "Not asked for".

limits: ok
- No fixed speed or memory stop rules. Replaces the flat 0.5M/1.5M defaults per Anita's 12-17 call while keeping `BIG_ZONE_KM2` (Montana, Fairbanks), `DEAD_KEEP` at 400,000 for the curve (so dead space is unchanged), and CHN/TWN/IND's 1M/2.5M rules.

gaps: four minor fixes to the brief/docs; all production readers match our search (`ZONE_FLOOR`/`ZONE_CAP`/`DEAD_KEEP`/`zone_groups`/`mend_zones`/`ZONE_RULES` in [plan_zones.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/plan_zones.py), [country_rules.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/country_rules.py), [world_plan.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_plan.py#L136-L151)).
- **Done command step 2 (`nocache` mismatch):** running `world_run.py step world_plan zones --countries LB --out <scratch>/lb.json` directly calls [plan_sources.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/plan_sources.py#L687-L707) `gb_units`, which writes the shared `.pkl` cache if missing/stale. To skip writing the shared cache "as `zone-sizes/capture.py` does", run a scratch wrapper patching `gb_units` (as [capture.py](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/zone-sizes/capture.py#L19-L33)) or drop the no-cache requirement.
- **Done command step 1 (pickle shape & `:637`/`:682`):** [capture.py](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/zone-sizes/capture.py#L43) pickles a 5-tuple `(units, free, region, a, kw)` where `a` holds the 15 remaining positional args (not 18 top-level items). Also note [variants.py](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/zone-sizes/variants.py#L27-L41) did not patch `plan_zones.py:637` (ring-cut join) or `:682` (FUA reunion), leaving them at fixed `2_304_000`; if Egypt's count differs from 37, check `:682` first, and clarify that `:682` evaluates the cap on the remaining zone's land as pieces are shed.
- **`mend_zones` log line ([plan_zones.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/plan_zones.py#L1330)):** when `best` is `None`, there is no single touching zone's joined cap to print (the plan says "the log line names that cap"); use wording like `"touching no zone within the cap"`.
- **Doc miss:** [zones.md](file:///C:/Users/anita/projects/maps/trainworld/docs/zones.md#L155) still says `"so it has no 1.5M zone size cap"` (update alongside the other `docs/zones.md` lines).

goals: none further away
- [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L103-L105) carries no `{goal:...}` tag on T-6927. Track, Lines, and Demand/world-data goals are untouched; rebuilt dense countryside packs (~3-4M max) stay well below existing metro packs (up to 30M), so no step-sized slowdown under Performance 1-3, and no new refusal or undone edit.

CHECK: PASS WITH FIXES
