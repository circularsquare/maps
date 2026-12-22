VERDICT: simplest

1. One flat `[trips, rail, walk, noWay]` row per purpose in `PURPOSE_KEYS` order replaces three separate layouts across city ([everyday.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/everyday.rs#L2423-L2447)), market ([exports.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/exports.rs#L539-L580), [marketParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/marketParts.ts#L1-L28)), and places ([selection.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/selection.rs#L1516-L1573)). All old layouts and fallbacks are deleted (`marketParts.ts`, `everyday_by_place`, `kind_walks_all`, `unr_total`, `everyday_walks_all`, `Period.{trips,walk,unr}`), and leaving `trip_bands` out is simpler because it bins by distance and scope rather than mode.

2. edit time ok
   Removes two existing scans: `kind_totals` no longer re-scans `self.pairs` ([everyday.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/everyday.rs#L2441-L2445)), and `trip_bases` no longer re-scans `self.m.everyday` ([exports.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/exports.rs#L209-L215)). `e_base` shrinks from `np * KIND_COUNT` to `KIND_COUNT` ([build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/intercity/build.rs#L674-L679)), and `bare_part_summary` in `marketFigures` is O(`KIND_COUNT`) and only needed when `parts.length > 1`.

3. derived state: none
   The per-purpose rows in `Period` replace `Period.{trips, walk, unr}` ([everyday.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/everyday.rs#L862-L871)) and are written at the same four sites (`solve`, `estimate`, crowding rounds, `cap`: [everyday.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/everyday.rs#L2075-L2310)).

4. visible: as asked
   No UI controls, text, or unasked features are added; only the two weekend ratio blends named in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L766-L769) (weekend No route and per-place outings) move slightly, while weekday figures, line riders, and money stay identical.

5. limits: ok
   Stop rules compare line count and dumped loads against master in the same run ([T-5993-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5993-plan.md#L56-L58)), with no fixed speed or memory numbers, no removed penalties or test limits, and 0 track rule rows touched.

6. gaps: two small fixes needed in the plan
   - **City `summary` rail summation vs byte-identical check:** Section 2 says "`Period` stores the rows ... `rail` stays as its own total, still added in pair order" and "`summary` adds columns" ([T-5993-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5993-plan.md#L25-L27)), while Section 9 requires the city `summary` to be byte-identical to master ([T-5993-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5993-plan.md#L162)). Summing column 1 of the rows in purpose order instead of reading `s.rail` (pair order, [everyday.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/everyday.rs#L1509-L1514)) can differ by ULPs and fail that check. Fix: specify that `summary` reads `s.rail` for slot 2 and sums columns 0, 2, 3.
   - **Minor citation slip:** Section 9 cites "`notes` for T-6065" ([T-5993-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-5993-plan.md#L166)), which is actually [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L763-L765) (no `notes/T-6065.md` exists).
   - Verified clean: all readers in Section 3 match `git grep` across `sim/`, `app/`, `pipeline/`, and `checks/`; all Section 9 commands are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L205-L209) and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L271-L335) (checked by reading the allowlist, since Python execution is unavailable in this read-only review); budget row "Trip figures, sim" matches [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L188); and line 170 includes the 2-run stop instruction.

## Goals

No goal tag on `T-5993` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L766)).

goals: none further away

CHECK: PASS WITH FIXES
