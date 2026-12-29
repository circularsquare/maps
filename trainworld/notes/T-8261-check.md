VERDICT: simplest

1. No simpler model exists: saved bus routes store only polylines and `kinds` ([early.rs:104-129]), and the road graph is loaded on demand by the drawing tool ([roadGraph.ts:1-5]). One pure interval calculation (`busWay.ts`) shared by arrows (T-8261) and Direction (T-8262) adds no saved state, second model, or repair step.
   rule: A bus or ferry line shows arrows only where it runs one way, and in Direction view each stretch takes the colour of its direction (or two-way grey where it runs both ways on the same road); exceptions: separate carriageways stay one-way however close they look at the current zoom (keep — Anita's explicit ask so divided streets keep arrows); ferry landings stay plain grey (keep — no boat runs along a landing spur).

2. edit time ok — per-loop spatial index avoids all-lines scans, **provided** the computed intervals are cached per `l.route` (e.g. a `WeakMap<number[], ...>`): `BusLayer.rebuilt()` invalidates `this.built = null` on any single bus, BRT-station, or passage edit ([busLayer.ts:696]), and `local(a)` then loops over all `this.lines` ([busLayer.ts:710-729]). Keying by `l.route` also survives anchor moves and ridership-only `LineStats` updates.

3. derived state: none — intervals are a pure function of `l.route` (keyed by the immutable `routeLL` array reference, so no manual refresh or drop points exist), consumed by both displays; Direction colouring calls existing `directionRgb` ([directionColour.ts:51-64]) directly.

4. visible: as asked — T-8261 shares the existing bus/ferry arrow path ([busLayer.ts:536], [ui-map.md:524]), and Anita's T-8262 ask explicitly names buses "and maybe ferries" ([TASKS.md:267]).

5. limits: ok — Step 1's stop condition is a geometric check against the 2.5 m tolerance, not a fixed speed or memory number; no track rules, refusals, penalties, or test limits are loosened or removed.

6. gaps: three small implementation gaps to fix before launch:
   - `THIN_M` in [busRoads.ts:59] is currently unexported (`const THIN_M = 2.5`); export it and add `app/src/map/busRoads.ts` to Production files.
   - `BusLayer.local()` ([busLayer.ts:713,752-774]) currently reserves `cuts(l)` only for `this.profit && l.built` and does not know `s.paint`. For Landing 2, always include the one-way loop's two-way interval boundaries in `cuts(l)` (merging with `stops` when `this.profit` is active) so toggling Direction needs no geometry rebuild, and initialize `segColours` ([busLayer.ts:1255-1265]) to `-2` for `direction` so ferry landings (`FLAG_SPUR`) stay plain grey.
   - Plan body lines 32, 45, and 47 still say "1 ground metre" / "the metre" (superseded by Call 1's 2.5 m); make sure the worker follows Call 1.
   - Verified on master: `demandSelector.trackDirectionTip` has one caller ([DemandSelector.tsx:126]); doc headings `### Track display` ([ui-map.md:319]) and `## Bus lines` ([ui-map.md:497]) and stale arrow figures ([ui-map.md:524-529] vs [oneWayMarks.ts:28], [busLayer.ts:118]) match; changelog area `schematic` is valid ([changelog-style.md:12]); worker commands match [worker_allowlist.py] and the app-logic budget ([CLAUDE.md:119]); 2-run stop rule is present ([T-8261-plan.md:51]).

### Specific questions

- **Is the 2.5 m reason sound?** Mostly yes, with two geometric caveats. It fixes the plan's own provisional 1.0 m (which would have missed Belgrade line 237 at 1.024–1.025 m, [T-8261-plan.md:40]) and matches the single-sided Douglas-Peucker bound `THIN_M = 2.5` ([busRoads.ts:59,469], [roadGraph.ts:908-929]): on a normal curve both chords cut inward so two passes stay within 2.5 m. Caveats: (a) on an S-curve where outward and return legs keep opposite inflection vertices, two independently thinned passes of the same road can theoretically exceed 2.5 m (up to `2 * THIN_M = 5 m`), though rare; (b) on a curve of two very narrow parallel carriageways (e.g. 4 m apart), the outer chord cutting inward by up to 2.5 m can bring the drawn lines within 2.5 m — Step 1 checking real tiles is the right gate for this.
- **Does any other code already know which parts of a bus loop run both ways?** No. Nothing computes two-way intervals along a bus route. Existing sim code is stop-point only and uses different rules: `route_stop_ways` ([lines.rs:1606-1649], backing `LineStats.oneWayAt`) merges opposite passes within `NEAR_PASS_M = 25.0 m` ([bus.rs:861]), which deliberately treats opposite sides of a divided street as one two-way stop; `HandRoute::two_ways` / `ways_from` ([bus.rs:1060-1099]) checks only at a placed Manual stop and uses `SAME_POINT_M = 1.0 m` ([bus.rs:1144]), which would miss the 1.025 m Belgrade offset.

## Goals

Neither T-8261 nor T-8262 carries a numbered goal ([TASKS.md:263-268]).
goals: none further away ([GOALS.md:1-58]).

CHECK: PASS WITH FIXES
