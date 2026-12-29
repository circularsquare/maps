VERDICT: simplest

1. **Simplest model:** Reusing T-8261's per-route `twoWayIntervals` ([busWay.ts]) and `directionRgb` ([directionColour.ts]) is the simplest model: no road ownership table, no new saved state, no cross-line spatial join, no edit repair.
   - **Rule:** In Direction view, each built bus or ferry route is coloured by the way it runs on each stretch (grey where it runs both ways on the same road, heading colour where it runs one way); **exceptions:** separate carriageways keep their one-way colours within 2.5 m (keep — Anita's 12-29 rule), ferry landings stay plain grey (keep — no boat runs along a landing, [ui-map.md]), planned routes keep their blueprint look (keep — matches Speed/Profit, [ui-map.md]), overlapping lines on the same road draw in layer order rather than merging into two-way grey (keep — avoids an all-lines spatial join and preserves per-line direction on selection).
   - **Several lines on one road in opposite directions:** `BusLayer.draw` draws routes opaque in `this.lines` order ([busLayer.ts], [L1020-L1031]). Where two opposing one-way lines (or a one-way and a two-way line) share the exact same road, the last line completely covers earlier ones: what the player sees is true for that topmost line (and agrees with `topSeg` hover), **not** for the hidden line(s) underneath until hovered in the resting list ([hoverRest.ts]), click-cycled ([pick.ts]), or selected (`body(-2)`). This is the same overlap trade-off buses already have in Line, Speed and Profit; merging lines across routes would add an all-lines comparison on 34k segments and obscure individual one-way routes.
   - **Parts that can be left out:**
     - `demandSelector.trackDirectionTip` ([en.json], [context.json]): Speed (`"Show track speed"`) and Profit (`"Show track profit colors"`) already colour buses and ferries without naming them in their tooltips; changing only Direction makes it inconsistent, conflicts with [text-style.md], and stales 15 translations.
     - Belgrade timing run ([T-8262-plan.md]): unnecessary (bounded from code below) and outside the App logic budget.
     - Curve-tangent shader work ([T-8262-plan.md]): leave out; one colour per segment matches `cBuf`.
     - Optional to keep or defer: `trackHover.ts` + `pick.ts` (hover `wayArrow` + busway hover reach) were not in [T-8261-plan.md], though they are small and match Direction's no-legend hover; keep the 1-line `KERBS` flag in [rendererShaders.ts] so built busways do not tint routes underneath.

2. edit time ok (once the unbudgeted Belgrade measurement at [T-8262-plan.md] is replaced by the code bound below).
   - **Colour cache on Belgrade (34,097 bus segments):** `s.shades` is `SHADES[mapShade.peek()]` ([shades.ts]), a stable object reference per theme, so adding `s.paint === "direction" ? s.shades : null` to `cKey` ([busLayer.ts]) does **0** recolouring and **0** GPU uploads on steady frames and panning (within the 100 km / `2^20` px anchor reach, [geo.ts]).
   - Entering Direction or changing theme runs `segColours` once: linear in `b.count` (~34,097 segments + at most `2 * intervals` cuts for one-way loops, ~136 KB `Float32Array` upload). Non-one-way lines (`!l.oneWay`) can fill one precomputed `dirBoth` value (`out.fill(bothCol, r[0], r[0] + r[1])`) instead of calling `directionRgb` per segment.
   - Non-bus edits skip `local()` entirely ([busLayer.ts]); bus edits hit `busWay.ts`'s `WeakMap` cache ([busWay.ts], [L38]) for every unchanged route array; switching Line ↔ Direction rebuilds no geometry because interval cuts are always in `cuts(l)` ([T-8261-plan.md]).

3. derived state: none.
   - Reuses T-8261's `WeakMap<number[], Interval[]>` keyed by `l.route` identity ([busWay.ts]) and `BusLayer`'s existing `cKey` GPU buffer cache ([busLayer.ts]). Calls `directionRgb` ([directionColour.ts]) directly rather than re-deriving colours.

4. visible: as asked (drop the unasked `demandSelector.trackDirectionTip` tooltip edit in [T-8262-plan.md] so Direction stays consistent with Speed and Profit; the hover `wayArrow` in Direction matches track Direction's no-legend hover, [ui-map.md]).

5. limits: ok. No fixed speed/memory stop rule, no penalty/rule/test limit removed or loosened, no track rules changed.

6. gaps:
   - **Budget & timing step:** [T-8262-plan.md] asks the worker to measure entering Direction and panning on Belgrade; that exceeds the App logic budget ([CLAUDE.md]: typecheck + 1 game run, no benchmarks) and [CLAUDE.md] ("Count work rather than time it"). Remove that step.
   - **Direction hover `aria-label`:** [T-8262-plan.md] says "Reuse ... existing direction labels", but `wayAt` ([trackHover.ts]) uses `trackInspector.oneTrack` (`"Eastbound track"` / `"Two way track"`, [en.json]), which calls a bus/ferry route a "track" ([CLAUDE.md]). If keeping hover `wayArrow`, pass a non-"track" label or empty decorative `aria-label` (or omit `trackHover.ts`).
   - **Busway hover callers:** `hoverPick` ([pick.ts]) is called by both [trackHover.ts] and [hoverRest.ts]; `busLayer.lineAt`'s `buswayLines` arg ([busLayer.ts]) is only called from `pick.ts:607`. In Direction `this.profit` is `null`, so `lineAt` must accept built routes on `buswayLines` without requiring `this.profit` while keeping the `this.profit?.has(id)` gate for Profit.
   - **Game check stop rule & exact commands:** [T-8262-plan.md] omits the 2-run stop instruction ("if it doesn't reproduce in 2 runs, stop and report the shape you need") and leaves the exact check commands unnamed (all standard commands — typecheck, `npm run test:ts --prefix trainworld/app src/map/busWay.test.ts`, `gates.mjs`, `i18n.mjs`, `play.mjs` — are allowed by [worker_allowlist.py]).
   - **Minor citation slips:** [en.json] and [context.json] are each off by 1 line in the plan (moot if dropping the tooltip change). `busWay.test.ts` already cites `docs/ui-map.md` "Bus lines" and "Track display" ([busWay.test.ts]). In `segColours`, starting from `out.fill(-2)` and only writing `[r[0], r[0] + r[1])` for `l.built` keeps ferry landings (`FLAG_SPUR`) plain grey automatically.

## Goals

- T-8262 carries no numbered goal tag ([TASKS.md]).
- goals: none further away ([GOALS.md]).

CHECK: PASS WITH FIXES
