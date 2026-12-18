# T-6999 plan: the Lines tab re-renders every row each game hour

**Call made mid-build, 12-18 12:13 (orchestrator, to t6999):** review findings: artifacts/trainworld/claude-reviews/t6999-review.md (FIX - 1: module-level caches keep the previous world alive after a load or new game). Fix it, rerun typecheck and gates --change fix, add a changelog item if a player would notice (the Lines tab stays smooth on big saves), and report.

Written 12-18 against master 195b11cd9 by p6999, from notes/T-6976-diagnosis.md and the d6976 CPU profiles (re-read for
this plan; the minified names map to `TrainsNow`, `MoneyToday`, `lineMoneyTip`, `LinesTab`, `scopedLists`, `figuresOf`).
Paths are under `trainworld/app/src/` unless they start with `trainworld/` or `artifacts/`. Nothing here was run.

## Goals check
No goal is made less true. Performance 1 and 2 are about edits and loading; this touches neither path (no edit, preview
or load runs any of it). No refusal, rollback or undo is added (Track 4, Track 9 untouched).

## What the frame is (from the profiles)
With the clock running, `today`, `accountVersion`, the crowding answers and the clock hour change once a game hour, and
`LinesTab` renders again: the whole body, then every row whose figures moved (every running line: riders are a rolling
24 hours). Pans re-render it too, when the viewed place or `zonesLoaded` changes. On her Asia save (280 lines, the
probe's Preact time over each profile, sparse samples, so shares rather than ms):
- **Row hovers, about 40%:** `TrainsNow` runs `crowdLevel` only for its `data-tip` (the strip, the hour plot, a line
  per period), `MoneyToday` builds `lineMoneyTip`, `RidersToday` and `GroupFigures` format their hovers. All of it for
  rows nobody is hovering.
- **The body, about 45%:** `scopedLists` (a Map of every station and bus stop, every line's stops tested against the
  zone) about 20%; `figuresOf` for every line about 18%; `sortItems` over every line in the world about 16%; the
  per-line city sets (`stationCity` for every stop) about 8%; building every row's props about 12%.
- The rest is Preact diffing the rows.

## Simplest model and invariant
- **Invariant: a render of the Lines tab does work for the rows it draws, and nothing else per line.** A hover's text
  is made when the pointer is on it. Whatever depends only on the lines, stations, zones and sort (the scope, each
  line's cities, the gear's choices, the order) is kept while those are the same objects, so the hour turning
  rebuilds none of it.
- **Why nothing simpler works.** The rows really do change every hour (their riders), so "re-render only rows that
  changed" saves little on its own: the cost is what each render does besides the changed text. Building tips on
  hover alone removes about 40%; the kept lists take most of the body.
- **The next model, not in this landing:** in the world scope (the camera over empty ground, where her complaint is)
  all 280 rows are drawn, so a per-row cost of figures plus diffing stays. If the check shows that over about 50 ms,
  the follow-up is "rows scrolled out of the dock don't re-render for figures" (only what's on screen), which means
  rows reading their own figures from signals instead of props. Bigger (drag and drop, groups); only on that result.
- **Track rules:** none touched. Rows added 0, removed 0.

## Changes
- **ui/tip.ts, new `LazyTip` component** (one owner for "a hover made on demand"): renders its element with the
  given class and children and no text in `data-tip`; on `pointerenter` (which comes before the `pointermove` that
  `startTips`' `move` reads, and before a touch `pointerdown`) it sets `data-tip` from its `make()`; after a render
  while the element matches `:hover` it sets it again, so the `MutationObserver` in `startTips` refreshes a hover
  that is showing as the hour turns. `startTips`, its selectors and `overChrome.ts` are unchanged.
- **ui/LinesTab.tsx**
  - `TrainsNow`, `MoneyToday`, `RidersToday`, `GroupFigures`: their `data-tip` goes through `LazyTip` (the type and
    city cells' hovers are a name each and stay as they are). `TrainsNow`'s class still needs only `periodLoad` and `crowdClass`; `crowdLevel` runs inside `make`.
    `figuresOf` stops calling `dayNote` (only the money hover reads it): the money `make` calls it.
  - `LinesTab`: `figures` is filled per line on first ask (`figure(l)`), never for every line up front. Lines are
    asked for only when they are drawn, or when the sort is by riders, money or trains (then every listed line).
  - `LinesTab`: sort only the items that are listed (`items` before sorting, not after): filtering and a strict sort
    commute, and `byHand` keeps relative order. `fullOrder` (every line, for a drag's drop) is worked out inside
    `plan` when a drag needs it. The order is kept between renders while `w.save.lines`, `tree`, the hand order,
    key, dir, scope and (for Near) the distances are the same, unless the key is riders, money or trains.
  - The per-line city sets, `modeChoices` and the city ids of `cityChoices` move into a module-level cache keyed on
    `w.save.lines`, the stations and bus stops maps and `zonesLoaded` (what `stationCity` reads); names (`tPlace`)
    stay per render, being a few dozen.
- **game/listScope.ts `scopedLists`:** kept per caller while its inputs are the same objects and values (stations,
  lines, zone, `zonesLoaded`, the centre when `near`, the selected row). The `keep` callback becomes the selected
  row's kind and id, so it can be compared. Both tabs share the cache shape (one cache per tab: StationsTab passes
  other arguments).

## Readers, from a search
- **`scopedLists`** (owner game/listScope.ts): ui/LinesTab.tsx:365, ui/StationsTab.tsx:278.
- **`crowdLevel`** (owner game/today.ts): ui/LinesTab.tsx:109 only (the line panel uses `crowdIn` and `rowDot`).
- **`lineMoneyTip`** (owner ui/MoneyText.tsx): ui/LinesTab.tsx:99, ui/inspector/schedule.tsx:696 (unchanged).
- **`dayNote`** (owner game/today.ts): ui/LinesTab.tsx:234 (moves into the money hover), ui/inspector/schedule.tsx:696.
- **`data-tip` readers** (owner ui/tip.ts): tip.ts:241 (`fill`), :274 (`move`), :311 (touch hold);
  map/overChrome.ts:8 (selector, not the dock). Other writers set the attribute themselves (map/edgeEdit.ts:220,
  ui/inspector/TrainTable.tsx:745), as `LazyTip` will.
- **`figuresOf`** (LinesTab.tsx, local): :224, :349; `figure()` readers inside LinesTab only (sort, groups, rows).
- **`endNames`** (owner game/today.ts): LinesTab.tsx:641, inspector/schedule.tsx:404, :474.
- **`listStats`** (dev counters, owner game/listScope.ts): LinesTab.tsx:270, :308; StationsTab.tsx:229, :260; no check
  reads `twListStats`.
- No check reads the Lines tab's hover text (grep of trainworld/checks for w-trains, w-linemoney, w-riders: none).

## Deletes
- The up-front `new Map(w.save.lines.map(... figuresOf ...))` in `LinesTab`.
- The eager `data-tip` strings in the cells named above.

## What the player will see
Nothing different. Every hover shows the same text, made when the pointer reaches it; a hover left showing still
updates as the hour turns. The tab costs less each game hour and as the view moves. No new text, no changelog item
(nothing a player would name).

## Not asked for
- Idea, for after the check: rows scrolled out of the dock skip figure updates (only what's on screen). Only if the
  world-scope check is still over about 50 ms.
- Idea: the Stations tab has the same shape (hovers built per row, whole-save scope each render); `LazyTip` and the
  scope cache cover part of it already. Worth a look if it shows in a profile.

## Edit time
Nothing added to an edit or a preview. No whole-world scan inside a loop over lines. The caches key on objects the
world already replaces on an edit (`w.save.lines`, `lineStats`), so an edit rebuilds them once, as today.

## Derived state
The scope, city and order caches: kept by object identity of their inputs and rebuilt when any changes; no repair.
`zonesLoaded` is in each key because `stationCity` reads zone shapes.

## Production files
- `trainworld/app/src/ui/tip.ts#LazyTip` (new export)
- `trainworld/app/src/ui/LinesTab.tsx#TrainsNow#MoneyToday#RidersToday#GroupFigures#LineRow#figuresOf#LinesTab`
- `trainworld/app/src/game/listScope.ts#scopedLists`
- `trainworld/app/src/ui/StationsTab.tsx#StationsTab` (the `scopedLists` argument only)

## Done command, check, budget
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change fix`.
- One game run in the builder's tree (App logic): hover a trains cell and a money cell on NYC, screenshot both hovers
  showing the same text as master's.
- No unit test (UI timing; nothing here is likely to break quietly).
- **Timing check (a Sonnet builder, after the build):** copy artifacts/trainworld/scratch/d6976/probe.mjs, run.mjs,
  analyze.mjs and classify.mjs into its own scratch folder. Add one scenario, `lines-hour`: Lines tab open (the
  dock's default, as in the diagnosis runs), hillshade off (the probe's `set` step), clock running at the fastest
  speed for 120 s, camera still, at (a) the network ("here" scope) and (b) Kansas (-99.5, 38.5) z10 (whole-world
  scope). Run `lines-hour`, `pan-z10-clock` and `pan-z13-clock` on the three saves in
  artifacts/trainworld/scratch/d6976/saves/ (Leeds day 2, St Petersburg day 5592, Asia day 633), master first, in one
  core hold (`trainworld/tools/ops/bench_hold.ps1 -Cores 4`). Report per save and scenario: long frames classified
  "panel re-render", their worst ms, and the Lines tab's script ms per game hour.
- **Done when (stop rule):** in the same run, on Asia, `lines-hour` (a) has no Lines tab frame over 50 ms, and (b)'s
  worst Lines tab frame is at most half master's. Nothing worse than master on Leeds and St Petersburg (single run;
  at least twice as bad goes to Anita at once).
  - (a) and (b) both under 50 ms: goal met, task closes.
  - (b) still over: land, the task stays open (`finish --left`) as "rows scrolled out of the dock skip figure
    updates", with (b)'s ms.

## Estimate and builder
- Builder: **Astra** (app code). Similar: T-6948 33 min, T-6953 22 min (App logic, Astra, agent-tokens.jsonl); this
  is wider (one component, three caches, the sort moved): about **45 min**.
- Timing check: about **35 min** (three loads, Asia's about 4 min to demand final; three scenarios each, twice).
- About 80 min in all. Parallel with T-6963 (plan2) and T-6946: no shared files. LinesTab re-renders on every demand
  publish too, so T-6963's check will show less once this lands; run the two timing checks after both build.

VERDICT: simplest (for one landing; "only what's on screen" is the further model, held for the check's result)
