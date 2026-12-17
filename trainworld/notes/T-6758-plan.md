# T-6758 plan: the edit bench's click run works on a production build

**Call made mid-build, 12-16 23:31 (orchestrator, to t6758):** The close check refused the landing: the plan's Vite probe wasn't run (my brief said Tooling; the plan's budget row is App logic plus one game run, and that is yours). Please run it now in your tree: node trainworld/checks/play.mjs on NYC (T-007-real-nyc.save) with state.trackPoint({ edge: <a built piece>, frac: 0.5 }), checking onMap true and the same point as master's on the same probe (master on its own Vite in the same session if needed). Report the result with Fate. The Asia production-build run is mine; I'm building your tree's dist now.

Written 12-16 against master 63b2ceb0a. Paths are under `trainworld/` unless they start with `app/`. Nothing here was run.

## Simplest model and invariant
- **Invariant: the shared harness (checks/lib.mjs, checks/lib/*.mjs) and tools/edit_bench.mjs reach game modules only through
  `window.tw`; none of them calls `import('/src/...')`.** `window.tw` (app/src/main.ts:1145, set under `?debug=1`, which
  play.mjs:135 always adds) is the one owner of what the harness may call. It is in every build, dev and production, so
  each read has one code path for both.
- The fault: `/src/*.ts` exists only under Vite. A production bundle has hashed chunks, so `trackPoint`'s
  `import('/src/map/trackStrokes.ts')` (reads.mjs:369-370) dies on `--dist` (notes/b6750.md:5).
- **Same fault, quieter, in the same tool.** Three bench sites already catch the failed import and fall back, so a `--dist`
  run silently measures something else than a Vite run:
  - edit_bench.mjs:206: the `pendingVersion` hook is skipped (`.catch(() => {})`), so a panel or bus-layer guess is
    never counted as a "shows".
  - edit_bench.mjs:613: `doEdit` falls back to `tw.client.edit`, which skips world.ts `edit`'s undo, run and click
    bookkeeping (world.ts:172-184).
  - doubleprice (reads.mjs:592, edit_bench.mjs:683): `blueprintPick` fails, and the action is noted "skipped".
  - lib.mjs:144-150 `dismissLoadDialogs`: on a bundle it answers "clear" without waiting for `startup` "ready".
  All of them switch to `window.tw` in this landing; leaving them would make the dist half of a pair time other code.
- **Why nothing simpler works.**
  - Reading only what `window.tw` already carries is not enough: the tool in hand (ui.ts `tool`) and the Select tool's
    `trackAt` (pick.ts:361) are not on it, and the toolbar's DOM only shows the tool while the Build tab is open.
  - Bundling copies of the modules into the page at bench time makes second instances with their own state (ui.ts's
    `tool` signal; trackStrokes.ts:553 `shownNet`, which `slotLines` reads), so they answer wrong.
  - Moving `trackPoint` itself into the app would put harness logic in the game bundle; the harness keeps its logic and
    the app only names its functions.
- **Cost:** builds of commits before this landing still can't run the click run on `--dist` (their `window.tw` lacks
  the names). T-6750's owed pair (master before vs after 715204a89) is then built from two trees that both have this
  landing: head = master, base = master with 715204a89 reverted, each through `perf_bench.mjs build <tree folder>`.
  The bench says so (below) instead of dying on a fetch.

## Changes
- **app/src/main.ts, the `window.tw` object (:1145-1184):** one commented group of names the harness calls (T-6758):
  - track aim: `tool` (ui.ts), `slotLines` (map/trackStrokes.ts), `pointAlong` (map/stationSnap.ts), `trackAt`,
    `SLOP_PX` (map/pick.ts), `trackUnder` (map/trackPick.ts);
  - edits and picks: `edit` (game/world.ts), `pendingVersion` (game/pending.ts), `bpPicked`, `addTrackPieces`,
    `clearBpPicked` (game/blueprintPick.ts);
  - loading: `startup` (game/loading.ts), `legacyPromptPending`, `loadChanges` (game/ui.ts);
  - riders read: `today` (game/today.ts), `kindIn`, `lineCountry` (game/holidays.ts), `lineSeconds` (game/clock.ts).
  - Imports: add to the existing lines (ui :26, clock :22, world :36, pending :38, pick :67, blueprintPick :87,
    trackPick :88, loading :140); new import lines for trackStrokes, stationSnap, today, holidays. No name in main.ts
    clashes (checked by grep). Named, not `import * as`: a rename in the app then fails the typecheck here.
- **checks/lib/reads.mjs:**
  - `trackPoint`: take the six names from `window.tw`; drop the `Promise.all` of imports; nothing else changes.
  - `snapTargets`: `slotLines`, `pointAlong` from `window.tw`.
  - `picked`: `bpPicked` from `window.tw`; drop its try/catch and "on dev Vite; null if unavailable" from its comment.
  - `ridersVsDemand`, `doubleUpPricing`: their names from `window.tw`.
  - Header (:1-6): one sentence: game functions come from `window.tw`, never `/src` imports, so every read runs on a
    production build too.
- **checks/lib.mjs `dismissLoadDialogs`:** `startup`, `legacyPromptPending`, `loadChanges` from `window.tw`; drop the
  try/catch and its "built bundle" comment.
- **tools/edit_bench.mjs:**
  - the hooks installer (:206): `tw.pendingVersion.subscribe(...)` directly; drop the `import().then().catch`.
  - `doEdit` (:611-615) and `shotEdit` (:627): `window.tw.edit(op, true)`; drop the `tw.client.edit` fallback.
  - doubleprice (:683): `window.tw.clearBpPicked()`.
  - right after the game opens, before the first action: if `window.tw.slotLines` is missing, throw "this build
    predates T-6758: build a tree that has it (perf_bench build <tree folder>)". Header (:10): the same in a few words.

## Readers, from a search (owner of every name: app/src/main.ts `window.tw`)
- **trackPoint** callers: checks/lib/actions.mjs:62 (`project`, every `{ edge, slot?, frac? }` aim), :638
  (`state.trackPoint`); tools/edit_bench.mjs:920, :926 (click run), :980, :985, :1018 (deleteTracks); doc only:
  checks/play.mjs:27, :35. Unchanged: they keep calling `state('trackPoint')`.
- **`/src` imports switched:** checks/lib/reads.mjs:326, :370, :413, :536, :592; checks/lib.mjs:146-147;
  tools/edit_bench.mjs:206, :613, :627, :683. After the landing, grep `import('/src` in checks/lib.mjs, checks/lib/ and
  tools/edit_bench.mjs finds nothing.
- **Not changed:** 74 standalone checks under checks/ (t1826-saves.mjs, t2125-edit-note.mjs, l10n-shots.mjs, ...) import
  `/src` themselves; they run only under Vite and nothing runs them on a dist.

## Deletes
- reads.mjs: the `Promise.all` import blocks in `trackPoint` and `snapTargets`; the three other `import('/src/...')`
  lines; `picked`'s try/catch.
- lib.mjs: the try/catch and "built bundle: no /src modules" comment in `dismissLoadDialogs`.
- edit_bench.mjs: the `.catch(() => {})` at :206; `doEdit`'s fallback to `tw.client.edit`.

## What the player will see
Nothing. `window.tw` is only set with `?debug=1`, and every function it now names is already in the bundle. No player
text, no changelog item.

## Edit time and derived state
- Edit time: nothing added to an edit or preview; the harness reads run only when a check or the bench calls them.
- Derived state: none. The names point at the same module bindings the imports did.

## Production files
- app/src/main.ts (the `window.tw` object and imports)
- checks/lib/reads.mjs#trackPoint#snapTargets#picked#ridersVsDemand#doubleUpPricing
- checks/lib.mjs#dismissLoadDialogs
- tools/edit_bench.mjs (the hooks installer at :206, doEdit, shotEdit, doubleprice, the open check, header)

Test files: none. No new test: the dist run below shows it, and a missing name fails loudly at the read.

## Done command, tests, budget
- In the tree: `npm run check --prefix trainworld/app`; one Vite probe that a track aim still works,
  `node trainworld/checks/play.mjs` on NYC with a `state.trackPoint({ edge: <a built piece>, frac: 0.5 })` (onMap true
  and the same point as master's, same probe); `node trainworld/checks/gates.mjs --change tooling`.
- Asked of the orchestrator (a bench builder, core hold): `perf_bench.mjs build <the tree>`, then
  `edit_bench.mjs --dist <that dist> --save asia --only clickrun,doubleprice --runs 1 --steps`.
- **Stop rule:** the run prints "click run: confirm, later clicks" lines and a double up price, with no "Failed to fetch
  dynamically imported module" and no "double up price: skipped". If a click run notes "a point not on its track", compare
  with the same command on Vite (master) in the same session before touching `trackPoint`.
- Budget row: App logic (typecheck + 1 game run), plus the one dist run above. Fixture: the Asia save edit_bench already
  uses (`SAVES.asia`), NYC (`T-007-real-nyc.save`) for the probe.

## Estimate and builder
Astra (tooling). Similar finished checks/tooling runs on Astra took 3-9 min (agent-tokens.jsonl T-6653, T-6656, T-6695,
T-6699; Tooling median 6 min); this touches four files and one Vite probe: **about 20 min**, plus the bench builder's
build and dist run (orchestrator's).

## Not asked for
None.

VERDICT: simplest
