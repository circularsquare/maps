# T-7030 plan: bench runs refuse a dev server and name long frames by source map

Written 12-18 against master `94f0edc84`. Inputs: [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L307-L310), [T-7011-diagnosis.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7011-diagnosis.md), [perf_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/perf_bench.mjs), [edit_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/edit_bench.mjs), [fps_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/fps_bench.mjs), [bench_gate.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/bench_gate.mjs), [static-serve.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/static-serve.mjs), [bench_hold.ps1](file:///C:/Users/anita/projects/maps/trainworld/tools/ops/bench_hold.ps1), and bench2's scratch scripts in `artifacts/trainworld/scratch/bmaster/b2/`.

Goals ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md)): none made less true; tooling only. Track rules: 0 rows added, 0 removed.

## Simplest model and invariant
- **One shared bench entry point:** [bench_gate.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/bench_gate.mjs) (backed by [static-serve.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/static-serve.mjs)) owns serving a bench dist, verifying the opened page against that dist, and resolving long frames through its source map. (`bench_hold.ps1` only pins cores around `cmd /c $Run` and stays untouched.)
- **Invariant:** Every dist-based bench run (`perf_bench`, `edit_bench --dist`, `fps_bench`, and any scratch probe) goes through `serveBenchDist` + `verifyBenchPage` before measuring:
  1. **Port checked free on both `127.0.0.1` and `::1`** before binding (when a non-zero port is requested; default is `0`, OS-assigned on `127.0.0.1`), and bind errors reject instead of crashing unhandled.
  2. **Build identity verified from the live page** against disk (`dist/index.html`'s entry `assets/index-*.js` and `dist/build.json`'s `build` stamp — already present on every production build, including older master dists, with zero app changes): refuses any page with `/@vite/client`, `/src/main.ts`, `version === "dev"`, missing/mismatched `build.json`, or mismatched/null bundle name.
  3. **Hidden source maps** (`vite build --sourcemap hidden` in `perf_bench.mjs build`) emit `assets/*.js.map` beside bench bundles without adding `//# sourceMappingURL=` or affecting published builds (`deploy.py`), download bytes, or Chrome memory; `bench_gate.mjs` decodes Source Map v3 VLQ directly (zero new npm dependencies) to map both LoAF `sourceCharPosition` offsets and CDP profiler `line:col` frames to `src/*.ts:line:col (fn)`.
- **Why nothing simpler works:** Checking only IPv4 missed Vite listening on `[::1]:6190` while `serve.mjs` bound `127.0.0.1:6190` (Windows `localhost` resolved to `::1`); `meta[name=build]` does not exist in `index.html`, leaving `info.build` `null`; keeping separate static servers (`fps_bench.mjs` `serveDist`, scratch `serve.mjs`) lets each copy drift; without hidden source maps, minified built bundles never name `.ts` files.

## Places that change
- **[static-serve.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/static-serve.mjs)** (`assertPortFree`, `serveStatic`):
  - Add `assertPortFree(port)` probing both `127.0.0.1` and `::1` (ignoring `EADDRNOTAVAIL`/`EAFNOSUPPORT` if IPv6 is unavailable) so a non-zero `port` occupied by Vite on IPv6 is refused before `server.listen`.
  - Attach `server.once('error', reject)` before `listen` in `serveStatic`.
  - Accept optional `fallbackDir` (checked only when `dir` lacks the requested file, with the same root-prefix traversal guard) so `fps_bench.mjs` drops its duplicate `serveDist`.
- **[bench_gate.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/bench_gate.mjs)** (`readDistIdentity`, `serveBenchDist`, `verifyBenchPage`, `createSourceMapper`):
  - `readDistIdentity(dist)`: reads `dist/index.html` (entry module script basename `index-*.js`), `dist/build.json` (`build`, `version`), and `dist/perf-build.json` (`label`, `commit`). Throws if `index.html` has no built entry bundle.
  - `serveBenchDist(dist, opts)`: reads `expected = readDistIdentity(dist)`, starts `serveStatic(dist, opts)` (default `port: 0`), returns `{ url, port, close, dist, expected, verifyPage: (page) => verifyBenchPage(page, expected) }`.
  - `verifyBenchPage(page, expected)`: evaluates in the page to collect `document.scripts` URLs, `/@vite/client` presence, `window.tw?.version`, and `fetch('./build.json')` JSON; throws with a clear reason if a dev server answered, if `bundle` or `build` mismatches `expected`, or if `build`/`bundle` is null; returns `{ build, version, bundle, label, commit }`.
  - `createSourceMapper(distDir)`: lazy-loads and caches `.js.map` files (pure-JS Source Map v3 VLQ decoder + binary search) and `.js` line-start offset tables; exposes `resolvePos(urlOrFile, line1, col1)`, `resolveOffset(urlOrFile, charOffset)`, `resolveLoaf(entries)`, and `resolveProfileFrames(frames)`.
- **[perf_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/perf_bench.mjs)** (`build`, `serve`, `runOnce`):
  - `build`: add `'--sourcemap', 'hidden'` to `npx vite build`. (`shareFiles` already hard-links unchanged `.js.map` files >= 4 KB.)
  - `serve`: delegate to `serveBenchDist` instead of bare `serveStatic`.
  - `runOnce`: call `srv.verifyPage(page)` right after initial boot (before importing the save) and store `rec.verifiedBuild`.
- **[edit_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/edit_bench.mjs)** (`main`):
  - In the `--dist` branch, use `serveBenchDist(resolve(dist))` and call `srv.verifyPage(g.page)` right after `openGame` (before `play`). Local Vite runs without `--dist` are unchanged.
- **[fps_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/fps_bench.mjs)** (`runSweepInPage`, `main`):
  - Import `TREE`, `MAPS`, `r1`, `serveBenchDist`, `createSourceMapper` from `bench_gate.mjs`; remove local `serveDist`, `safePath`, `TYPES`, and duplicated path helpers.
  - Call `serveBenchDist(cfg.distDir, { fallbackDir: DATA_DIR })`, verify the page with `srv.verifyPage(page)` before importing the save, and record `build` and `bundle` in the JSON output.
  - In `runSweepInPage`, observe `long-animation-frame` entries (`duration > 50`) per phase; in `main`, resolve their scripts with `createSourceMapper(cfg.distDir).resolveLoaf(...)` and attach `longFrames` to each phase when non-empty.
- **[bench_gate.test.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/bench_gate.test.mjs)** (new Node unit test) and **[code-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/code-map.md)** (update `bench_gate.mjs` / `static-serve.mjs` lines).

## Readers, from a search
- **`serveStatic` / `static-serve.mjs`** (owner: `trainworld/checks/static-serve.mjs`):
  - `trainworld/checks/static-serve.mjs:17,48` (definition, CLI)
  - `trainworld/checks/load-invariants.mjs:22,154` (options-compatible, `port = 0`)
  - `trainworld/checks/look.mjs:13,67` (passes `{ port }`; now gets port-free check)
  - `trainworld/checks/walk.mjs:19,113` (options-compatible)
  - `trainworld/tools/edit_bench.mjs:1189,1190` (moves to `serveBenchDist`)
  - `trainworld/tools/perf_bench.mjs:41,245` (moves to `serveBenchDist`)
  - `trainworld/tools/aws/userdata/bench.sh:88` (CLI `static-serve.mjs $d 6158`; now fails fast if 6158 is busy)
- **`bench_gate.mjs`** (owner: `trainworld/tools/bench_gate.mjs`):
  - `trainworld/tools/perf_bench.mjs:40`
  - `trainworld/tools/edit_bench.mjs:53`
  - `trainworld/tools/fps_bench.mjs` (added as third caller)
- **`serveDist`** (owner: deleted from `trainworld/tools/fps_bench.mjs`):
  - `trainworld/tools/fps_bench.mjs:133,367` (only caller)

## Deletes
- `trainworld/tools/fps_bench.mjs`: delete `TYPES`, `safePath`, `serveDist`, and duplicate `HERE`/`TREE`/`MAPS`/`r1` definitions and unused `node:http`/`node:stream` imports (replaced by `serveBenchDist` + `bench_gate.mjs`).

## What the player will see
Nothing. This changes only internal benchmark scripts and hidden source maps in scratch bench builds; published game builds and player-facing behaviour are untouched. No player text, no changelog item.

## Not asked for
- None. (Idea for later, out of this build: should a follow-up retire scratch `b2/probe.mjs` + `d6976/analyze.mjs` by adding a `--scenario pan-z10-clock` + CPU-profile mode to `fps_bench.mjs`?)

## Edit time and derived state
- **Edit time:** N/A (tooling only; no app or sim code touched).
- **Derived state:** none. Dist identity and source maps are read directly from the dist folder on disk; port freedom is probed live before binding.

## Production files
- `trainworld/checks/static-serve.mjs#assertPortFree#serveStatic`
- `trainworld/tools/bench_gate.mjs#readDistIdentity#serveBenchDist#verifyBenchPage#createSourceMapper`
- `trainworld/tools/perf_bench.mjs#build#serve#runOnce`
- `trainworld/tools/edit_bench.mjs#main`
- `trainworld/tools/fps_bench.mjs#runSweepInPage#main`
- `trainworld/tools/bench_gate.test.mjs#*`
- `trainworld/docs/code-map.md`

## Done command, tests, and fixtures
Tooling: **no game runs** in this task.
- Syntax checks: `node --check trainworld/checks/static-serve.mjs`, `bench_gate.mjs`, `perf_bench.mjs`, `edit_bench.mjs`, `fps_bench.mjs`.
- Unit tests: `node --test trainworld/tools/bench_gate.test.mjs` — uses a temp directory fixture (synthetic `index.html`, `build.json`, `perf-build.json`, multi-line `.js` + Source Map v3 VLQ `.js.map`, and a stub `page` object; no browser or save files). Tests must show:
  1. `serveStatic` / `serveBenchDist` rejects when a non-zero port is already bound on `127.0.0.1` or `::1`, and binds cleanly on `port: 0`.
  2. `serveStatic` serves a missing file from `fallbackDir` and still blocks path traversal.
  3. `readDistIdentity` extracts `{ build, version, bundle, label, commit }` and rejects a dist without a built entry bundle.
  4. `verifyBenchPage` accepts a matching dist, refuses `/@vite/client` or `/src/main.ts`, refuses a mismatched bundle hash or `build.json`, and refuses null build/bundle.
  5. `createSourceMapper` resolves both `(file, line, col)` and LoAF `sourceCharPosition` offsets across multiple lines to original `src/*.ts:line:col` and symbol name, and degrades cleanly when no `.map` exists.
- Source gates: `node trainworld/checks/gates.mjs --change tooling --deletes trainworld/notes/T-7030-plan.md`.
- Stop rule: all 5 unit-test groups and `gates.mjs --change tooling` pass with zero errors.

## Estimate and builder
- Similar tooling landings ([landings.jsonl](file:///C:/Users/anita/projects/maps/trainworld/notes/landings.jsonl), [agent-tokens.jsonl](file:///C:/Users/anita/projects/maps/trainworld/notes/agent-tokens.jsonl)): T-6190 (+19/-9, 2.5 min), T-6895 (5 min), T-7041 (+144/-18, ~15 min), T-6161 (+219/-35).
- This task (~220 lines + unit tests, no game runs): **35-50 min**, builder **Gemini Neon**.

VERDICT: simplest
