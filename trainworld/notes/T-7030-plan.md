# T-7030 plan: bench runs refuse a dev server and name long frames by source map

**Call before build (orchestrator 19, 12-18 20:45):** fold in every fix in notes/T-7030-check.md (PASS WITH FIXES); where one conflicts with the plan below, the check wins.

Revised 12-18 per [T-7030-check.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7030-check.md). Inputs: [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L307-L310), [T-7011-diagnosis.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7011-diagnosis.md), [perf_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/perf_bench.mjs), [edit_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/edit_bench.mjs), [fps_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/fps_bench.mjs), [bench_gate.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/bench_gate.mjs), [static-serve.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/static-serve.mjs), and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py).

Goals ([GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md)): T-7030 has no goal tag (`{L:edit-speed}`); none made less true, tooling only. Track rules: 0 rows added, 0 removed.

## Simplest model and invariant
- **One shared bench entry point:** [bench_gate.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/bench_gate.mjs) (backed by [static-serve.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/static-serve.mjs)) owns reading a dist's stamp files, serving it, verifying the opened page against its entry bundle name, and resolving long frames through its hidden source map.
- **Invariant:** Every dist-based bench run (`perf_bench`, `edit_bench --dist`, `fps_bench`, and scratch probes such as the T-7011 rerun brief) goes through `serveBenchDist` + `verifyPage` before measuring:
  1. **Direct `127.0.0.1` URL + port-free backstop:** `static-serve.mjs`'s CLI prints `http://127.0.0.1:<port>/` so callers never open `localhost`, and `serveStatic` runs `assertPortFree(port)` on both `127.0.0.1` and `::1` when a non-zero port is requested (default `0`, OS-assigned on `127.0.0.1`), rejecting bind errors cleanly. (The narrow probe-then-bind race is acceptable for a backstop.)
  2. **Single build-identity signal (entry bundle name alone):** `readDistIdentity(dist)` is the one reader of `dist/index.html` (entry `assets/index-*.js` basename), `dist/build.json`, and `dist/perf-build.json`. `verifyBenchPage(page, expected)` inspects only `document.scripts` in the live page—no `fetch('./build.json')` (which would skew `perf_bench`'s request/byte counts and fail with non-JSON on a dev server) and no `window.tw.version` (which does not exist)—refusing `/@vite/client`, `/src/main.ts`, or any missing/mismatched entry bundle name.
  3. **Hidden source maps:** `perf_bench.mjs build` passes `--sourcemap hidden` so `assets/*.js.map` sits beside bench bundles without adding `//# sourceMappingURL=` or changing published builds (`deploy.py`), download bytes, or Chrome memory. `bench_gate.mjs` decodes Source Map v3 VLQ directly (zero new npm deps) to map LoAF `sourceCharPosition` offsets and `(file, line, col)` positions to `src/*.ts:line:col (fn)`.
- **Why nothing simpler works:** The entry bundle name is content-hashed and absent on a Vite dev page, so one DOM check catches both wrong builds and dev servers with zero extra network traffic; printing `127.0.0.1` removes the `localhost` -> `::1` ambiguity at the source while the dual-stack probe catches fixed-port collisions; keeping one stamp reader and one static server stops `perf_bench`, `edit_bench`, and `fps_bench` from drifting; hidden source maps are the only way minified bundles name `.ts` owners.
- **T-7011 scenario:** Kept out of `fps_bench.mjs` (avoiding one-off scenario/CDP-profiler bloat for a task that may close as dev-only). Drop `resolveProfileFrames` (no in-tree CDP profiler caller); the T-7011 rerun brief (diagnosis step 4) is named as a caller of `serveBenchDist`, `verifyPage`, and `createSourceMapper` (using `resolvePos` if it maps profile frames).

## Places that change
- **[static-serve.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/static-serve.mjs)** (`safePath`, `assertPortFree`, `serveStatic`, CLI):
  - Move `safePath(root, rel)` from `fps_bench.mjs` (enforcing `target === absRoot || target.startsWith(absRoot + sep)`) and use it for both `dir` and optional `fallbackDir`, tightening the existing prefix guard.
  - Add `assertPortFree(port)` probing `127.0.0.1` and `::1` (ignoring `EADDRNOTAVAIL`/`EAFNOSUPPORT` when IPv6 is unavailable) for non-zero ports, and attach `server.once('error', reject)` before `listen`.
  - Update the CLI log line to print the full `http://127.0.0.1:<port>/` URL returned by `serveStatic`.
- **[bench_gate.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/bench_gate.mjs)** (`readDistIdentity`, `serveBenchDist`, `verifyBenchPage`, `createSourceMapper`):
  - `readDistIdentity(dist)`: single reader of `dist/index.html` (entry module script basename `index-*.js`; throws if missing), `dist/build.json` (`build`, `version`), and `dist/perf-build.json` (`label`, `commit`, `wasm`).
  - `serveBenchDist(dist, opts)`: reads `expected = readDistIdentity(dist)`, starts `serveStatic(dist, opts)` (default `port: 0`), returns `{ url, port, close, dist, expected, verifyPage: (page) => verifyBenchPage(page, expected) }`.
  - `verifyBenchPage(page, expected)`: inspects `document.scripts` URLs in the page; throws with a clear reason if `/@vite/client` or `/src/main.ts` is present, or if the entry `index-*.js` basename is missing or mismatches `expected.bundle`; returns `{ bundle, build, version, label, commit }` from `expected`.
  - `createSourceMapper(distDir)`: lazy-loads and caches `.js.map` files (pure-JS Source Map v3 VLQ decoder + binary search) and `.js` line-start tables; exposes `resolvePos(urlOrFile, line1, col1)`, `resolveOffset(urlOrFile, charOffset)`, and `resolveLoaf(entries)`.
- **[perf_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/perf_bench.mjs)** (`build`, `serve`, `runOnce`, `main`):
  - `build`: add `--sourcemap hidden` to `npx vite build`. (`shareFiles` already hard-links unchanged `.js.map` files >= 4 KB.)
  - `serve`: delegate to `serveBenchDist` instead of bare `serveStatic`.
  - `runOnce`: call `srv.verifyPage(page)` right after initial boot (before importing the save) and record `rec.verifiedBuild`.
  - `main`: replace local `buildInfo(dist)` calls (`run` and `compare`) with `readDistIdentity(dist)`.
- **[edit_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/edit_bench.mjs)** (`main`):
  - In the `--dist` branch, read `perf-build.json` metadata via `readDistIdentity(resolve(dist))` (preserving the error if `--build` is omitted and `label`/`commit` are absent), serve via `serveBenchDist(resolve(dist))`, and call `srv.verifyPage(g.page)` right after `openGame` (before `play`). Local Vite runs without `--dist` are unchanged.
- **[fps_bench.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/fps_bench.mjs)** (`runSweepInPage`, `main`):
  - Import `TREE`, `MAPS`, `serveBenchDist`, `createSourceMapper` from `bench_gate.mjs`; keep local `r1` (`Number.isFinite(x) ? ... : null`) so JSON output keeps `null` instead of dropping keys.
  - Call `serveBenchDist(cfg.distDir, { fallbackDir: DATA_DIR })`, verify with `srv.verifyPage(page)` before importing the save, and include `build` and `bundle` in the JSON output.
  - In `runSweepInPage`, observe `long-animation-frame` entries (`duration > 50`) per phase; in `main`, resolve scripts with `createSourceMapper(cfg.distDir).resolveLoaf(...)` and attach `longFrames` to each phase when non-empty.
- **[bench_gate.test.mjs](file:///C:/Users/anita/projects/maps/trainworld/tools/bench_gate.test.mjs)** (new Node unit test) and **[code-map.md](file:///C:/Users/anita/projects/maps/trainworld/docs/code-map.md)** (update `bench_gate.mjs` / `static-serve.mjs` lines).

## Readers, from a search
- **`serveStatic` / `static-serve.mjs`** (owner: `trainworld/checks/static-serve.mjs`):
  - `trainworld/checks/static-serve.mjs:17,48` (definition, CLI — CLI now prints `http://127.0.0.1:<port>/`)
  - `trainworld/checks/load-invariants.mjs:22,154` (options-compatible, `port = 0`)
  - `trainworld/checks/look.mjs:13,67` (passes `{ port }`; gets port-free backstop)
  - `trainworld/checks/walk.mjs:19,113` (options-compatible)
  - `trainworld/tools/edit_bench.mjs:1189,1190` (moves to `serveBenchDist`)
  - `trainworld/tools/perf_bench.mjs:41,245` (moves to `serveBenchDist`)
  - `trainworld/tools/aws/userdata/bench.sh:88` (CLI `static-serve.mjs $d 6158`; fails fast if 6158 is busy)
  - `trainworld/docs/adding-a-city-by-hand.md:282` (CLI `static-serve.mjs <scratch>/dist 6101`)
  - `trainworld/checks/startup-timing.mjs:2` (comment naming CLI `static-serve.mjs`)
  - `trainworld/checks/t3160-phone-start.mjs:3` (comment naming CLI `static-serve.mjs <dist> <port>`)
- **`build.json` / `perf-build.json` dist stamp readers** (owner: `readDistIdentity` in `trainworld/tools/bench_gate.mjs`):
  - `trainworld/tools/perf_bench.mjs:721-725,767,808-809` (local `buildInfo` deleted; switches to `readDistIdentity`)
  - `trainworld/tools/edit_bench.mjs:1157` (inline `perf-build.json` read; switches to `readDistIdentity`)
  - `trainworld/tools/aws/userdata/bench.sh:119` (copies `perf-build.json` artifact; unchanged)
- **`bench_gate.mjs`** (owner: `trainworld/tools/bench_gate.mjs`):
  - `trainworld/tools/perf_bench.mjs:40`
  - `trainworld/tools/edit_bench.mjs:53`
  - `trainworld/tools/fps_bench.mjs` (added as third in-tree caller)
  - T-7011 rerun brief ([T-7011-diagnosis.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7011-diagnosis.md#L19-L23), step 4): must use `serveBenchDist`, `verifyPage`, and `createSourceMapper` (`resolveLoaf` / `resolvePos`) instead of a scratch server or `meta[name=build]`.
- **`serveDist` / `safePath`** (owner: deleted from `trainworld/tools/fps_bench.mjs`, `safePath` moved to `static-serve.mjs`):
  - `trainworld/tools/fps_bench.mjs:124,133,137,367` (only caller)

## Deletes
- `trainworld/tools/fps_bench.mjs`: delete `TYPES`, `safePath`, `serveDist`, duplicate `HERE`/`TREE`/`MAPS`, and unused `node:http`/`node:stream` imports (keep local `r1`).
- `trainworld/tools/perf_bench.mjs`: delete local `buildInfo(dist)` (replaced by `readDistIdentity` from `bench_gate.mjs`).

## What the player will see
Nothing. This changes only internal benchmark scripts and hidden source maps in scratch bench builds; published game builds and player-facing behaviour are untouched. No player text, no changelog item.

## Not asked for
- None. (Out of this build: if T-7011 stays open after its rerun, a follow-up could add a `--scenario pan-z10-clock` + CDP profile mode to `fps_bench.mjs`.)

## Edit time and derived state
- **Edit time:** N/A (tooling only; no app or sim code touched; source-map decode runs in Node after a run).
- **Derived state:** none. Dist identity and source maps are read from disk (cached per process only); port check is live.

## Production files
- `trainworld/checks/static-serve.mjs#safePath#assertPortFree#serveStatic`
- `trainworld/tools/bench_gate.mjs#readDistIdentity#serveBenchDist#verifyBenchPage#createSourceMapper`
- `trainworld/tools/perf_bench.mjs#build#serve#runOnce#main`
- `trainworld/tools/edit_bench.mjs#main`
- `trainworld/tools/fps_bench.mjs#runSweepInPage#main`
- `trainworld/tools/bench_gate.test.mjs#*`
- `trainworld/docs/code-map.md`

## Done command, tests, and fixtures
Tooling: **no game runs** in this task. All commands below are verified allowed in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py) (`node --check` line 365, `node --test` line 210, `checks/gates.mjs` line 289).
- Syntax checks: `node --check trainworld/checks/static-serve.mjs`, `bench_gate.mjs`, `perf_bench.mjs`, `edit_bench.mjs`, `fps_bench.mjs`.
- Unit tests: `node --test trainworld/tools/bench_gate.test.mjs` — synthetic temp-dir fixture (`index.html`, `build.json`, `perf-build.json`, multi-line `.js` + Source Map v3 VLQ `.js.map`, stub `page`; no browser or scene fixture needed). Tests must show:
  1. `serveStatic` / `serveBenchDist` rejects when a non-zero port is already bound on `127.0.0.1` or `::1`, and binds cleanly on `port: 0`.
  2. `serveStatic` serves a missing file from `fallbackDir` and blocks both `../` and sibling-prefix (`dist2` vs `dist`) traversal.
  3. `readDistIdentity` extracts `{ bundle, build, version, label, commit, wasm }` and rejects a dist without a built entry bundle.
  4. `verifyBenchPage` accepts a matching entry bundle, refuses `/@vite/client` or `/src/main.ts`, and refuses a missing or mismatched bundle name (without making any network fetch).
  5. `createSourceMapper` resolves `(file, line, col)` and LoAF `sourceCharPosition` offsets across multiple lines to `src/*.ts:line:col` and symbol name, and degrades cleanly when no `.map` exists.
- Source gates: `node trainworld/checks/gates.mjs --change tooling --deletes trainworld/notes/T-7030-plan.md`.
- Stop rule: all 5 unit-test groups and `gates.mjs --change tooling` pass with zero errors.

## Estimate and builder
- Similar tooling landings ([landings.jsonl](file:///C:/Users/anita/projects/maps/trainworld/notes/landings.jsonl), [agent-tokens.jsonl](file:///C:/Users/anita/projects/maps/trainworld/notes/agent-tokens.jsonl)): T-6190 (+19/-9, 2.5 min), T-6895 (5 min), T-7041 (+144/-18, ~15 min), T-6161 (+219/-35).
- This task (~190 lines + unit tests, no game runs): **30-45 min**, builder **Gemini Neon**.

VERDICT: simplest
