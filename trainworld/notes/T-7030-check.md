The plan is sound in outline, but it needs fixes before launch. Two of them matter most:

- **Too many build checks.** The plan checks the build three ways, and one of those checks reads a value the game doesn't have. The entry bundle name alone is enough.
- **The failing path stays unguarded.** The run that went wrong was bench2's scratch probe, and the plan changes nothing that makes the next probe safer.

**1. Simpler model.** One identity signal is enough: the page's entry bundle name, compared with `dist/index.html`. The name is content-hashed, and a Vite dev page has no `assets/index-*.js`, so it gets refused anyway.
- `window.tw?.version` does not exist. The `tw` object at `trainworld/app/src/main.ts:1144` has no `version`. `VERSION` only lives in `app/src/game/buildInfo.ts:11`. So the plan's "refuses `version === "dev"`" check can never fire.
- `fetch('./build.json')` from the page adds a request that `perf_bench` counts. Its `onRequest` (`tools/perf_bench.mjs:240-243`) adds to `st.bytes` and `st.requests`, so every run would differ slightly from the baseline. On a dev server the same fetch gets a non-JSON reply.
- `readDistIdentity` would be a second reader of `build.json`/`perf-build.json`. `perf_bench.mjs:722-723` already reads them. Keep one reader in `bench_gate.mjs` and have `perf_bench` use it.

VERDICT: simpler exists: the identity check is the bundle name alone (drop the `build.json` fetch and `tw.version`), with one shared reader of the dist's stamp files.

**2. Edit time.** No app or sim code changes. The source-map decode runs only in Node, after a run.

VERDICT: edit time ok

**3. Derived state.** Source maps are read from disk and cached for the length of one process only. The port check is live.

VERDICT: derived state: none

**4. Visible.** Nothing a player sees. Hidden maps exist only in `perf_bench` scratch dists, and `deploy.py` builds are not affected.

VERDICT: visible: as asked

**5. Limits.** No fixed speed or memory stop rule. `duration > 50` is the long-frame threshold the task's Goal names, not a pass mark. Nothing is removed.

VERDICT: limits: ok

**6. Gaps.**
- **The failing path is not covered.** bench2's fault was a scratch server and URL, not the in-tree tools:
  - `artifacts/trainworld/scratch/bmaster/b2/run.mjs:22` used `TW_URL=http://localhost:${port}`.
  - `b2/serve.mjs:34` was its own server.
  - `b2/probe.mjs:52` read `meta[name=build]`.
  - `perf_bench` and `edit_bench --dist` already bind port 0 on `127.0.0.1` and open that URL (`static-serve.mjs:42`, `edit_bench.mjs:1190-1191`). `perf_bench`'s Chrome also maps every other host to NOTFOUND (`perf_bench.mjs:481`). Neither could have hit Vite.
  - The plan's invariant says "any scratch probe" goes through `serveBenchDist`, but nothing enforces that. T-7011's next step (diagnosis step 4: pan-z10-clock on asianita-day633, owners found by source map) has no in-tree tool, so it will be another scratch probe.
  - `resolveProfileFrames` has no in-tree caller. A search finds no `Profiler.` use in `tools/` or `checks/`.
  - Fix: either bring in the plan's own "idea for later" (`fps_bench --scenario pan-z10-clock` plus CDP profile), or say in the plan that the T-7011 rerun brief must use `serveBenchDist`, `verifyPage` and `createSourceMapper`. Name the T-7011 rerun brief as a reader.
- **`assertPortFree` on both 127.0.0.1 and ::1 is on the edge.** It only matters for the CLI's fixed-port use:
  - `tools/aws/userdata/bench.sh:88`, `docs/adding-a-city-by-hand.md:282`, `checks/startup-timing.mjs:2`, `checks/t3160-phone-start.mjs:3`.
  - The plan's reader list misses the last three.
  - The root fix is cheaper: have the CLI (`static-serve.mjs:48`) print `http://127.0.0.1:<port>/` so nobody opens `localhost`. Keep the probe only as a backstop. It probes and then binds, so a narrow race between the two steps remains. That's acceptable.
- **`r1` swap changes `fps_bench` output.**
  - `fps_bench.mjs:49`'s `r1` returns `null` for anything that is not a finite number.
  - `bench_gate.mjs:37`'s `r1` returns `undefined` unchanged, so JSON drops the key instead of writing `null`.
  - Either keep `fps_bench`'s version or check that the JSON's readers can handle a missing key.
- **The `fallbackDir` path check is weaker than the one it replaces.**
  - `static-serve.mjs:25` checks `file.startsWith(root)` with no separator, so `dist2` passes a check against root `dist`.
  - `fps_bench`'s `safePath` (`fps_bench.mjs:124-130`, `root + sep`) is stricter.
  - Move `safePath` over and use it for both folders, instead of "the same root-prefix guard".
- **Done command.** `node --test` and `gates.mjs --change tooling` were not checked against `tools/worker_allowlist.py`, because this check is read-only. The orchestrator should confirm. A synthetic temp-dir fixture is right for tooling, and no scene from the library is needed.
- **Goals.** No goal tag on T-7030 (line `edit-speed`). The Goal sentence becomes true only for scratch runs once the first gap above is closed.

VERDICT: gaps: the scratch or T-7011-rerun path stays unguarded; `window.tw.version` does not exist; the `build.json` fetch skews `perf_bench`'s request and byte counts; the CLI fixed-port readers are missing from the list; the `r1` swap changes output; the `fallbackDir` path check is weak.

VERDICT: simpler exists: identity is the entry bundle name alone; the CLI prints a 127.0.0.1 URL (the port probe becomes a backstop); either the T-7011 scenario moves in-tree or `resolveProfileFrames` is dropped and the rerun brief is named as its caller

CHECK: PASS WITH FIXES
