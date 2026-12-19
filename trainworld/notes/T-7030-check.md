I went through the revised T-7030 plan against the code on master. The earlier check's six fixes are all in. Three new gaps came up, so the result is pass with fixes.

**Earlier gaps, each closed:**
- **Build check:** now the entry bundle name alone. The `build.json` fetch and `tw.version` are gone (plan lines 11 and 24).
- **One stamp reader:** `readDistIdentity` replaces `perf_bench.mjs:721-725` and the inline read at `edit_bench.mjs:1157`.
- **T-7011 rerun brief:** named as a caller, and `resolveProfileFrames` is dropped (plan lines 14 and 59).
- **Server CLI:** prints a `127.0.0.1` URL, and the port probe is kept only as a backstop. The three missing readers are now listed (plan lines 47-50).
- **`r1`:** `fps_bench` keeps its own `r1` (`fps_bench.mjs:49`), so its JSON still writes `null`.
- **Path check:** `safePath` (`fps_bench.mjs:124-130`) replaces `static-serve.mjs:25`. The `dist2` case is in unit test 2.
- **Commands:** allowed by the allowlist: `node --test` at `worker_allowlist.py:210`, `node --check` at `:365`, `checks/*.mjs` at `:287-289`.

VERDICT: simplest
- One shared serve, verify and source-map module, used by the three bench tools. The check reads only `document.scripts`. A built dist's entry is `./assets/index-B9doxZ6K.js` (`perfbench/dist/b-master-e27bec4/index.html:29`), which a Vite dev page never has.
- On the edge: writing its own source-map decoder (VLQ: the compact encoding source maps use for positions) adds about 50 lines. It is still simpler than adding a dependency.

edit time ok
- No app or sim code changes. The source-map decode runs in Node after a run.

derived state: none
- The stamp files and maps are read from disk and cached for one process. The port check is live.

visible: as asked
- Hidden maps exist only in `perf_bench` scratch dists. `deploy.py` builds don't change.

limits: ok
- `duration > 50` is the long-frame cut the task's Goal names, not a pass mark. No penalty, rule or test limit is removed. No track rule rows are added or changed.

gaps: the `perf_bench` ledger label gets overwritten; the AWS edit bench keeps the fixed-port pattern; the optional stamp file isn't stated
- **Ledger rows get the wrong label.** `perf_bench run` spreads the stamp into every ledger row after the label: `{ date, label, ...info, ... }` (`perf_bench.mjs:777`). Today `buildInfo` returns only `{ build, commit, wasm }` (`:724`). Swapped in as written, `readDistIdentity` also returns `label`, `bundle` and `version`, so `perf-build.json`'s label replaces the `--label` given on the command line. That breaks `perf_bench published <label>`, which matches on `r.label` (`:841`), and changes the labels the baseline and trend tables show (`:786`, `:675`).
  - Fix: `run` and `compare` take only `{ build, commit, wasm }`, plus `bundle` if it is wanted on purpose. Never the stamp's `label`.
- **The AWS edit bench still has the T-7011 failure shape.** The plan's readers list says `bench.sh:88` "fails fast if 6158 is busy". It doesn't.
  - `bench.sh:88` starts `static-serve.mjs $d 6158 &` in the background, so a failed bind stops nothing.
  - `:91` then runs `edit_bench --url http://127.0.0.1:6158/`, and the `--url` path has no page check.
  - Also, the usage line at `edit_bench.mjs:6` still suggests `--url http://localhost:PORT/`.
  - Fix: change `bench.sh:88-92` to `REQLOG=… edit_bench.mjs --dist $d …`, which serves on a free port and checks the page. `serveStatic` already reads `REQLOG` by default (`static-serve.mjs:17`). Change the usage line to `127.0.0.1`. Add `bench.sh` to the plan's files and to its readers table.
- **`perf-build.json` must be optional.** `fps_bench` takes any dist. A plain `vite build` writes only `build.json` (`vite.config.ts:266`); only `perf_bench build` writes `perf-build.json` (`perf_bench.mjs:228`).
  - The plan says only that a missing entry bundle throws.
  - Fix: state that missing stamp files give nulls, as `buildInfo` does today (`:722-723`), and cover that in unit test 3.
- **Real source maps are only tested on a synthetic file.** The unit tests use a hand-made map, and nothing runs the mapper on a real build's `.js.map` files.
  - Likely fine: `vite.config.ts:338` rewrites chunk code without a map, but pads it to the same length, so positions hold.
  - Fix: name where it is first checked. The T-7011 rerun builder (or the first `perf_bench build` after landing) resolves one long frame in the page bundle and one in a worker bundle to a `src/*.ts` file before relying on the mapper.
- **Nit:** the plan cites `worker_allowlist.py` line 289 for `gates.mjs`. That line is the `checks/*.mjs` list (`:287-289`), so the command is allowed, only the reason is cited wrong.
- **No conflict with T-6017:** its plan touches none of these tools.

goals: none further away
- T-7030 has no goal tag; `{L:edit-speed}` is its line, not a goal. It changes tooling only, and no goal in GOALS.md mentions benchmarks.

CHECK: PASS WITH FIXES
