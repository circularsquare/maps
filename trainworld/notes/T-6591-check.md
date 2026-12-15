VERDICT: simplest
One marker (`progress `), one small helper per language ([progress.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib/progress.mjs) and [progress.py](file:///C:/Users/anita/projects/maps/trainworld/tools/progress.py)), and passing `LOG`'s fd directly for sync `spawnSync` callers in [agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs). Verified via `git grep` that no line in `trainworld/checks`, `trainworld/tools`, or `trainworld/pipeline` starts with `progress ` today.

edit time ok
Tooling only; no game, sim, or app code is touched. The only page interaction added is a 60 s `page.evaluate` inside `demandFinal` ([lib.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/lib.mjs#L174-L179)) while waiting over a minute for demand, and [server.mjs](file:///C:/Users/anita/projects/maps/trainworld/mcp/server.mjs#L91) already redirects `console.log` to stderr so MCP JSON-RPC stdout stays clean.

derived state: none
All progress counters and timers are ephemeral in-memory state inside the running tool process.

visible: as asked
No player-visible changes (no game code, strings, or changelog items); only long-running tooling logs gain `progress ` lines.

limits: ok
No fixed speed or memory stop rules; no penalties, rules, or test limits are removed (the 60 s cadence is Anita's rule in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L164-L165)).

gaps: two missed test patches in `test_agent_cargo.py` and two blind long-running `spawnSync` calls
- **Broken tests in [test_agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_agent_cargo.py):** The plan ([T-6591-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6591-plan.md#L66-L67), [T-6591-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-6591-plan.md#L118)) only lists three patches (`_run` at `:460`, `test_wasm_rust_lld_recovers_and_clears_only_wasm_incremental` at `:510`, and `test_wasm_non_incremental_error_does_not_retry` at `:537`). Two more tests invoke `run_cargo_captured` through `agent_cargo.main(...)` while patching `agent_cargo.subprocess.run`: `_run_main` ([test_agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_agent_cargo.py#L134-L142)) and the `main(["wasm"])` recovery test ([test_agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/test_agent_cargo.py#L595)). Both will run real `cargo`/`npm` once `run_cargo_captured` uses `progress.run_child`; both need `agent_cargo.progress.run_child` patched too (keeping `subprocess.run` patched for `cores.py release` at [agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L1609)).
- **Blind WASM builds in [agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L76-L85):** `run()` uses buffered `spawnSync` when `LOG` is set during `finish`, which leaves both `rebuildTreeWasm` ([agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L824), calling `agent_cargo.py wasm`) and `rebuildWasm` ([agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L1160), calling `npm run wasm:agent*`) blind in `LOG` for minutes. Giving `run()` the same `LOG`-fd + offset-readback path as `runSteps` covers both while keeping `moveChangelog`'s stdout return ([agent-tree.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/agent-tree.mjs#L1340)) intact.
- **Blind `pack_gate.py` browser check in [smoke.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/smoke.mjs#L343-L348):** `pack_gate.py <zone> --browser-only` runs via buffered `spawnSync` even though it is a multi-minute browser check; switching it to `await runChild(...)` keeps `smoke.mjs` live there too.
- Readers, deletes, `gates.mjs --change tooling`, and the done command otherwise match the codebase (`agent-tree.mjs` is 1,881 / 2,000 lines).

CHECK: PASS WITH FIXES
