# T-7697 · Code map

The map should lead to the code that owns each decision, especially where files with similar names divide the work. Keep build order, traps and rules that would otherwise be lost. Use the source tree for exhaustive inventories.

Only `docs/code-map.md` and this note change. The starting tree matched master at `278b9c285c2008a8df76e0e7038687cac6375766`. The map goes from 63,555 to 59,955 characters (LF including final newline). No player change.

## Readers and scope

- `CLAUDE.md`, `SPEC.md`, `docs/code-tour.md`, `tools/opensource/files/README.md` and `sim/src/demand/mod.rs` point readers here. `docs/architecture.md` links directly to Clock worker for save storage.
- `app/src/main.ts` and `game/trackBuild.test.ts` cite URL switches. `map/linePlace.test.ts`, `oneWayMarks.test.ts` and `placeTexture.test.ts` cite Map, rendering and strokes. `sim/src/app_tables.rs` cites Stations, lines and helpers. Keep their contracts with the headings.
- The bare-name search also found research, notes and ledger references. Keep all 39 headings in order. `tools/checks_index.py` counts mentions of files in docs when flagging unused checks, so the occasional checks still have names here.
- No changes to the other reference docs. The earlier review's missing `everyday/drives.rs` and `stationDraw.ts` were already absent from the starting map. The UI section now links to both panels and windows. No current `trainworld/mcp/` to index.

## Build corrections

| Earlier map | Current route and evidence |
|---|---|
| Commands mixed the maps and trainworld roots, including a raw Cargo test and an app-relative npm prefix | Use the maps root and the venv runner in a tree. `tools/agent_cargo.py` selects changed modules or the full suite. `checks/landing-checks.mjs` pairs a sim and app change with WASM before the typecheck. |
| Demand was described as on in the app build without distinguishing the modules | `sim/Cargo.toml`, `sim/src/lib.rs` and `app/package.json` give track the defaults and demand only its own feature. `sim/.cargo/config.toml` enables SIMD. The full build also generates corridors after demand, before tsc and Vite. |
| Landing always runs the combined light WASM script | `checks/agent-tree.mjs` (`rebuildWasm`) takes matching modules from the tree and calls `agent_cargo.py landing-wasm` for the rest. It regenerates corridors on master when taking demand because the market rows can differ. |
| All native tools under one target, demand bins needing just demand | `pipeline/simbin.py` (`build`) disables defaults, honors the target override and separates track builds. `sim/Cargo.toml` also requires track-api for realsave, frontier and demand_mem. |
| Freeze build then deploy with a bare dist option | `pipeline/freeze.py` uses an existing freeze, checks full WASM, resaves starts for release, overlays game files and requires frozen drives for the strict corridor build before Vite. `tools/deploy.py` takes a directory and checks the smoke flag for publication. |
| Full Rust tests described as running on master | `checks/lib/master-tests.mjs` (`testMaster`, `redRefusal`) tests the landed simulation from its original tree, can use the GitHub result and allows a fix through when red. |
| Nightly table appeared under walk, which appeared to run after every build | `checks/standing.mjs` owns NIGHTLY and the 90-minute limit. `checks/walk.mjs` checks changed paths and time before starting. `walkSave` reads I5 even without cameras. |

## Simulation and browser corrections

| Earlier map | Current route and evidence |
|---|---|
| Two apparent owners of a run's stops | `sim/src/track/circuit.rs` stores stops and waypoints in order. `runs.rs` owns `LineData::sync_stops`, the writer of the derived view. `save/migrate_runs.rs` is called from `world/load.rs`. |
| End matching, routing and crossovers had only the broad module names | `net/rail_end.rs` locates the drawn end, `wasm/end_join.rs` keeps the target through fitting. `wasm/manual_crossover.rs` cuts and joins automatic ones too. `wasm/order_table.rs` estimates rank, `slot_price.rs` prices whole trips, `net/cycle.rs` searches. `wasm/gap.rs` includes no route as a separate case. |
| Market binary builds the packs and final JSON, start binary gives density | `sim/src/bin/market_pack.rs` computes rows from packs. `pipeline/market_zones.py` builds packs and calls `market_rows.save`. `start_difficulty.rs` reports per-pack counts to `pipeline/start_difficulty.py`. `zone_summary.rs` also supplies the empty-network figures via `demand/bare_split.rs`, `zones.py` and `game/bareSplits.ts`. |
| A hanging startup reloads like a failed file | `app/page-start.js` reloads a failed file once. Its 90-second timer shows a message while the download continues. |
| Storage described as per channel | `app/src/main.ts` imports `game/trackStorage.ts` first. Its scoped keys exclude shared UI settings and account identity. `trackBuild.ts`, `clock.worker.ts` and `cacheWrite.worker.ts` show how the channel reaches workers. |
| One invariant default and one log lifetime | `game/invariants.ts` uses local hosts or dev and distinguishes a continuing snapshot break from once-per-session events. `localExtras.ts` and `runtimeInvariants.ts` use dev or port 8800 with an explicit runtime override. |
| Clock capped during unsettled edits, worker stamps moneyCaughtUp | `game/editCap.ts` selects edits, `clock.ts` sets 4× and `lineFigures.ts` releases on local results. `workers/clockWorked.ts` returns stamps via `protocolWorked.ts`. `game/demandFeed.ts` computes moneyCaughtUp. |
| All far bubbles described as 10+ trips | `game/farChunks.ts` uses 10 as the display grouping threshold for small cells. The demand figures stay unchanged. |
| Worker builder merges patches, culling modules pick stations | `map/network.ts` creates a patch, `networkTypes.ts` defines it and `networkEval.ts` merges it in `mergeNet`. `renderer.ts` imports `stationAt` from `rendererSelect.ts`. `rendererStrokes.ts` defines `drawsPlaces`. |
| UI styles and saves had single broad entries | `main.ts` imports the main and inspector styles too. `workers/clockSaves.ts` handles page choices, `clockSaveOpen.ts` encodes and opens saves and creates slot summaries, `ui/thumbShade.ts` changes the displayed theme. `ui/inspector/stopEdits.ts` keeps queued edits tied to a visit. |

## URL corrections

- City and mode alone were listed as menu skips. `app/src/ui/StartMenu.tsx` (`choiceFromUrl`) reads them inside a new-game choice. Paused alone can resume. The new pending game returns before trips=off. `workers/clockSaves.ts` documents the slotless test game.
- Numeric LOD and an explicit auto worker override were listed. `workers/demandLod.ts` accepts fine or coarse. `demandClientCores.ts` (`workersAsked`, `poolSize`) accepts integers from one through the period count, otherwise falls through to the normal choice.
- Removed shiftcheck and 0 as distinct verification modes. `game/patchMode.ts`, `worldDiff.ts`, `workers/clockClient.ts`, `clock.worker.ts`, `clockMain.ts`, `clockPost.ts`, `clockMoney.ts`, `main.ts` and `map/stationLabels.ts` pass the value through or compare with check. `workers/exactSum.ts` already enables exact sums for the plan split.
- `game/account.ts` (`apiChoice`) clears or stores the local choice but uses live on anita.garden. `game/playtime.ts` (`quiet`) persists the opt-out and clears it on track.

## Pipeline corrections

The former five-step recipe mixed individual tools and the runner. The runner has two market passes and a staged solve. See `pipeline/world_run.py` unless noted.

1. A city build alone was presented alongside the runner. `BUILD_STEPS` and `build_row` put stations, places, routes, merge and everyday rates after the city build, before the gate. `solving` and `named` separate build from solve and rebuild.
2. Generic `zones.py` registration missed planned packs. `gate` uses `register.py` with market data before checking the chunk. `register_gated` restores missing registrations. `register.py` computes boxes. `zones.py` itself skips tier-0 zones in its registration path.
3. A direct auto-group solve and a final merge of everything missed the stage. `solve_staged` applies work-from-home before the snapshot, undoes and repeats merges only for saved res-9 packs around the named solve. `intercity.py` calls `cross_everyday.run_unit`. `solve` checks the group before swapping.
4. Local trips were placed after drives. `market_step` calls registration with market and trips for changed ids, otherwise rows only, then `drives`. A drive rebuild failure uses the fallback. `freeze` stops for a failed market step, settles and refreshes fit around the live-run check and calls `commit_outputs` after freezing.
5. The tier-1 country list obscured tier-0 hooks. `build_city.main` checks tier0 before Canada. The England, France, Germany and Japan modules describe tier-0 inputs.
6. `checks/gates.mjs` guards raw shape set operations, narrower than all Shapely calls. `survey_targets.py` (`rows`) permits a floor counting a subset of modes and requires destination splits for destination rows.

## Opus review

1. Restored the missing end of the join. `pipeline/world_run.py:1389-1414,1446-1455` runs corridors, checks production files, then builds realms, outlines, aliases and the place index. The last four can fail without blocking the freeze. Outlines depend on the new realm assignments. See also `docs/world-run.md` under Joint gravity, freeze and clean up.
2. Added fixed neighbours to the staged command. `world_run.py:1504-1513,1563` filters parked packs and passes the rest. `intercity.py:356-365` prints counts per unit with `--groups`, so get the actual lists from `solve_units`. `sim/src/bin/joint_gravity.rs:12-15` explains why the fixed packs contribute but stay unchanged.
3. Restored the 8800 and release requirement. `tools/ops/snap8800.py:131` and `tools/deploy.py:203` call `master_tests.py:123-127`, which accepts only green.
4. Restored the sole release-script exception, correcting the proposed flag rule. The comment in `tools/worker_allowlist.py:64-65` is stale. `tools/release/new_zones_map.py:255-259` defaults to worker scratch and `tools/test_worker_allowlist.py:392-398` accepts the flagless form for Gemini and Claude. Gemini rejects the flag itself under `tools/agy_session.py:55-65` and `worker_allowlist.py:104,420-421`. `release/builds.py` maps build ids to releases.
5. Restored the Git history pointer for deleted checks from `tools/checks_index.py:5-6`.
6. Clarified the maps-root paths per `tools/twpaths.py:4,130,247`, `checks/walk.mjs:27,41-42`, `checks/edit-work.mjs:388` and `tools/master_tests.py:86`.
7. Added the fourth stylesheet from `app/src/main.ts:12-15`.
8. Moved the reviewer choice back to `tools/close_check.py:186-188,338-339,387-398`. Opus covers a failed closing review, not a valid negative verdict. Drafts try only the first reviewer. `worker_models.py` holds the ids and its `checker` is used for the separate review at `close_check.py:496`.

## Cuts

Dropped hand-copied version pins, export lists, obvious module inventories, the fixed edit count, task numbers, the retired spot script list and repeated command setup. Look in `app/package.json`, the module directories, `checks/lib/edit-steps.mjs`, `checks/INDEX.md` and the tools' own headers. Retained the reasons for using worker-safe imports, matching widths with line layout and reading back the old visitor figures. The map is an index, so these checks used source reads only.
