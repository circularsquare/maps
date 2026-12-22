1. VERDICT line below. Packing through the same `TrackApi` methods the game calls (`bus_stops`, `bus_catches`, `bus_size`) stores nothing new. The duplicate loop and the `vec![], vec![]` catch placeholder are deleted (`demand_mem.rs:146`, `:402`). Moving the packing into `demand/network.rs` is needed because bins can't hold `#[test]`.
VERDICT: simplest

2. edit time ok. Only the native `demand_mem` binary and tests change. Nothing in WASM or app/.

3. derived state: none. Everything is read fresh from the loaded `TrackApi` on each call.

4. visible: as asked (nothing the player sees).

5. limits: two problems.
   - The stop rule compares `T-007-real-nyc.save` rail trips and loads hash "vs master in the same run". The budget row "Trip figures, sim" allows no figure diff in the tree (`trainworld/CLAUDE.md`, budget table), and no command for it is listed. Hand that comparison to the orchestrator's landing run, or drop it.
   - The `bus30` real-save test asserts exact counts against a snapshot. That is a comparison, not a fixed number, so it is fine.
   - No penalty, rule or track row is removed.

6. gaps: four fixes, all checked against the code.
   - **Step 4's `--market ""` breaks in PowerShell 5.1.** It drops empty native arguments, so `get("--market")` takes `--save` as the market list (`demand_mem.rs:80`). Use `--market ","`, as T-7355's check already said (`notes/T-7355-check.md:27`).
   - **The ignored test can't reach its fixture as written.**
     - `agent_cargo.py test --save` accepts only paths inside the tree, its scratch folder or a fetched folder, and passes just one path, as `T6179_SAVE` (`agent_cargo.py:964-974`). `artifacts/trainworld/t3924/` is none of those.
     - The plan's test command 3 passes no `--save` at all.
     - Fix: copy `bus30.save` and `snap-after.json` into the worker's scratch folder. Read the save from an env var with a default, as `mend_tests.rs:795` does, and read the snapshot from beside it. Add `--save <scratch>/bus30.save` to command 3.
   - **Stop order is only assumed.** For a bus line, `ls.stops` (`line_stops`, `snapshot.rs:376-377`) and the `bus_stops` rows (`bus.rs:300-307`, run 0 order) are taken to be the same stops in the same order. State that, and assert both the length and the ids per row. Looking a stop up by position only would silently mispack it.
   - **Bus lines now get gap factors.** Adding them to `at` sends their shared-stretch factors too (`demand_mem.rs:458-465`). This matches the game's `shared_gaps` (`clockDemand.ts:463`). Say so in the report so the T-007 comparison isn't misread.
   - Claims checked and correct:
     - `world_mut` is test-only now (`wasm.rs:724`) and `into_world` exists (`:739`).
     - `BUS_SIZE_CARS` is `[7/24, 0.5]` (`network.rs:11-14`).
     - `mend_tests::save_net` is `pub(crate)` under `cfg(test)` (`mend.rs:323-325`, `mend_tests.rs:580`).
     - Station bus stops use the node position and street stops their own `(x, y)` (`clockDemand.ts:789-790`).
     - The fixtures exist, and `checks/save_net.py` and `agent_cargo.py figures` are allowed for workers.
   - Not checked: I didn't run `worker_allowlist.py`, since this is a read-only check. The `bus_tests.rs` helpers are private (`bus_tests.rs:7-33`), so the synthetic test has to copy them, as the plan says.
   - On the edge: the synthetic unit test repeats most of what the real-save test covers. It could be dropped, since tests should save more time than they cost.

Goals: T-7385 has no goal tag, so there is no GOALS.md sentence to check. Its Goal line ("a change that moves bus riders shows up in the comparison run") would be true after this plan.
goals: none further away

Fixes: `--market ","`; fixture paths through scratch, `--save` and an env var; an asserted stop order; the T-007 comparison moved to the orchestrator's landing run.

CHECK: PASS WITH FIXES
