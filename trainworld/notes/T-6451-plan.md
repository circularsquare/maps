**Orchestrator calls 12-13 (orch 21), from the Neon check (notes/T-6451-check.md, pass with fixes):** (1) after the lay loop, realsave's per-node tables (`node_key`, `node_names`) cover the nodes the crossovers added (read them with a default for new nodes), so the `--slow` path realauto always passes can't panic. (2) If `w.apply` refuses a line, realsave prints that line's refused issues; no fallback is added. If Chengdu's phase-2 build shows lines refused for issues the network already had, stop and report them (a design call, not a patch).

# T-6451 plan: real network packs built from master run their lines

Written 12-13 against master be16a0ca9, read only; nothing built or run. Cause: notes/realsave-not-running-diag.md
(realsave writes every two-way line with no stored return, lays no crossovers and sets no legacy ends, so since
5579a239e / 5c270fc9b / 27c774175 `back_built` is false and no line runs). Paths are under `trainworld/sim/src/` unless
they start with `trainworld/`. T-6434's pipeline fix and `pipeline/realauto_keep/chg.json` are on master (b730bce21).

## Simplest model and invariant
- **Invariant: every line a pack builder writes goes through the line writer a player's line-add uses.** Its turnback
  crossovers are laid by `TrackApi::lay_line` (Terminal scissors, then the cycle's crossovers, then the runs written
  once with the return stored), never v0.4 turning. So a built pack loads at its own level with nothing mended, no
  legacy ends, and the lines running that ran when it was built.
- **The writer already exists for code that builds networks:** `wasm::mend::cycle_line` ("line `id` as `d`, with the
  crossovers its cycle needs laid as the game's line-add lays them ... one op"). `bench::synth` builds its synthetic
  network exactly this way (bench.rs:217: `cycle_line`, then `w.apply`). realsave is the only network builder outside
  the edit path that skips it (a grep of `sim/src/bin` finds no other bin that sets lines).
- **So realsave calls it per line**, after the frame conversion and the station merge (placement reads anchors and the
  Mercator geometry), before `allocate_unallocated` (trains come from the running service). One owner of placement:
  `lay_line`, reached through `cycle_line` here, through `mend_one` for a converted save, through the line tool for a
  player.
- **Why nothing simpler works:**
  - Legacy ends at each two-way line's end stations (the diagnosis's first guess): that is v0.4 turning on a network
    that was never a 0.4 save. Her rule: v0.4 turning only from converting a legacy save.
  - Stamping packs at level 0 so every new game runs the old-save mend: a repair on each load (the cost T-6338 removes),
    and the mend's legacy fallback brings v0.4 turning back.
  - Deriving a return when none is stored: undoes 27c774175's "stored once" rule and repairs derived state on every load.
  - Calling `lay_line` from realsave directly: needs the `TrackApi` wrapping `cycle_line` already does.

## T-6338 (release prep converts the 41 shipped packs)
- **Same placement, separate step; keep it open, not folded.** Its conversion (`realsave --resave`, a `TrackApi::load`
  of old bytes) reaches `lay_line` through `mend_one`, plus the legacy fallback, which is right only there: the 41 packs
  are 11-29 bytes, a legacy save. T-6451 changes the builder, which takes data in; T-6338 converts bytes already
  shipped. Different input, owner (release prep, before her publish) and size; folding it would pass 90 minutes.
- **One thing for T-6338's Context:** `resave` forces `save::OLD_NODE_STATIONS` (realsave.rs `resave`), so run on a pack
  rebuilt after T-6451 it would load a fresh pack as an old save and could add legacy ends. Its prep step should load
  each pack at its header level (as the game does) and skip packs already at the current level.
- **Closes when** every shipped real pack has been rebuilt with T-6451's realsave (world data's call, through the
  ship gate). Until then T-6338 stands as filed.

## Places that change
- **bin/realsave.rs `main`:**
  - After the "stations made anchors" step, for each line in `line_ids` that is live: read its data back from
    `w.net` (the merge rewrote paths), pass it to `cycle_line`, apply the op on `w`. Count lines laid and ops refused;
    print one line with both counts.
  - The not-running diagnostic prints `w.net.check_line(id)`'s issue, whether a return is stored and
    `line_constructed`, in place of its own edge and stop checks, which are blind to the return, planned records and
    platforms. The line still starts `line {li} ({name}) not running` (realauto parses it).
  - After the save is written, load its bytes as a new game does (`TrackApi::new`, `load` at the build's level, as
    `resave` does) and print: lines running of lines set, lines mended, lines with legacy ends. Worded so it does not
    match realauto's `lines running (N not)` pattern.
  - Module doc: one sentence that each line's turnbacks are laid as a player's line-add lays them.
- **track/wasm/mend.rs `cycle_line`:** `pub` (keeps its cfg); its doc names realsave beside the bench network.
- **track/wasm.rs:** the `mend` module reachable from the bin (`pub mod mend`, or a `pub use` of `cycle_line` only:
  the builder picks the smaller).
- **track/wasm/mend_tests.rs:** new test `t6451_a_built_real_network_line_turns_back_on_laid_crossovers`, the realsave
  bin test's own fixture moved here (two lines, rail and tram, three stations each on double track, Terminal on the
  dead-end stations as realsave gives them, `back: None`, `legacy_ends` empty, Mercator conversion, station merge).
  Before `cycle_line`: neither runs, `check_line` is `NoWayBack`. After it, per line: running, a return stored, no
  legacy ends, a crossover single on its path or return. Then encode and `TrackApi::load` at today's level: nothing
  mended, both running, `cars_needed` and `trams_needed` above 0.
- **trainworld/docs/track-and-service.md**, the real network start sentence ("Its stations are already merged when the
  pack is built or re-saved"): add that its lines' turnbacks are laid as a player's line-add lays them when built.

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `cycle_line` | track/bench.rs:217; track/gap_pass_tests.rs:213; track/tests.rs:163, :182, :1576, :1583; new: bin/realsave.rs `main`, mend_tests.rs | wasm/mend.rs:333 |
| `mod mend` visibility | the six above via `wasm::mend::`; wasm/scan_tests.rs:6 (in crate, unaffected) | track/wasm.rs:513 |
| "line N (...) not running" | pipeline/realauto.py:740 (`not_running` regex) | bin/realsave.rs:698 |
| "N lines running (M not)" | pipeline/realauto.py:806-808 (`report`, `pass`) | bin/realsave.rs:736, unchanged |
| `svc.lines[id].running` | bin/realsave.rs:601, :618, :694 (read after the lay) | service/build.rs `build_line` |
| line `back` stored | world/load.rs:61 `keep_backs`; net/paths.rs:218 `back_built`, :136 `line_constructed` | net/cycle.rs `CycleInput::apply_runs` (via `write_cycle_runs`) |
| `legacy_ends` | stays empty: realsave.rs:351, :469 write it empty; `lay_line` is called with no ends | net/store.rs:641 reader, unchanged |

## Deletes
- bin/realsave.rs `tests::synthetic_real_network_with_tram_and_rail_roundtrips_cleanly`: a bin test no suite runs
  (`agent_cargo.py test` is `--lib` only, and workers may only `cargo test --no-run`); it would fail on master today
  for the same reason. Moved into the lib test above, so it runs. Its now-unused imports go with it.
- bin/realsave.rs's own unbuilt-edge and unbuilt-stop lists in the not-running branch: replaced by `check_line`, the
  one owner of why a line does not run.

## What the player will see
Nothing in this landing: shipped starts are still the 11-29 packs, repaired on load. After the next pack rebuild
(T-6434's Chengdu is first), that city's new real network start has all its lines running, each turning back on
crossovers at its end stations (Terminal scissors at the dead-end ones, as the 11-29 packs get from their load repair),
no v0.4 turning, no repair card, and the load skips "mending old lines". No new player text, no changelog item (the
rebuilt pack's ship carries any).

## Not asked for
- A line for which no crossover fits is dropped from the rebuilt city by realauto's existing drop loop, where the
  load repair would have kept it with v0.4 turning. `realauto.py ship` refuses a city that loses a route the shipped
  save serves, so nothing ships smaller without someone seeing it.
- The laid crossovers are built and priced, so a rebuilt city's network price (`cost_busd`) rises a little.

## Edit time; derived state
- **Edit time:** no game edit path changes. realsave gains one lay per line, the same work the load repair does per
  line on a new game today (chg's whole load is 11.1 s, notes/T-6336.md), moved from every load to the build.
- **Derived state: none added.** The return is written once by the line writer and the crossovers are stored pieces;
  the change removes a repair a rebuilt pack would otherwise need on every load.

## Production files
- `trainworld/sim/src/bin/realsave.rs#main#tests`
- `trainworld/sim/src/track/wasm/mend.rs#cycle_line`
- `trainworld/sim/src/track/wasm.rs#mod mend`
- `trainworld/sim/src/track/wasm/mend_tests.rs#t6451_a_built_real_network_line_turns_back_on_laid_crossovers`
- `trainworld/docs/track-and-service.md` (one sentence)
- Overlap: t6443 edits mend_tests.rs; t6440 and t6447 edit track-and-service.md (other sections). Rebase risk only.

## Done, tests, who runs what
Workers may run `agent_cargo.py` and `realauto.py report` only (tools/worker_allowlist.py); `realauto.py build` runs
the pipeline and is world data's. Its scratch runs below write only their own `REALNET_OUT`, never `data/packs`.
1. **Failure on master, about 10 min (phase 1).**
   - Worker, in its tree at master: the not-running diagnostic change only, then
     `venv/Scripts/python.exe trainworld/tools/agent_cargo.py cargo build --profile agent --features demand --bin realsave`
     (exe at `<tree>/trainworld/sim/target/agent/realsave.exe`). Write the lib test and run it:
     `agent_cargo.py test t6451_a_built_real_network_line_turns_back_on_laid_crossovers`. Expected to pass on master:
     its "before" asserts are the failure (no return, `NoWayBack`), its "after" asserts show `cycle_line` already
     fixes the realsave shape, so only realsave's call is missing. Any failure is unexpected: stop and report it
     (CLAUDE.md). Hand back with the exe path.
   - World data: copy `artifacts/trainworld/scratch/t6434/out-master/osm_chg.json` into a fresh
     `artifacts/trainworld/scratch/t6451/a/` (skips the extract), then from the maps root, detached, with
     `REALNET_OUT` that folder and `REALSAVE_EXE` the worker's exe:
     `venv\Scripts\python.exe -I trainworld\pipeline\realauto.py build chg`. Read the first `== realsave` section of
     `t6451/a/auto_chg.log`. Expected: 23 lines, each `not running: NoWayBack`, no return stored, not constructed;
     `0 lines running (23 not)`. Anything else: back to the orchestrator before phase 2.
2. **The fix (phase 2, worker resumed):** the rest of "Places that change", then `agent_cargo.py test` (mend module),
   the named test above, `agent_cargo.py check`, the cargo build line again, `agent_cargo.py cargo test --no-run
   --profile agent --features demand --bin realsave`, `node trainworld/checks/gates.mjs --change fix`.
3. **The fix's check, world data:** the same realauto command into a fresh `t6451/b/` with the rebuilt exe. Pass:
   the first `== realsave` section says at least `22 lines running`, the 11-29 pack's count after its load repair
   (line 14 failed there; with T-6434's ring fix expect 23 of 23), and the new line says nothing mended and no legacy
   ends. Then T-6434's Chengdu ship can go on (world data, packs lock, its own step).
- Budget: "Trip figures, sim" without `--full` and without the NYC figure diff: the game's service code is untouched.

## Estimate
- Similar small sim fixes, launch to landing: T-6417 66 min (+36/-8), T-6448 63 min, T-6423 59 min
  (launches.jsonl, landings.jsonl). This one is about +70/-55 lines plus a resume between phases.
- **About 70-85 min of the Neon worker** (builder: Neon via gemini_agent.py, sim/ work), plus about 10 min of world
  data for each of the two scratch builds. One landing.

VERDICT: simplest
