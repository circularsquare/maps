1. Simplest model: pure deletion of dead code, unused CLI options, unused `borders.json` keys, and `cross::line_factor` with nothing added in their place. Verified from code that `line_factor` already returns `1.0` for every country on today's [borders.json](file:///C:/Users/anita/projects/maps/trainworld/pipeline/borders.json#L3-L4): [cross.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/cross.rs#L352-L363) returns `1.0` whenever `commute_reach` is `Some`, `"commute_reach_default_km": 10` makes `commute_reach` `Some` for every country, and `admin1_default` / `pack_line_default` are already absent from `borders.json` (confirmed at [cross.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/cross.rs#L825-L826)).

VERDICT: simplest

rule: Commutes between any two regions of the same country take factor 1 (no border cut); exceptions: hand-listed pack pairs in `pipeline/border_pairs.json` (keep: Gaza–West Bank 0, Jerusalem halves 0.2) and fixed packs in a partial solve keeping their header factor until re-solved (keep: avoids rewriting untouched packs).

2. edit time ok
   - Offline solve code only ([docs/zones.md](file:///C:/Users/anita/projects/maps/trainworld/docs/zones.md#L787)); no runtime or edit path is touched.

3. derived state: none
   - Removes `TaperTable`, `taper_eligible`, and the `taper_km` metadata field in `report` and `gravity.joint` ([joint_solve.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/joint_solve.rs#L186), [joint_solve.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/joint_solve.rs#L277), [joint_solve.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/joint_solve.rs#L838), [joint_solve.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/joint_solve.rs#L889)).

4. visible: as asked
   - No player-facing figures, strings, saves, or changelog items change.

5. limits: ok
   - No fixed speed/memory stop rule; no track rules touched. Removes only the dead near-line taper (off at `domestic_taper_km: 0` and unreachable at `line_factor == 1.0`), its six tests ([joint_solve.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/joint_solve.rs#L1188-L1321)), and `line_factor` asserts in [cross.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/cross.rs#L779-L821) while keeping the `commute_reach` asserts.

6. gaps: three minor omissions to fix in the plan/brief before launch:
   - **Readers verified:** Grepping `trainworld/` outside `notes/`, `ARCHIVE*`, and `changelog/` finds zero readers of `line_factor`, `taper_km`, `domestic_taper_km`, `domestic_taper_off`, `--taper-km`, or `--admin1` in `pipeline/*.py`, `tools/`, `checks/`, `app/`, or `wiki/`. All remaining hits are in [joint_solve.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/joint_solve.rs), [cross.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/cross.rs), [joint_gravity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/joint_gravity.rs), [borders.json](file:///C:/Users/anita/projects/maps/trainworld/pipeline/borders.json) (no other per-country line factor remains), [demand-worldwide.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-worldwide.md#L1408-L1410), and [zones.md](file:///C:/Users/anita/projects/maps/trainworld/docs/zones.md#L416-L420). ([DECISIONS.md](file:///C:/Users/anita/projects/maps/trainworld/DECISIONS.md#L304) only mentions `admin1_default`/`pack_line_default` as T-6640 history and has no taper entry.)
   - **Fix 1 — `nearest_in_grid`:** Delete private helper `nearest_in_grid` ([joint_solve.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/joint_solve.rs#L1422-L1451)), whose only caller is `TaperTable::build` at line 1528, or `rustc` will emit a `dead_code` warning.
   - **Fix 2 — `joint_gravity.rs` doc comments:** Update lines 34 ("else the country's line factor") and 46 ("and its domestic line factor inside the pack and across packs") in [joint_gravity.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/bin/joint_gravity.rs#L34-L46), not only the usage lines 6–7. (Optional cleanup: drop the unused `"pack_line_default": 0.5` in the test fixture at [joint_solve.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/joint_solve.rs#L1115).)
   - **Fix 3 — Neon worker allowlist for the proof:** A Neon worker **may** run `venv/Scripts/python.exe trainworld/tools/agent_cargo.py check` (required by [gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L34) before reporting a `sim/` change) and `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --demand` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L281), [agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L498-L517)). A Neon worker **may not** run the small `--dry --report` solve: raw `cargo` is denied ([gemini_agent.py](file:///C:/Users/anita/projects/maps/trainworld/tools/gemini_agent.py#L165)), `agent_cargo.py cargo run` is refused (`run` is not in `WORKER_VERBS`, [agent_cargo.py](file:///C:/Users/anita/projects/maps/trainworld/tools/agent_cargo.py#L473-L481)), running `joint_gravity.exe` directly is not in `agy_allow` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L330-L383)), `pipeline/intercity.py` is not in `PIPELINE_READS` ([worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L49-L62)), and wrapping it in a scratch script would work around a refused command ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L99)). Tell the worker not to attempt it; the orchestrator runs:
     - Master: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py cargo run --profile agent --features demand --bin joint_gravity -- --packs <a,b> --dry --threads 3 --report <master-report.json>`
     - Tree: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py --tree <name> cargo run --profile agent --features demand --bin joint_gravity -- --packs <a,b> --dry --threads 3 --report <tree-report.json>`
     (`--out` is not read when `--dry` is set, [joint_solve.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/demand/joint_solve.rs#L855-L911).)

## Goals

- [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L56) gives `T-7813` no `{goal:...}` head tag.
- goals: none further away

CHECK: PASS WITH FIXES

Fixes taken into the plan
