VERDICT: simplest
1. Counting the GB GTFS feed first, grouping stopping patterns into `realnet.py` lines, building one country save through the existing pipeline, and solving with `stationcount.rs` against ORR Table 1410 is the simplest model for an unshipped test (`trainworld/notes/T-8347-plan.md:5, 37-47`).
   rule: none (unshipped evaluation only; nothing changes for players); exceptions: none.

2. edit time ok
   No game, app, or WASM edit path is changed; all work is offline pipeline and `stationcount.rs` (`trainworld/notes/T-8347-plan.md:5, 37-47`).

3. derived state: none
   Produces an offline comparison table and plot only (`trainworld/notes/T-8347-plan.md:62`).

4. visible: as asked
   Nothing ships (`trainworld/notes/T-8347-plan.md:5`); matches Anita's 12-29 yes (`trainworld/TASKS.md:302`).

5. limits: ok
   No fixed speed or memory stop rule (Step 1 compares network size against Japan's 857 lines / 8,391 stations, `trainworld/notes/T-8347-plan.md:38`); no track rule rows, penalties, or refusals are touched.

6. gaps:
   - **Stale claims, file names, and steps:**
     - **T-8215 is already closed** (`trainworld/ARCHIVE.md:64`): `trainworld/pipeline/realcountry.py` and Taiwan's entry (`trainworld/pipeline/realauto.json:26`) are on master. "T-8215 owns whole-country networks and picking zones... Start after Taiwan's builder changes (its landing A) are in" (`trainworld/notes/T-8347-plan.md:17-19`) is outdated — zone picking moved to **T-8472** (landed, `trainworld/ARCHIVE.md:5`) and **T-8473** (`trainworld/TASKS.md:375-376`).
     - **Step 3 ("Build the network through T-8215's country steps", `trainworld/notes/T-8347-plan.md:43`) does not support GTFS:** `realauto.py` and `realcountry.py` are OSM-only (`trainworld/pipeline/realnet.py:1558-1565` `auto_city` hardcodes one `"osm"` source; `trainworld/pipeline/realcountry.py:14-86, 113-286` reads OSM relations and noritetsu register lines). Only `realcountry.fit_fleet` (`trainworld/pipeline/realcountry.py:95-110`) and `realnet.boundary()` (`trainworld/pipeline/realnet.py:309-315`) apply. Also `boundary()` unions every registry zone with `country == "GB"` (62 zones in `trainworld/app/src/game/registry.json`), which pulls in Northern Ireland (not in ORR's table, noted at `T-8347-plan.md:33` without a rule to exclude it).
     - **T-8395 (`realauto.py` split into 6 files)** is reviewed and queued, not yet on master (`trainworld/notes/handoff.md:11`, `trainworld/pipeline/realauto.py` is still 1,944 lines). Once it lands, config/registry helpers move to `realconfig.py` and `cut`/`cmd_extract` to `realextract.py` (`trainworld/notes/T-8395-plan.md:27-35`), and landing 2 makes `realauto.py build` always re-extract OSM (`T-8395-plan.md:79`).
     - **T-8470 (each line's own kind of train)** is queued in Round C, not yet on master (`trainworld/notes/handoff.md:11`, `trainworld/sim/src/track/params.rs:774` still has `of_real_line(hsr, tram)`). Once it lands, `realsave.rs` picks track kind and train type from each line's stored `kind` and stops on unknown kinds (`trainworld/notes/T-8470-plan.md:24, 81-89`). The GB plan never maps GTFS operators/route types to `kind` (`metro` for Underground, `tram`, `light_rail`, `commuter`, `hsr`), which changes speeds/capacities and therefore Step 4's station counts.
     - **Step 4's `station-ranking` tools break on a country network as written:** `artifacts/trainworld/station-ranking/tools/run.py:17-19` looks up `c` as a single city in `registry.json` (`"gb"` will fail) and only adds markets within 130 km of that one origin; `artifacts/trainworld/station-ranking/tools/stationcount.rs:15, 37, 42` passes one flat `(base, perkm)` fare for all lines; `artifacts/trainworld/station-ranking/tools/pack.mjs:10-48` hardcodes absolute paths to the main checkout.
     - **Paths in "What is on disk"** (`trainworld/notes/T-8347-plan.md:28-32, 45`) are relative to `trainworld/` (`trainworld/data/raw/t509/gb/orr_table1410.csv`, `trainworld/data/packs/realgraph/gb.rgr`, `artifacts/trainworld/station-ranking/tools/`).
   - **Whether T-8473 already covers part of it:**
     - **Covers:** T-8472 + T-8473 L1–L4 (`trainworld/notes/real-network-join-design.md`, `trainworld/notes/T-8473-plan-L3.md`, `trainworld/notes/T-8473-plan-L4.md`) cover picking/joining/cutting regions and per-track running sides, so T-8347 needs none of the zone-picking or app work. (If GB ever ships later, T-8473's one-network-per-region invariant at `real-network-join-design.md:14` means GB would replace `lon`.)
     - **Does not cover:** GTFS-to-lines pattern grouping (Step 2), building a timetable-driven country save (Step 3), or solving demand and comparing with ORR (Steps 4–5).
   - **What must be in before T-8347 can start:**
     1. **T-8486** (P1: real networks run 28% fewer trains at terminals, `trainworld/notes/handoff.md:11`) — without it, GB's dead-end intercity terminals (King's Cross, Euston, Paddington, Waterloo, etc.) lose ~28% of service and skew the ORR comparison.
     2. **T-8470** (queued Round C, `trainworld/notes/handoff.md:11`) — so Underground (`metro`), trams (`tram`), National Rail (`commuter`), and HS1 (`hsr`) run with the right speeds and capacities.
     3. **T-8395 landing 1** (queued, `trainworld/notes/handoff.md:11`) — so any `real*.py` changes land in `realconfig.py`/`realauto.py` rather than the 1,944-line file. (T-8473 L1–L4 and T-8405 are not required to run an unshipped demand test, unless right-hand trams fail to lay.)
   - **Worker / allowlist / plan completeness:** No `## Production files`, commands, or tests are listed. `trainworld/tools/worker_allowlist.py:49-60` allows only `realauto.py report` among `real*.py` scripts, so an unattended code worker cannot download the 1 GB GTFS zip, run `realnet.py` / `realauto.py build` / `realsave`, or compile/run `stationcount.rs`. The plan must either be run by world data (matching Anita's 12-29 note) or split reusable `realnet.py` pattern-grouping code + unit tests from world data's build/solve run.

## Goals
- No goal id in the task head tag (`trainworld/TASKS.md:301`).
- goals: none further away

CHECK: FAIL
