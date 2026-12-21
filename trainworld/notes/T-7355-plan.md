# T-7355 measuring plan: what a few bus lines add to calculating time

**Call made mid-build, 12-21 15:25 (orchestrator, answering t7355-measure's question 1):** Go on, with a made quiet case. Option A with one change: do not scale tph, since that also changes waits and so which trips people take. In the snapshot multiply cars on every rail line by 6 (buses keep their real size) and call these ber-quiet-0, ber-quiet-3 and ber-quiet-10, cut the same way from ber-10. First run ber-quiet-0 and confirm that at least 3 of 5 periods skip round 1 as skip_uniform. If they do not, raise the factor once to 12; if that still fails, drop the quiet case and say so. Then the quiet three answer the first question: do a few buses switch on rounds for the whole network. After that run the real ber-3 and ber-10 beside ber-0, then B5 to B8 as planned. In the results say plainly that real Berlin already runs 15 of 20 period-rounds with no buses, so on a save like that a few bus lines cannot add many rounds, and any jump there comes from searches and mode choice. Report which it is by counts. If the time left is short, drop the bus_merge_m sweep first, then nyc-3. Question: "Gate 1 fired on ber-0.json with market: only 1 of 5 periods skipped round 1 as skip_uniform (period 4, max_crush 0.191); periods 0-3 all ran round 1 with max_crush [2.448, 1.757, 3.533, 1.100] (every population ran r1 in q0-3, all skip_uniform in q4; ran 15/20 period-rounds total). Options: (A) continue with B5-B8 (ber-3/10, nyc-0/3/10, bel-all/10/3/0 + bus_merge_m sweep, sao-paulo count-only) and check whether bel-0 is quiet (or test ber with scaled tph if needed) to still answer the quiet-rail rounds question; (B) continue with B5-B8 as-is without a synthetic quiet case; (C) stop now. I woul"

**Orchestrator approval:** The native `demand_mem` solves and `play.mjs` snapshot captures in this plan are explicitly approved for T-7355 by the orchestrator (beyond the default sim-row unit-test budget). No production files will be landed; all instrumentation is throwaway scratch in the worktree and restored before the task ends.

## First question & definition of shares

**Question:** Do one or a few bus lines on a quiet rail save (Berlin) turn on crowding rounds for the whole network, and what share of the added work is that versus more searches and more mode-choice pairs?

**Definition of shares** (comparing `with buses` against `0 buses`):
- **Rounds share**: all work (counts and ms) in period-rounds that **ran** with buses and **skipped** (all populations skipped) without buses.
- **Per-stage growth share**: the delta inside period-rounds that **ran in both** runs, split into:
  - searches (`skims_extend` + `IntercityApi` `DestSearch` calls and ms),
  - mode choice (commute `mode_choice_rows` + everyday mode loop + market mode loop),
  - assignment (`assign_with_transfers` + everyday/market assign).

**Counts collected (throwaway scratch in worktree, restored before finish):**
- **Network**: real stations/stops, demand stations $S$ after `busmerge`, single-line leaf stations (`leaves`), commute subzones `sz.n`, everyday `pairs.len()`, market `pair_counts()`.
- **Per period $q \in 0..5$, round $r \in 0..3$, and population (each city commutes, each city everyday, market)**: status (`ran` / `skip_uniform` / `skip_settled`; a period-round is **skipped** only when every population skips), actual searches executed in `skims_extend` (local) + `DestSearch::run_by` (market), commute `pairs`, and one 3-way timing split `[search_ms, mode_ms, assign_ms]`.
- **Per-idea counts**:
  - **Idea 1 (leaf destinations)**: count of `skims_extend` / market searches whose `dst` is in `leaves`.
  - **Idea 2 (crowding-round dirty destinations)**: in rounds 1–3, count of searched destinations whose previous round's reached strategy touched any route node with changed `adj_cost` or `rn_left` (vs unchanged).
  - **Idea 3 (T-3993, group homes by bus line instead of exact stop)**: in scratch `build_subzones_on`, count `sz.n` with `(zone, nearest_st, band, nearest_bus_stop)` vs `(zone, nearest_st, band, nearest_bus_line)`.
  - **Idea 4 (warm-start crowding after an edit)**: **judged by reading + round counts only** (upper bound = active crowding rounds − 1 on edits; 0 on initial load).
  - **Idea 5 (main stations + feeders)**: count of main stations (rail + BRT + multi-line bus interchange stations) vs total $S$ (upper-bound search reduction; rider impact judged by reading only).
  - **Idea 6 (far destinations in groups)**: **judged by reading only** (using São Paulo's $S$ and zone-pair counts; `lod.rs` does not group far stops).
  - **Coarser `bus_merge_m` (reach-goal knob)**: Belgrade period 0 (`--period 0 --rounds 2`) at `bus_merge_m = 500, 1000, 1500` (set on commutes, everyday, **and** market) with `--lines` rider diff; São Paulo `--count-only` at `500, 1000, 1500`.

## Step A — Orchestrator setup (before worker launch)

Run only these two commands from the main repo root (`2 min`, 1 core):

```powershell
node trainworld/checks/agent-tree.mjs new t7355-measure
node trainworld/tools/convert_legacy_saves.mjs artifacts/trainworld/perfbench/saves/belgrade-df9whrkk-r1.save
```

The second command writes `artifacts/trainworld/perfbench/saves/belgrade-df9whrkk-r1-converted.save`.

## Step B — Worker steps (inside `.tw-trees/t7355-measure`)

Scratch folder (writable under `twpaths`): `C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/`.
Do **not** call `cores.py claim` by hand (`agent_cargo.py` and `play.mjs` claim cores automatically).

### B1. Capture snapshots with `play.mjs` on the worker's own Vite port (`10–15 min`, 3 cores)

1. Start a dedicated Vite server on port `6195` (background process):
   ```powershell
   node trainworld/checks/dev-nowatch.mjs 6195
   ```
2. Write `C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/capture.js` (used by `play.mjs do --file`):
   ```javascript
   // Captures the packed DemandNetwork snapshot + open cities/markets from twDemand.
   // Caller sets globalThis.__OUT_PATH before running, or reads the returned object.
   const fs = await import('node:fs');
   const snap = await page.evaluate(() => new Promise((resolve, reject) => {
     const c = window.twDemand?.client;
     if (!c || !c.workers?.length) return reject('twDemand client not ready');
     const w = c.workers[0];
     const orig = w.postMessage.bind(w);
     const toLL = (x, y) => {
       const f = window.tw?.world?.value?.frame;
       if (f?.toLonLat) return f.toLonLat(x, y);
       const R = 6378137;
       return [x / R * 180 / Math.PI, (2 * Math.atan(Math.exp(y / R)) - Math.PI / 2) * 180 / Math.PI];
     };
     const packLL = (arr) => {
       const out = [];
       for (let i = 0; i + 1 < arr.length; i += 2) { const [lo, la] = toLL(arr[i], arr[i + 1]); out.push(lo, la); }
       return out;
     };
     w.postMessage = (msg, transfer) => {
       if (msg?.kind === 'solve' && msg.net) {
         w.postMessage = orig;
         const n = msg.net;
         const s = window.twDemand.log.at(-1);
         resolve({
           cities: s?.cities ?? [],
           markets: s?.markets ?? [],
           st_ll: packLL(n.stXY),
           line_n: Array.from(n.lineN),
           stops: Array.from(n.stops),
           times: Array.from(n.times),
           tph: Array.from(n.tph),
           cars: Array.from(n.cars),
           catch_n: n.catchN ? Array.from(n.catchN) : new Array(n.stops.length).fill(0),
           catch_ll: n.catchXY ? packLL(n.catchXY) : [],
         });
       }
       return orig(msg, transfer);
     };
     window.twDemand.resubmit();
   }));
   return snap;
   ```
   (Save the returned `result` JSON from each `play.mjs do --file ... --full` into `ber-10.json`, `bel-all.json`, and `sao-all.json`, or pass an output path inside the scratch folder via `fs.writeFileSync` in a 3-line wrapper per save.)

3. Write `C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/ber-bus10-edits.json` (10 straight 10 km Auto bus lines across Berlin in Web Mercator metres around `13.405°E, 52.520°N` = `[1492238, 6894699]`, spaced 3 km apart, 5 east-west and 5 north-south, plus `constructAll`):
   ```json
   [
     { "op": "addBusLine", "route": [1487238, 6888699, 0, 1492238, 6888699, 0, 1497238, 6888699, 0], "name": "B1", "colour": "#e1a100" },
     { "op": "addBusLine", "route": [1487238, 6891699, 0, 1492238, 6891699, 0, 1497238, 6891699, 0], "name": "B2", "colour": "#e1a100" },
     { "op": "addBusLine", "route": [1487238, 6894699, 0, 1492238, 6894699, 0, 1497238, 6894699, 0], "name": "B3", "colour": "#e1a100" },
     { "op": "addBusLine", "route": [1487238, 6897699, 0, 1492238, 6897699, 0, 1497238, 6897699, 0], "name": "B4", "colour": "#e1a100" },
     { "op": "addBusLine", "route": [1487238, 6900699, 0, 1492238, 6900699, 0, 1497238, 6900699, 0], "name": "B5", "colour": "#e1a100" },
     { "op": "addBusLine", "route": [1486238, 6889699, 0, 1486238, 6894699, 0, 1486238, 6899699, 0], "name": "B6", "colour": "#e1a100" },
     { "op": "addBusLine", "route": [1489238, 6889699, 0, 1489238, 6894699, 0, 1489238, 6899699, 0], "name": "B7", "colour": "#e1a100" },
     { "op": "addBusLine", "route": [1492238, 6889699, 0, 1492238, 6894699, 0, 1492238, 6899699, 0], "name": "B8", "colour": "#e1a100" },
     { "op": "addBusLine", "route": [1495238, 6889699, 0, 1495238, 6894699, 0, 1495238, 6899699, 0], "name": "B9", "colour": "#e1a100" },
     { "op": "addBusLine", "route": [1498238, 6889699, 0, 1498238, 6894699, 0, 1498238, 6899699, 0], "name": "B10", "colour": "#e1a100" },
     { "op": "constructAll" }
   ]
   ```

4. Run `play.mjs` to capture Berlin + 10 buses, Belgrade (converted), and São Paulo (without waiting for full solve):
   ```powershell
   node trainworld/checks/play.mjs start trainworld/data/packs/real/ber.save --port 6195 --cores 3 --mode sandbox
   node trainworld/checks/play.mjs edits C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/ber-bus10-edits.json --port 6195
   node trainworld/checks/play.mjs do --file C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/capture.js --port 6195 --full
   node trainworld/checks/play.mjs reload artifacts/trainworld/perfbench/saves/belgrade-df9whrkk-r1-converted.save --port 6195
   node trainworld/checks/play.mjs do --file C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/capture.js --port 6195 --full
   node trainworld/checks/play.mjs reload artifacts/trainworld/perfbench/saves/sao-paulo-buses-day207.save --port 6195
   node trainworld/checks/play.mjs do --file C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/capture.js --port 6195 --full
   node trainworld/checks/play.mjs stop --port 6195
   ```
   (Stop the background Vite server once all three snapshots are written. Record the `cities` and `markets` lists printed in each snapshot for `--zones` and `--market` below.)

### B2. Cut snapshot variants (`2 min`, 1 core)

Write `C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/cut_snap.py`:
- Classify a line as a **bus line** if **either** any of its stops has `catch_n > 0` **or** `cars < 0.75` (so bus lines stopping only at stations are not missed).
- Keep all non-bus lines plus the first `K` bus lines (`K = 0, 3, 10`).
- Drop stations referenced by no remaining line, renumber `stops` compactly, and slice `st_ll`, `line_n`, `times` (10 floats/stop), `tph` (5 floats/line), `cars`, `catch_n`, `catch_ll` to match.

Run by full path (one command per variant):
```powershell
python C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/cut_snap.py ber-10.json 0 ber-0.json
python C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/cut_snap.py ber-10.json 3 ber-3.json
python C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/cut_snap.py C:/Users/anita/projects/maps/artifacts/trainworld/t3924/snap-after.json 0 nyc-0.json
python C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/cut_snap.py C:/Users/anita/projects/maps/artifacts/trainworld/t3924/snap-after.json 3 nyc-3.json
python C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/cut_snap.py C:/Users/anita/projects/maps/artifacts/trainworld/t3924/snap-after.json 10 nyc-10.json
python C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/cut_snap.py bel-all.json 10 bel-10.json
python C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/cut_snap.py bel-all.json 3 bel-3.json
python C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/cut_snap.py bel-all.json 0 bel-0.json
```

### B3. Baseline hash & throwaway instrumentation (`10–15 min`, 3 cores via `agent_cargo.py`)

1. Run **uninstrumented** `demand_mem` on `ber-0.json` with `--market ","` and record `loads hash`:
   ```powershell
   python trainworld/tools/agent_cargo.py figures --zones <ber_zones> --market "," --net ber --snapshot C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/ber-0.json --rounds 3 --app-order
   ```
2. Add throwaway instrumentation in the worktree (never landed; exact files listed in B9):
   - `trainworld/sim/src/bin/demand_mem.rs`: include `ic` (market) in `--app-order` with 3-block totals (`seg`, `board`, `alight`) and call `ic.cap_with_external(q, &four)` after the last round; apply `--set bus_merge_m=...` to `a`, `e`, **and** `ic`; add `--count-only` and `--period <q>` flags; print the per-population round status and all counts.
   - `trainworld/sim/src/demand/kernel/search.rs`: expose leaf count outside `#[cfg(test)]`; count actual `skims_extend` and `DestSearch::run_by` calls, leaf-destination searches (Idea 1), dirty destinations across crowding rounds (Idea 2), and main-station count (Idea 5).
   - `trainworld/sim/src/demand/kernel/subzones.rs`: count `sz.n` under exact bus stop vs bus line (Idea 3).
   - `trainworld/sim/src/demand/api/solve.rs`, `trainworld/sim/src/demand/api/pass.rs`, `trainworld/sim/src/demand/everyday.rs`, `trainworld/sim/src/demand/intercity/api.rs`, `trainworld/sim/src/demand/intercity/exports.rs`: record per-population `ran` / `skip_uniform` / `skip_settled`, `[search_ms, mode_ms, assign_ms]`, and temporary `IntercityApi::params_mut()` for `bus_merge_m`.
3. Re-run `ber-0.json` with `--market ","` and confirm `loads hash` matches Step B3.1 to the bit.

### B4. Gate 1 — Quiet-case check (FIRST MEASURED RUN) (`5 min`, 3 cores via `agent_cargo.py`)

```powershell
python trainworld/tools/agent_cargo.py figures --zones <ber_zones> --market <ber_markets> --net ber --snapshot C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/ber-0.json --rounds 3 --app-order
```
**Stop rule (Gate 1):** At least 3 of 5 periods must have **all** populations skip round 1 as `skip_uniform`. If not, stop immediately and report per-population round status and `max_load_of_crush`.

### B5. Berlin (3 and 10 bus lines — quiet rail case + market) (`10–15 min`, 3 cores via `agent_cargo.py`)

```powershell
python trainworld/tools/agent_cargo.py figures --zones <ber_zones> --market <ber_markets> --net ber --snapshot C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/ber-3.json --rounds 3 --app-order
python trainworld/tools/agent_cargo.py figures --zones <ber_zones> --market <ber_markets> --net ber --snapshot C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/ber-10.json --rounds 3 --app-order
```
Compute the **rounds share** and **per-stage growth shares**. (If `ber-3` and `ber-10` add 0 newly run period-rounds and both searches and commute pairs grow under 20%, record "no jump on Berlin" as a finding and continue to B6 and B7.)

### B6. New York (0, 3, 10 bus lines — crowded rail case + market) (`15–20 min`, 3 cores via `agent_cargo.py`)

```powershell
python trainworld/tools/agent_cargo.py figures --zones nyc,nhv,hfd,lck --market nyc,phl,pvd,nhv,spf,wor,hfd,lhg,lck --net nyc --snapshot C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/nyc-0.json --rounds 3 --app-order
python trainworld/tools/agent_cargo.py figures --zones nyc,nhv,hfd,lck --market nyc,phl,pvd,nhv,spf,wor,hfd,lhg,lck --net nyc --snapshot C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/nyc-3.json --rounds 3 --app-order
python trainworld/tools/agent_cargo.py figures --zones nyc,nhv,hfd,lck --market nyc,phl,pvd,nhv,spf,wor,hfd,lhg,lck --net nyc --snapshot C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/nyc-10.json --rounds 3 --app-order
```

### B7. Belgrade (all, 10, 3, 0 bus lines + market + `bus_merge_m` sweep) (`~60 min`, 3 cores via `agent_cargo.py`)

Full 5-period solves (one command per file):
```powershell
python trainworld/tools/agent_cargo.py figures --zones <beg_zones> --market <beg_markets> --net beg --snapshot C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/bel-all.json --rounds 3 --app-order --lines C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/bel-all-lines.csv
python trainworld/tools/agent_cargo.py figures --zones <beg_zones> --market <beg_markets> --net beg --snapshot C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/bel-10.json --rounds 3 --app-order --lines C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/bel-10-lines.csv
python trainworld/tools/agent_cargo.py figures --zones <beg_zones> --market <beg_markets> --net beg --snapshot C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/bel-3.json --rounds 3 --app-order --lines C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/bel-3-lines.csv
python trainworld/tools/agent_cargo.py figures --zones <beg_zones> --market <beg_markets> --net beg --snapshot C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/bel-0.json --rounds 3 --app-order --lines C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/bel-0-lines.csv
```
Coarser `bus_merge_m` comparison (500 m, 1000 m, 1500 m, applied to commutes, everyday, and market) on `--period 0 --rounds 2`:
```powershell
python trainworld/tools/agent_cargo.py figures --zones <beg_zones> --market <beg_markets> --net beg --snapshot C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/bel-all.json --period 0 --rounds 2 --app-order --set bus_merge_m=500 --lines C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/bel-m500-lines.csv
python trainworld/tools/agent_cargo.py figures --zones <beg_zones> --market <beg_markets> --net beg --snapshot C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/bel-all.json --period 0 --rounds 2 --app-order --set bus_merge_m=1000 --lines C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/bel-m1000-lines.csv
python trainworld/tools/agent_cargo.py figures --zones <beg_zones> --market <beg_markets> --net beg --snapshot C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/bel-all.json --period 0 --rounds 2 --app-order --set bus_merge_m=1500 --lines C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/bel-m1500-lines.csv
```

### B8. São Paulo (count-only) (`1–2 min`, 3 cores via `agent_cargo.py`)

```powershell
python trainworld/tools/agent_cargo.py figures --zones <sao_zone> --market "," --net sao --snapshot C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/sao-all.json --count-only --set bus_merge_m=500
python trainworld/tools/agent_cargo.py figures --zones <sao_zone> --market "," --net sao --snapshot C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/sao-all.json --count-only --set bus_merge_m=1000
python trainworld/tools/agent_cargo.py figures --zones <sao_zone> --market "," --net sao --snapshot C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7355-measure/sao-all.json --count-only --set bus_merge_m=1500
```
Only if `S < 4000` at 500 m, run one free-flow period (`--period 0 --rounds 0`); otherwise stop at `--count-only`.

### B9. Restore all throwaway Rust edits & write `trainworld/notes/T-7355.md` (`2 min`)

```powershell
node trainworld/checks/agent-tree.mjs restore t7355-measure trainworld/sim/src/bin/demand_mem.rs trainworld/sim/src/demand/kernel/search.rs trainworld/sim/src/demand/kernel/subzones.rs trainworld/sim/src/demand/api/solve.rs trainworld/sim/src/demand/api/pass.rs trainworld/sim/src/demand/everyday.rs trainworld/sim/src/demand/intercity/api.rs trainworld/sim/src/demand/intercity/exports.rs
```
Confirm `git status` shows only `trainworld/notes/T-7355.md` modified.

## Stop rules (counts only)

- **Bit-exactness (B3)**: if `loads hash` on `ber-0.json` (`--market ","`) differs between uninstrumented and instrumented builds, stop and fix the scratch instrumentation before running B4–B8.
- **Gate 1 (B4, Berlin 0 buses)**: if fewer than 3 of 5 periods have all populations skip round 1 as `skip_uniform`, stop and report per-population status and `max_load_of_crush`.
- **Berlin jump check (B5)**: if `ber-3` and `ber-10` add 0 newly run period-rounds AND both searches and commute pairs grow under 20%, record "no jump on Berlin" as an answer and continue to B6 and B7.
- **São Paulo guard (B8)**: do not run any solve pass if demand stations $S \ge 4000$ at 500 m; keep São Paulo strictly count-only.

## Production files

Changed only in the tree for counters and restored before the report; none of them lands.

- trainworld/sim/src/bin/demand_mem.rs#*
- trainworld/sim/src/demand/kernel/search.rs#*
- trainworld/sim/src/demand/kernel/subzones.rs#*
- trainworld/sim/src/demand/api/solve.rs#*
- trainworld/sim/src/demand/api/pass.rs#*
- trainworld/sim/src/demand/everyday.rs#*
- trainworld/sim/src/demand/intercity/api.rs#*
- trainworld/sim/src/demand/intercity/exports.rs#*

## What the player will see

Nothing. No production code, save format, UI, or demand figures change.

## End state

1. A results table in `trainworld/notes/T-7355.md` covering `ber-0/3/10`, `nyc-0/3/10`, `bel-all/10/3/0` (plus Belgrade period-0 `bus_merge_m` 500/1000/1500 rider drift), and `sao-paulo` (counts at 500/1000/1500 m): real stops, demand stations $S$, leaf stations, searches executed, subzones `sz.n`, commute/everyday/market pairs, per-population and whole-period rounds (`ran` / `skip_uniform` / `skip_settled`), and the `[search, mode, assign]` ms split.
2. Direct answer to the first question using the defined **rounds share** vs **per-stage growth shares**.
3. A ranked list in `trainworld/notes/T-7355.md` of the six ideas (plus auto-coarser `bus_merge_m`), each with the exact counts it would eliminate (and Ideas 4 and 6 plainly marked as judged by reading only) and a build / skip recommendation.

VERDICT: simplest

PLAN COMPLETE.
