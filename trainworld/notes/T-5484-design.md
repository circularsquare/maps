# T-5484 (Stage 4): design

The gate, steps, symbol lists and tests are in `notes/T-5484.md`; callers in `notes/T-5484-prep.md`. Line numbers here
are on master `9834fe3c8`.

## 1. Short design (for Anita)

**What a line stores**
- Today a rail line stores its stops five times. The real record is the two runs: out and back, each stop with its station, side, platform, and whether you pinned it. Four copies are worked out from the runs: the station list, the one-way stops, the stand-ins (another station a run stops at instead) and the platform picks. One function rewrites the copies after every edit, and several edits still read or write the copies directly.
- After this change the two runs are the only stored stop record. One-way stops, stand-ins and platform picks are read off the runs (the old route search keeps a read-only cache of one-way stops and platforms until T-5537). The station list you see stays, but it is worked out from the runs in one place and never edited on its own.
- Choosing which platform a run uses moves into the router. An Auto stop may stop at any stop point of its own station (or station complex) that serves the way the train arrives. The router takes the cheapest full cycle and prefers the stop point the line uses now. Whether a run stops at a station at all is still decided when the runs are written.

**What players see**
- Nothing should change. All of these keep the same controls and the same results:
  - adding, removing and reordering stops
  - shift-click for a one-way stop
  - the track chip
  - tapping the other leg of a split
  - picking a platform
  - Exact stops with their own return list
  - board-only and disembark-only stops
  - waypoints
- Simple stops write the return as the way out reversed, as Auto stops. Exact lets you edit each run. Both store the same two runs, as now.
- One difference (agreed 12-05): a new click no longer makes a run stop at a different station up to 300 m away. It uses another platform of the same station or complex, or passes. Lines that already do this keep running as they are.

**Saves**
- No save-level bump and no server change. The runs block (LRS1, level 72) already holds everything.
- New saves stop writing the copies: LOS1, LPF2, and the per-stop picks in the line record. The code that reads them stays for older saves.
- Every published build is older than level 72. On load, an older save's one-way stops, stand-ins and platform picks are turned into runs once, using the routes the save already holds. The next save writes them in the new form.
- Round-trip check: a save loaded and saved twice must come out byte-identical the second time. Checked on the real NYC and Tallinn saves, with every line still running and NYC rail trips within 1%.

**Her calls (12-05):** drop the 300 m stand-in; keep older saves' one-way stops and platform picks (option A).

The rule after this stage: **each run's stored list says exactly where that run's trains stop. Anything else about
stops is read from it.**

## 2. Traps: names not to list (whole-word collisions or code that stays)

- **Common words:** `stops`, `ones`, `picks`, `plats` are fields, locals, TS `stops`, and `StopRules` members.
- **`stops_at`:** also defined in `pipeline/realcorridors.py:718` and a local at `service/build.rs:135`.
- **`asymmetric`:** a `LineSvc` field (`service/build.rs:340`, `wasm/snapshot.rs:478`).
- **`all_nodes`:** locals in `net/spread.rs:494` and onward.
- **`legs`:** also the module `wasm/legs.rs`.
- **Kept:**
  - `autofill`, which is rewritten
  - `stand_in` and `StandIn` (TS `standIn` is unrelated: `app/src/workers/demandCache.ts:76`)
  - `stop_ways`, `StopWay`, `line_stop_ways`, `line_stop_picks` (the app reads them at `stateRowsParts.ts:573, 577`)
  - `line_stops` (421 hits, including `sim/src/demand/network.rs`)
  - `ones_of`, `match_run`, `one_stop_side`
  - `one_way_by_track`, which is a different word from `line_one_way_by_track`
- **Rename-dodge check:** `checks/deletes.mjs:17` flags new names starting `legacy_`, `old_` or `compat_`.

**App and JS checks:** no TS change is needed. The WASM functions the app calls keep their signatures:
`line_one_stops`, `line_stop_picks`, `set_stop_pick`, `platform_stop`, `line_visits` (`clockEdits.ts:458, 591`;
`stateRowsParts.ts:573-580`).

**Line count:** the filed −1,200 to −1,800 is out of reach under option A with the hop router's readers left for T-5537;
the gate is −700.
