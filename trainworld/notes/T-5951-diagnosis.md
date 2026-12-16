# T-5951 Held-Saves Diagnosis

Verdict analyzed: `artifacts/trainworld/held-saves/verdicts/f4e9baa3d8831b069fb57cfec781665f428a88b8-147dfb7f41ea61474512dd4f2875eca20b634c2c-6553ef01dee552fa6cebd18ed7f1934169685c02.json`
(87 route differences across 40 held saves / 1,870 running lines: 18 `length` longer, 24 `length` shorter, 45 `length` unchanged with run-1 or tie-shift diffs; 0 stopped).

## Premise tested

> Letting a shunt pass junctions only ever lets a line turn back sooner, so no route gets longer.

**Result: False**, for three distinct reasons — **one real regression (fault)** and **two intended consequences of `mend_old_cycles` + `XO_TIE_S` pricing**:

1. **Real fault (`shunt.rs::shunt_onward`)**: adding `.filter(|&(o, _, _)| self.edge_tracks[o as usize] >= 2)` to shared `shunt_onward` broke multi-piece **single-track** shunts in `shunt_next` -> `shunt_walk` (`polska-day-15922 L54`, `+3,900.5 m`).
2. **Load-order cascades in `mend_old_cycles` (2 lines)**: when an earlier line moves or lays a far crossover on a legacy save, a later line that previously relied on the old crossover loses it (`game-day-324 L56`, `+63,636.0 m`; `world-sandbox-day-73 L1`, `+1,561.3 m`).
3. **Existing far crossover reused within `XO_TIE_S = 20 s` (32 lines: 15 Run-0 longer, 17 Run-1-only longer)**: once a shunt can cross a narrowing/junction, an existing far-side crossover (e.g. `753.9 m` out-and-back at `40 m/s` = `18.85 s < 20.0 s`) beats laying a new arrival-side crossover (`0 m` extra, `+20 s` `XO_TIE_S`) by time.

---

## Detailed traces of the biggest longer routes

### 1. `polska-day-15922` L54 (`Strzegom - Bielawa`, `70.295 -> 74.196 km`, `+3,900.5 m`) — FAULT

`L54` is the **only** line that changed in `polska-day-15922`. Between `STOP[3]` (`n2402 Świebodzice Centralne`) and `STOP[4]` (`n2275 Świebodzice Wschodnie`), `L54` reverses past `n2271 (Wałbrzych Śródmieście)`.

At `n2342`, double-track `e2302` (`t2`, 240 m) meets single-track `e2373` (`t1`, 121 m, `n2342->n2341`), which continues through plain joint `n2341` onto single-track `e2371` (`t1`, 341 m, `n2341->n2340`).

Print output:
```text
[40] e2302(t2,ways=[0, 0],120m,n2271->n2342,cut=false) shunts_from=["h=e2373(d1,len=121)->walk=None"]
[41] e2373(t1,ways=[0],121m,n2342->n2341,cut=false) shunts_from=[]
[42] e2371(t1,ways=[0],341m,n2341->n2340,cut=false) shunts_from=[]
```

- **Before T-5951**: `shunt_plain_next` had **no** `edge_tracks >= 2` filter, so `shunt_walk(e2373, 240.0)` walked `e2373 (121 m) -> e2371 (119 m)` and reversed 240 m past `n2342`.
- **After T-5951**: `shunt_onward` filters `.filter(|&(o, _, _)| self.edge_tracks[o as usize] >= 2)`. Because `shunt_next` delegates to `shunt_onward`, `shunt_walk(e2373, 240.0)` stops at `n2341` and returns `None`. `L54` is forced to run 1,950 m down the single-track branch (`e2373 -> e2371 -> e2370 -> e2369 -> e794 -> n2368 Wałbrzych Nowe Miasto`) to `e2368` (`t1`, 734 m `>= 240 m`) and back (`+3,900.5 m`).
- **Fix**: Remove `.filter(|&(o, _, _)| self.edge_tracks[o as usize] >= 2)` from `shunt_onward` in `trainworld/sim/src/track/shunt.rs` and apply `self.edge_tracks[o as usize] >= 2` only inside `far_turn_run` (where the original `edge_tracks < 2` stop lived) and `stub_at` (`push_shunt_legs` only registers wrong-way legs on `edge_tracks >= 2`). Add a unit test for a multi-piece single-track shunt (`shunt_walk` + `shunt_span`).

### 2. `game-day-324` L56 (`根北線 斜里標津間`, `54.040 -> 117.676 km`, `+63,636.0 m`) — Load-order cascade

Print output during `mend_old_cycles`:
```text
[LAY] L0 try cand=Candidate { piece: 65, part: 0, a_key: 0, b_key: 1, s0_dm: 0, s1_dm: 196, far: None } cost=7082.3 best_closed=inf laid_so_far=0
[LAY] L0 try cand=Candidate { piece: 190, part: 0, a_key: 1, b_key: 0, s0_dm: 4, s1_dm: 200, far: Some(66) } cost=7158.9 best_closed=inf laid_so_far=0
[LAY] L0 DONE existing/no-more-cands cost=7116.1 best_closed=7116.1 laid_singles=[3205, 3214, 3217]
...
[LAY] L56 try cand=Candidate { piece: 190, part: 0, a_key: 0, b_key: 1, s0_dm: 1004, s1_dm: 1200, far: None } cost=2789.2 best_closed=4357.3 laid_so_far=0
[LAY] L56 try cand=Candidate { piece: 65, part: 0, a_key: 1, b_key: 0, s0_dm: 1000, s1_dm: 1196, far: Some(66) } cost=2797.5 best_closed=4357.3 laid_so_far=0
[LAY] L56 DONE existing/no-more-cands cost=4357.3 best_closed=4357.3 laid_singles=[]
```

- At Shari (`n66`), `L0` (mended first) fails to fit a near crossover on `e65` (west side). With T-5951's `Walk::PastJunction(None)`, `L0` now succeeds with `far: Some(66)` on `e190`, stepping past junction `n180` to lay `e3205` on `e54` (east side, `+876.4 m` out-and-back; reused by `L0`, `L1`, `L6`, `L50`).
- Previously, `L0` could not step past `n180`, so a west-side crossover ~1.8 km from Shari was laid instead. `L56` (arriving at Shari from the east; neither near `e190` nor far `e65` fits) previously reused that 1.8 km west crossover (`old_seg = 3,596 m`). Without it, `L56` runs 32.3 km west to `n61 (つくしケ丘)` (`e3225`) and back (`new_seg = 67,703 m`).
- Same load-order cascade class already accepted and pinned in T-6671 (`game-day-324` L16/L41/L44/L54).

### 3. `world-sandbox-day-73` L1 (`Line 2`, `32.273 -> 33.834 km`, `+1,561.3 m` on both runs) — Load-order cascade

- `L1`'s final hop `n60 (Duque de Pastrana) -> n20 (Manoteras)` reverses past `n32 (Virgen del Cortijo)`.
- With T-5951, `L4` moves its `far: Some(32)` crossover `e162` 83.2 m closer onto 4-track `e158` (`-166.5 m` for `L4`) instead of 2-track `e52`. `L1` can no longer use `L4`'s 2-track crossover on `e52`, so during `relay_load_lines` it runs 780 m farther to `L18`'s new `far: Some(21)` crossover `e243` past `n21 (Las Tablas)` (`+1,561.3 m` round-trip).

### 4. The `+753.9 m` / `+876.4 m` / `+332..+952 m` family (32 lines) — Existing far crossover within `XO_TIE_S`

Example: `game-day-324 L46` (`+753.9 m` at `n13 網走`), `world-sandbox-day-73 L20` (`+753.9 m` at `n346 Southeast Los Villares`), `helsinki-day-114 L35` (`dR1 = +951 m` at `n538 Koidu`):
```text
L46: R0 shunt(k=4,m=2,rem=Some(234.95)): e3326(t4,102m,n13->n5310) -> *SW*e3325(t4,35m,n5310->n5309) -> e33(t4,5m,n5309->n4202) -> *REV*e34(t2,1927m)
[LAY] L46 try cand=Candidate { piece: 887, ... far: None } ... laid_singles=[3494]
```
- `L46` lays no crossover at Abashiri (`n13`). An earlier line's far crossover `e3327` sits 5 m before the 4-to-2 narrowing `n4202`. Before T-5951, `shunt_walk` stopped at `n4202`, forcing `L46` to lay/use a near crossover (`+XO_TIE_S = 20 s`). Now `shunt_walk` passes `n4202`, so reusing `e3327` costs `753.9 m / 40 m/s = 18.85 s < 20.0 s`, beating a new near crossover on time (matching `turns_tests.rs` Test 4).
- Same for `L6` R0 / `L1` / `L50` / `L0` at Shari `e3205` (`+876.4 m`), `L123` at Shihoro (`+876.4 m`) and Higashikawa (`+753.9 m`), `L66/L67/L73/L106/L111/L159`, `world-sandbox L20`, `korea L8/L105/L112/L115/L146/L159`, `helsinki L35/L36` (12 saves), and `new-york L0` (`+332 m` past junction `n9` to bare end `n17`).

---

## All 87 differences classified by kind

| Kind | Count | `len+` | `len-` | `len=` (R1 / tie) | Verdict |
|---|---:|---:|---:|---:|---|
| **K1. Single-track multi-piece shunt regression** (`polska-day-15922 L54`, `+3.9 km`) | 1 | 1 | 0 | 0 | **FAULT** — fix `shunt.rs::shunt_onward` (`edge_tracks >= 2` belongs in `far_turn_run`, not `shunt_onward`) |
| **K2. Load-order cascade from earlier line's moved/new far XO** (`game-day-324 L56` `+63.6 km`, `world-sandbox-day-73 L1` `+1.56 km`) | 2 | 2 | 0 | 0 | **Keep & pin** (legacy `mend_old_cycles` load-order cascade, same class as T-6671) |
| **K3. Existing/shared far XO now usable past junction/narrowing, cheaper than new near XO within `XO_TIE_S`** (`+332..+952 m`, incl. `L6` which is `+876.4 m` R0 / `-167 m` R1) | 32 | 15 | 0 | 17 | **Keep & pin** (intended effect of T-5951 + existing `XO_TIE_S = 20 s` rule) |
| **K4. Far XO moved ~83 m closer before a 4-to-2 narrowing** (`-161..-191 m`, e.g. `L70`, `L5`, `L24`, `L23`, `L51`, `L91`, `L92`, `sandbox L4/L7`) | 24 | 0 | 9 | 15 | **Keep & pin** (intended T-5951 fix: `460.18 -> 376.95 m` each way) |
| **K5. Newly enabled shunt/far-XO past junction eliminates long detour** (`-684 m` to `-130 km`, e.g. `L41` Shihoro `-58.4 km`, `L44` Teshikaga `-130 km`, `L153` `-108 km`, `L16` `-85 km`, `L154` `-37 km`, `sandbox L2` `-20.7 km`, `L54` `-14.6 km`, `helsinki L7` `-2.4 km` x6) | 23 | 0 | 15 | 8 | **Keep & pin** (intended T-5951 fix) |
| **K6. Equal-length terminus tie-shift** (`|dR0|, |dR1| <= 2 m`, `102..112 m` off: `game-day-324 L7, L26, L64, L85, L104`) | 5 | 0 | 0 | 5 | **Keep & pin** (equal-length tie-shift after adjacent XO moved) |
| **Total** | **87** | **18** | **24** | **45** | **1 fault to fix; 86 to pin after fix & re-check** |
