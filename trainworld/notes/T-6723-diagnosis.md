# T-6723 diagnosis: `t3961_split_station_merged_as_anchor`

## Premise tested
Landing B assumed that probing every stepped line simultaneously in its own shortfall direction (`-1%` when over fleet, `+1%` otherwise) measures each line's own-rate trip slope `rise` off full track just as master's uniform `+1%` probe did.

## Observation (1 filtered run)
Ran `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test track::derived::tests::merge::t3961_split_station_merged_as_anchor --nocapture` with temporary prints in `settle_counts` (slot 4 / LOW) for `single true curved true`.

1. **Opposite-sign simultaneous probing cancels out on shared sub-capacity track and clamps `rise` to `0.0`.**
   During `old_twins` (`stopping_twins`), both `split` and `cut` share single track between line 0 (`~1.67 tph`) and line 1 (`~2.76 tph`). Neither is at capacity (`got == bumped`, `frac == ±0.01`, no reversed bump). On rounds 2 and 4, line 0 is short (`sign = +1`, probes `+1%`) while line 1 is over fleet (`sign = -1`, probes `-1%`). Because line 1's rate is larger, total shared-track load drops during the probe, so line 0's `probe` trip *falls* on an upward bump and `((probe - trip) / frac).max(0.0)` clamps `rise` to `0.0`:
   ```text
   [DIAG old_twins]   step r=2 id=0 lev=4 old=1.644856572 bumped=1.661305070 signed=+0.0100 got=1.661305070 frac=+0.010000000 trip=2152.874245 probe=2127.049707 rise=0.000000 res=-58.830649 want=1.672183156
   [DIAG old_twins]   step r=2 id=1 lev=4 old=2.777283907 bumped=2.749511003 signed=-0.0100 got=2.749511003 frac=-0.010000000 trip=2611.721536 probe=2585.885050 rise=2583.648587 res=+53.492191 want=2.766987801
   [DIAG old_twins]   step r=4 id=0 lev=4 old=1.668883920 bumped=1.685572743 signed=+0.0100 got=1.685572743 frac=+0.010000000 trip=2152.909795 probe=2127.390148 rise=0.000000 res=-7.043463 want=1.672155499
   ```
2. **The undamped jumps trigger `SWING_TURNS` (3) and prematurely freeze line 0 outside `SETTLED`.**
   With `rise = 0` on steep Kingman track (true slope ~2500–7000 s/tph), line 0 overshoots its fleet at r=2 and r=4, hitting `near_turns = 3` at r=5. At r=6, T-1283's swing catch freezes (`keep = true`) line 0 on both twins at `short = +0.000280` (2.8× `SETTLED = 0.0001`) and records it in `settle_kept`:
   ```text
   [DIAG old_twins] r=7 BREAK !active
   [DIAG old_twins]   id=0 lev=4 rate=1.671730638 trip=2152.853169 short=0.000280389 sign=1 held=false keep=true sw=(3,false)
   ```
3. **`split.merge_old_stations()` + `split.reload()` invalidates `settle_kept`, letting `split` converge while `cut` stays frozen.**
   Merging the curved split piece shifts `trip` in the low bits, so `settle_kept.contains(&left)` (which checks `trip.to_bits()`) misses on `split`:
   ```text
   [DIAG split_merged_reload]   pre id=0 lev=4 rate=1.671730399 trip=2152.853378 runs=1.000000 short=0.000280434 sign=1 held=false keep=false off=true sw=(0,false)
   [DIAG split_merged_reload] r=4 BREAK !active
   [DIAG split_merged_reload]   id=0 lev=4 rate=1.672020316 trip=2153.008210 short=0.000035148 sign=0 held=false keep=false sw=(0,false)
   ```
   `cut` was never re-merged and stayed frozen at `2152.853169 s` (`short = +0.000280`), while `split` converged to `2153.008210 s` (`short = +0.000035`). The `0.155041 s` gap (almost all delay: `1055.689558` vs `1055.534588 s`) exceeds `5e-5` (`0.107650 s`).

## Candidates ruled out
- **Different round within `SETTLED`**: no — `cut` stopped at `short = +0.000280` (2.8× `SETTLED`), frozen by `keep = true`.
- **Reversed bump / zero-rise guard**: no — `got == bumped` and `frac == ±0.01` on every round r=1..6; `rise = 0` came from `.max(0.0)` on a negative `(probe - trip) / frac`.
- **Different shortfall signs from anchor capacity split**: no — `split` and `cut` had identical signs and trajectories through `stopping_twins`.

## Next run: code fix (not a tolerance change)
- **Code fix (one line)**: only probe downward (`-PROBE`) when an over-fleet line is on full track (`at[j][lev].1 == -1 && self.on_full_track(&worst, ids[j], lev)`), keeping uniform `+PROBE` off full track so shared sub-capacity lines never cancel each other's bump during a simultaneous probe (note: if a full track has both an over-fleet line and a held under-fleet line, opposite bumps can still cancel at capacity; check whether the 3 tests and paired saves need uniform-direction or full-track-only downward probing).
- The test's `5e-5` tolerance is protecting curved split-vs-anchor equivalence and should not be relaxed — it caught a real solver fault where opposite-sign probing froze `cut` at 2.8× `SETTLED`.
