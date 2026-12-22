# T-7302 Diagnosis: Lone Line Width & Sudden Widening (Warsaw Day 382)

## 1. What changes on the green line at Warszawa Zachodnia (z15.0)
- **Spot:** Line 4 ("Line 1", green) northern approach across al. Prymasa Tysiąclecia (`20.956–20.965 E`, `52.2185–52.2205 N`), `wLine=8.58 px`, `loneW=10.64 px`, `G=2.72 px`, `growth=0`, `bandOn=1`, `bandPitch=10.09 m`.
- **Unchanged inputs:** Track count changes (`e=441/442/467` 1-trk -> `e=472/477/470/478/475/474/421` 3-trk -> `e=207/395` 8-trk), but `lane=(0,0)`, `railOff=(0,0)`, `blueprint=false`, `cap=0` (Zachodnia box is east at `e=395`, `20.9651 E`). Neither parting (T-6998), station box (T-236), nor planned double (T-331) fires here.
- **Exact changing input:** `band` width-loss (`widthRamp` on `contact`). West of the bridge (`e=441..472` to `20.96034 E`), `steadyBeside` (`reach=SPAN_M=70 m`, `HOLD_RUN_M=2000 m`) keeps green and light blue (Line 6) in one 2-line walk until blue turns >25° north (`COS_MIN=0.9`). `runWidths` (T-7258, `7b94d5f55`) stamps the walk's tightest `contact=5.17 m` across every sample of `e=441..472` even after green is alone on its own track (`slot=0`, `m=0`). Because `5.17 < 10.09 m`, `widthLoss=0.200`, `pairExtra=0` (since `slot=0`), and `-bandGap (-1 px)` cuts green to **`5.86 px` (55% of `10.64 px`)**.
- **The jump:** At `e=477` (`20.96042–20.96078 E`, `seg#962..957`), the 2-line walk ends and `contact` eases from `5.17 m` to `SOLO_CONTACT=242 m` over `SMOOTH_M=250 m`. `widthRamp` transitions `0.200 -> 0` only across `contact ∈ [10.09, 15.65 m]` (`seg#960..957`), so green snaps **`5.86 -> 10.64 px` in ~25 m** (same on blue `e=436`, `seg#7935..7936`). Picture: `artifacts/trainworld/scratch/t7302/t7302-where-2026-12-20.png` (ready to copy to `artifacts/trainworld/review/t7302-where-2026-12-20.png`).

## 2. Why sudden on 8800 (0.5.0.5 `63ef9cf7f`) vs gradual on 0.5.0.4, and T-7257/T-7258
- **0.5.0.4 (published, `pack=false`):** `ribbonSlots.ts` eases `q` (`widthLoss: 0.2 -> 0`, `highCm=0`) linearly over the full `SMOOTH_M=250 m` S-curve -> gradual.
- **8800 (`pack=true`, `7b94d5f55` T-7258):** Before T-7258, `contact` along `e=442..472` rose gradually as green and blue physically diverged, reaching `>15.65 m` before the walk ended. T-7258's `runWidths` pinned `contact=5.17 m` to the walk boundary, exposing the `SOLO_CONTACT=242 m` ease (from T-6238 `f315026cd`, kept in T-7174 `fa17e6057`), which compresses the `5.55 m` active `widthRamp` window into `5.55 / 236.8 = 2.3%` of the 250 m S-curve (~25 m).
- **Restore gradual:** Ease `widthLoss` (or a `0..1` weight on `widthRamp`) directly over `SMOOTH_M` instead of interpolating `contact` to `SOLO_CONTACT=242 m`, and drop `runWidths` pinning wide stretches to the tightest contact.
- **T-7257 / T-7258:** Both 12-20 morning complaints (Warsaw East 3× order swaps + repeated thickness changes, `repeats.md:120`) were folded into T-7258 when T-7257 was closed without code (`ARCHIVE.md:9`). T-7258 fixed swaps (rail rank) and *mid-walk* thickness oscillation (Budki Szczęśliwickie), but left lone lines thinned by a walk's tightest contact unfixed and introduced the sudden cliff at walk ends (`T-7258.md:42`).

## 3. Code places that change a lone line's width at a fixed zoom
- **`WIDTH_CHANGES` (`strokeWidth.ts:125-145`):**
  1. `parting` (`lineSpreadPx = max(g*growth, g-W)`): widens doubles (`lane>0`) once `G > 4/7 * loneW`, plus island doubles (`lane>1`) even while `growth=0` if `g > loneW` (restored by T-7156 `df9bdeebb`), and `F_SPLIT` single-track station splits (`F_PAIR_XO` stays `lane=0`). Breaks rule while still one stroke; past answers: T-6998 (12-18), T-6143 (12-11 a-23), T-7104 (12-19), T-7156 (12-19).
  2. `stationBox` (`u_cap = 0.3 * boxWhite`, `rendererDraw.ts:91`, `STROKE_VS:307,340`): caps line width inside boxes at z>=14. Breaks rule; past answer: T-236 (crowd visibility inside boxes).
  3. `plannedDouble` (`bpLine`, `STROKE_VS:306,316`): adds full `lv*G` on planned doubles over `u_bp.x * tk`. Breaks rule; past answer: T-331 / T-322.
- **Outside `WIDTH_CHANGES`:**
  4. **Built vs planned (`F_BLUEPRINT`, `STROKE_VS:316,411`):** planned stretches draw at `u_bp.x * tk` (~43–60% of built `1.24 * wLine`); `strokeWidth.test.ts` never compares built to planned. Breaks rule; past answer: T-331 / T-322.
  5. **Part-selected edges (`u_sel_edges`, `STROKE_VS:389-392,460`):** adds `wSel` only on selected edges (intentional selection highlight, T-5735/T-5748).
  6. **Traffic riders (`a_wmul.x`):** varies by ridership per stretch (Traffic view only, T-3580/T-5464). (Built train `LINE_K=1.24` T-5733 and Line-view `TRAM_WIDTH=0.75` T-7024 are constant along a line.)

## 4. Bundling conditions that thin a line when full-width strokes would not overlap
1. **`runWidths` (`ribbonSlots.ts:563-581`, T-7258):** stamps minimum `contact` across an entire walk, thinning wide/diverging stretches.
2. **`steadyBeside` hold/reach (`corridors.ts:13,19,745-750`, `lineBands.ts:801`):** `CORRIDOR_M=20 m`, 30 m hysteresis, `HOLD_M=50 m` over `HOLD_RUN_M=2000 m`, and `reach=SPAN_M=70 m` (`pack=true`) keep non-overlapping tracks in one walk.
3. **`SMOOTH_M=250..800 m` & `SOLO_CONTACT=242 m` (`bandConstants.ts:63`, `ribbonSlots.ts:823-828`):** eases on the fewer-lines side after departure (and compresses `widthRamp` to ~25 m under `pack=true`).
4. **Pool-mean `contact` & `rampStart` (`ribbonSlots.ts:452`, `bandConstants.ts:58`):** `at = 2*(l.mid-r.mid)/(L+R)` with `0.8/1.24` starts thinning before edge-to-edge touch when `R>=2` (~36% early at `R=3`), and uses `LINE_K=1.24` for trams instead of `0.93`.
5. **Published `fitGroups` (`pack=false`, `lineBands.ts:1139-1155`):** fixes ribbons at z15 (`FIT_UNITS`), thinning lines at z15.1–16.2 that no longer overlap.
6. **Anchor pins (`ribbonSlots.ts:657-682`):** pins lone branches at 3+-way joints to the widest ribbon there, easing out over `SMOOTH_M`.
7. **Zero-slot `pairExtra` drop (`STROKE_VS:321-326`):** a 2-line walk member at `slot=0` gets `pairExtra=0` while losing `bandWidth` + `u_band_gap`.

## 5. Simplest model satisfying Anita's rule (and earlier answers it changes)
- **Model:** A lone line has one width `W(zoom, kind)` everywhere its full-width stroke does not overlap another line's. Narrowing triggers only on actual edge-to-edge full-width overlap at the current zoom (`d < 0.5*(W_a + W_b)`, using each line's own `W` including `TRAM_WIDTH`, no `runWidths` tightest-contact propagation, no 70 m `reach` for width), and `widthLoss` eases directly (`0..1` over a smooth ramp, never via `SOLO_CONTACT`). Outside explicit exceptions, lone doubles keep `W` until tracks physically part (`G >= W`).
- **Earlier answers changed:** reverses T-7258 (`runWidths` tightest-width walk), T-6181/T-6147 (70 m reach / z15 fixed fit), and (if lone-line uniformity is applied strictly) T-7156 (`g-W` island bulge, back to T-7104's trade `a-2026-12-19-7`); confirm with Anita whether T-236 (station box cap) and T-331 (narrower planned track) remain explicit exceptions.
