VERDICT: simplest

1. **Simpler model:** No simpler model fits the scope without changing small towns or cities with published workplace counts. No parallel model, old-save path, or post-pass is added; it changes only `job_blend`, `global_config`, and `with_country_keys` in [plan_config.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/plan_config.py#L99-L171). The 10M threshold is honestly marked "on the edge" ([T-791-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-791-plan.md#L18)).
   - rule: In a planned city of at least 10 million people whose jobs come only from the proxy, the population share follows the country's ILO vulnerable-employment share down to 0% (instead of stopping at 20%), giving the difference to non-residential buildings; exceptions: cities under 10M keep the 20% floor (keep — preserves the Toronto/London fit and thin-OSM small towns), countries with a `jobs` hook or no World Bank figure keep the existing blend (keep — published counts stay untouched and missing data falls back safely).

2. **Edit time:** edit time ok
   - Build-time config formula only ([plan_config.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/plan_config.py#L99-L171)); no runtime, preview, save, or cell-loop work added.

3. **Derived state:** derived state: none
   - `tier0.blend_of` ([tier0.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/tier0.py#L831-L835)) remains the sole resolver; OSM weight stays at 50% so existing `tier0_signals.npz` caches and place caps ([tier0.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/tier0.py#L710-L713)) remain valid.

4. **Player-visible extras:** visible: as asked
   - Only job placement in qualifying rebuilt megacities changes; no new UI, controls, or strings. The separate Mosstat okrug investigation is properly held under "Not asked for" ([T-791-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-791-plan.md#L92-L94)).

5. **Limits:** limits: ok
   - No fixed speed/memory threshold, no penalty/refusal/limit loosened (uses existing `top_cell_jobs` 80,000 and `top_cell_jobs_vs_size` 800 in [pack_gate.py](file:///C:/Users/anita/projects/maps/trainworld/checks/pack_gate.py#L87-L92)). 0 track rule rows added/removed/rewritten.

6. **Gaps:** gaps: two minor fixes needed before/at build
   - **Caller guard + test:** [test_guests.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_guests.py#L62) and [test_guests.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/test_guests.py#L206) call `plan_config.with_country_keys` with a minimal row/cfg lacking `"people"`, `"iso2"`, and `"job_blend"`. `with_country_keys` must guard on `.get(...)` / `"job_blend" in cfg`, and the done commands should also run `venv/Scripts/python.exe trainworld/pipeline/test_guests.py` (allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L282)).
   - **Docs:** [T-791-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-791-plan.md#L101) adds a row to [demand-rules.md](file:///C:/Users/anita/projects/maps/trainworld/docs/demand-rules.md#L34-L48) without drafting the wording (must stay ≤ 30 words, ≤ 1 condition, or omit if proxy weights stay in `country-data.md`). Also [data-register.md](file:///C:/Users/anita/projects/maps/trainworld/docs/data-register.md#L248) still says Russia uses `30/50/20` and is missing from Production files.
   - **Verified OK:** all callers of `job_blend`, `global_config`, `with_country_keys`, and `blend_of` match grep ([admin_totals.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/admin_totals.py#L345), [build_city.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/build_city.py#L544), [tier0.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/tier0.py#L710), [tier0.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/tier0.py#L1084), [tier0.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/tier0.py#L1094)); both done commands and a scratch replay script are permitted by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L282-L305); pipeline-only budget matches [T-7689-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7689-plan.md#L155-L157); test comment cites `docs/country-data.md` "Jobs"; line refs to `TASKS.md:516-519` drifted to [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L484-L487).

## Goals

- T-791 has no goal tag in its head line ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L484)).
- goals: none further away (checked all sections of [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L1-L58)).

## Extra questions

- **Other big cities changed, by how much, and evidence:** Checked all 37 rows with `people >= 10,000,000` in [world_plan.json](file:///C:/Users/anita/projects/maps/trainworld/pipeline/world_plan.json) against cached `SL.EMP.VULN.ZS` files:
  - **Moscow (`mos`, 17.73M, RU 4.93%):** `30/50/20%` → `45.07/50/4.93%`. Replay evidence: 797,772 jobs move cell; Central Okrug `17.17% → 19.35%`; within 5 km of Kremlin `13.65% → 15.40%`; within 1 km of Moscow City `34,613 → 39,343`; busiest cell `9,007 → 12,831` ([T-791-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-791-plan.md#L51-L80)). Modest against the cited 40% Central Okrug study (no verified current Mosstat table).
  - **Johannesburg (`joh`, 11.49M, ZA 11.66%):** `30/50/20%` → `38.34/50/11.66%` (8.34% allocation weight = 245,471 of 2,943,303 shipped jobs shifts from population to non-residential buildings, [joh.json](file:///C:/Users/anita/projects/maps/trainworld/data/packs/joh.json#L302)). **No spatial evidence:** its signal cache is absent locally, so no replay or published workplace check was run; the world orchestrator must check `joh` on rebuild before shipping.
  - **Unverified planned rows:** **Kinshasa (`kin`, 13.46M, CD)** and **Luanda (`lua`, 12.17M, AO)** lack local packs and cached ILO figures (almost certainly > 20% vulnerable employment, but unverified locally).
  - **All other 33 megacities ≥ 10M are unchanged:** `lsn` (US), `mex` (MX), `rio` (BR) have `jobs` hooks; `tai` (TW) has null World Bank data ([worldbank_TW_SL.EMP.VULN.ZS.json](file:///C:/Users/anita/projects/maps/trainworld/data/raw/tier0/worldbank_TW_SL.EMP.VULN.ZS.json#L1)); all others exceed 20% (`AR` 22.27%, `MY` 21.89%, `TR` 23.91%, `EG` 23.94%, `IQ` 27.14%, `CN` 33.40%, `IR` 39.52%, `CO` 42.96%, `PE` 47.51%, plus IN/ID/BD/PH/PK/TH/VN); hand-built megacities (`seo`, `lon`, `nyc`, `tyo`, etc.) are not planned rows.
- **Same data run as T-1258 and T-315 without touching the same functions?** **Yes.**
  - **Zero code/function overlap:** T-791 touches [plan_config.py](file:///C:/Users/anita/projects/maps/trainworld/pipeline/plan_config.py) (`job_blend`, `global_config`, `with_country_keys`); T-1258 touches `pipeline/enrich_medical.py` (`size_hospitals`, `main`, `medical_draw`, [T-1258-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-1258-plan.md#L114)); T-315 touches `pipeline/enrich_universities.py`, `pipeline/usa.py`, and `pipeline/tier0.py#education_osm` ([T-315-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-315-plan.md#L139-L141)).
  - **Disjoint packs and orthogonal stages:** T-791 affects `mos` (Russia, held) and `joh`; T-1258 affects sparse-hospital packs (mostly rural CN); T-315 affects planned US zones. Land all three before starting the run ([world-run.md](file:///C:/Users/anita/projects/maps/trainworld/docs/world-run.md#L114)); only docs (`country-data.md`, `demand-rules.md`, `adding-a-city-by-hand.md`) touch different sections of the same files.

CHECK: PASS WITH FIXES
