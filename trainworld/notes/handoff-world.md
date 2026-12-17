# Orchestrator handoff, trainworld world data

Orchestrator: session 7efad927-1bca-4472-b5d0-66adcde48838, name world data orch 14, account 1, since 2026-12-16 14:38
Updated: 2026-12-16 22:55

State only; rules in docs/orchestrator-world.md. Live: `handoff.py status`, `rebuildq.py status`.

## Next (12-16 22:55, times local)

- **China (T-6709, notes/T-6709-plan.md):** job 5 shipped all 716 rows; fit settle (1,542 s), freeze 20261216-224509
  and sync c6160a349 done (434 zones moved over 20% since the 12-14 beta: data/frozen/20261216-224509/moved.md). Only
  the drive table step hit its 60 min limit at tile 689/881 (searches cached), so the job ended failed. Rerun by hand
  22:50 as artifacts/trainworld/scratch/orchestrator/cn-drives-1216.cmd (drives, @corridors, freeze, run_commit sync;
  pid 22484; log cn-drives-1216.log beside it). When it ends clean: `rebuildq.py drop t6709-cn-solve` (rows shipped);
  plan section 4's checks; the three fit numbers to her against the with-cut game (`fit_board.py measure CN` first if
  not on the board); as expected ships with `fit_board.py yes CN`; T-4044 closes when China ships.
- **Long trips by purpose:** T-6753 landed 22:50 (d0babacc4, notes/T-6753.md). T-6754 (go or no-go report) running
  as Opus builder `t6754` since 22:55 (brief artifacts/trainworld/scratch/orchestrator/brief-t6754.md, check
  notes/T-6754-check.md): her fourth shape (fixed 300-700 km log smoothstep, two slopes) then the six tests and
  Carbon's adds, for three and four purposes. Then a Neon review, land, summary to her; her call: stage 2 or not.
- **T-6732** (smooth curve; levels US 0.910/2.001, JP 0.802/1.833, Europe 1.149/3.899, the rest incl. Brazil (her
  17:45) and China 0.856/1.917; pull dropped; resort factor far-only): tree t6732 built and green (r-cc00df2d), off
  the board, parked. Agreed with trainworld orch 14: after China's job 5, run its 2.3 h market-only pass from t6732's
  code as a world queue job. First a read-only helper checks master's code reads the pass output (dropped fields such
  as the pull fields in market-rows.json); if not, code and data land in one finish. After the pass: the plan's
  after-check, then message the trainworld orchestrator, who lands code and WASM at once. Tell her with it: France's
  300 km+ floor 0.0073 (published bands) against 0.00805 (EMP microdata), so Europe's kT may be ~10% low.
- **T-6741** (demand explorer): brief artifacts/trainworld/scratch/orchestrator/brief-t6741.md (stage 1, Astra);
  launch refused while t6732 holds longtrip_fit.py, so launch when T-6732 lands. At its landing: copy serve.py by
  hand, `serve.py add twdemand`, restart 8800, screenshot.
- **Also open:** T-6730 (trips abroad per border; research/trips-abroad-by-border.md); T-6716 (rerun `longtrip_fit.py
  --check` once China's market files are back; pair_counts.py into PIPELINE_READS after a review of the rule); T-6740
  (her "leave as is for now").
- **Commute reach (T-6293):** no-cut solve done for the 31 European countries in borders.json `commute_reach_km`,
  Japan, Indonesia 5 km, Bolivia 10, Mexico 5 (12-16). After China: Brazil 5 (settled slowly), Korea 5
  (notes/T-6293-asia.md), the US (California's 17 packs at 7 km first, notes/T-6293-us.md), the Philippines 5; then
  the rest of East and Southeast Asia (~70 machine hours left, notes/T-5548-remaining-estimate.md).
- **Queue:** the rest held, folding into each country's no-cut rebuild (India's scales its 2011 census to state
  projections, her 12-16). Jobs under closed tasks (t1933-us, t4065-pull, t4366-*, t4722-*, t4876-*): fold or drop.
  Failed: t3747-br; t4876-ahw-ir (names 84 zones after the conversion: check before any `again`).
- **Uncommitted on purpose:** `pipeline/world_plan.json` and the files runs write in `app/src/game/`.
- **Disk:** 45 GB at 16:20 (floor 40). Finished scratch copies t6360/root_de12 (6.3 GB) and t6329 (31.5 GB) could go,
  with her yes.
- **With the main orchestrator:** T-6694 is theirs; T-6700 done but `tasks.py done` refuses it (r-4730fe43): ask how
  it closes.
- **Standbys:** B local_4749b0b7, A local_0f8fc555 (17:40).

## From trainworld

Hand-overs from the trainworld orchestrator; delete a line once acted on.
- 12-15 01:05 (orchestrator 0), T-5059's 5 calls (Greater Cairo's new cities, Al-Kharga, Lesosibirsk, Trairao; ask
  a-2026-12-15-3), her words: "zone pieces: i dont particularly care about these places. we should do them on next
  rebuild of these regions." Fold each call into that region's next rebuild.
- 12-12 10:10 (orchestrator 9), players' place requests, her "yeah we can add these as build queue, none that high
  prio": Scranton and Wilkes-Barre (1797019689), Palau and Micronesia (1797045625), Sakhalin north of Poronaysk
  (1796725019), Chicago's real network in sandbox (1796695391).
- 12-12 09:40 (orchestrator 9), data bugs (artifacts/trainworld/scratch/orchestrator/feedback-sort-2026-12-12.md 11-13):
  Shanghai and Nanjing real networks differ (1796716289, 1796717491); Macau's land mostly in Zhuhai's zone (1796956127,
  China's after-check); North Korea's Chagang shows as Jeogang-do (Discord 1581283195847049350).
