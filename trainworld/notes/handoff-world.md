# Orchestrator handoff, trainworld world data

Orchestrator: session f756d906-2e70-49a3-812c-c7626f214d98, name world data orch 23, account 1, since 2026-12-16 23:19
Updated: 2026-12-17 08:30

State only; rules in docs/orchestrator-world.md. Live: `handoff.py status`, `rebuildq.py status`.

## Next (12-17 08:30, times local)

1. **Korea done** (T-6793 archived): 24 of 24 rows shipped at 5 km no cut; the run's own freeze hit the 30-min step
   limit re-measuring ~40 stale fit rows (T-6802 filed, P2), so frozen by hand 20261217-075509 (28 min), synced
   e18cb4a45. Fit vs with-cut: trips 1.877 to 1.862, far 0.301 to 0.199, between 3.236 to 1.891 (-42%, plan said
   20-30%; census 1.48). After-checks clean: notes/T-6793-afterchecks.md. Told her.
2. **China done 00:14** (T-6709): after-checks notes/T-6709-afterchecks.md; for T-5549 Hong Kong commuters 1.50x
   published, for T-3270 Pudong's staff 0.45 of its figure.
3. **T-6754** landed 01:12. Purposes (T-6778) are in her thinking stage ("needs a lot more thought"); start nothing.
4. **T-6732** landed 043767897 (game json 0ca1d8dd6). All after-checks pass. Told her France's 300 km+ floor
   0.0073 against 0.00805 in the EMP microdata (Europe's far may be ~10% low).
5. **T-6741** stage 1 landed (398ab5903, twdemand on 8800, OpenFreeMap basemap cf89bdf7c). Next: stages 2-3.
   Her 12-17 fixes split out as **T-6803** (100+ trips, stubs at the partner like the game's, pair figure on hover,
   hide floors the model is 5x+ above): Sonnet builder t6803 running (run claude/builders/t6803-20261217-084637).
   At landing, screenshot it on 8800 myself. She accepted Korea's between 1.89 ("fine").
   After any freeze made with --root elsewhere, `git restore` the game files in the main tree.
6. **T-6802** done in tree t6802 (report r-35c63c1f): `fit_board.py refresh` step before the freeze, trip_bands
   threaded (CN 329 s vs ~20 min). It touches sim/, so handed to trainworld orchestrator 4 to land (12-17 08:40). Neon
   FIX (2 findings) fixed by the builder 08:45 (r-f88ffbde); sent to orchestrators 4 and 8 to land. HOLD:
   no world run that reads fit.json until it messages that T-6802 is in.
   Follow-up if wanted: rebuildq finish_data passes no OMP_NUM_THREADS. **Next to start:** the next no-cut country by her order (the Philippines 5, then the US
   with California at 7 km first).
- **Also open:** T-6730 (trips abroad per border; research/trips-abroad-by-border.md); T-6716 (rerun `longtrip_fit.py
  --check` now China is back; pair_counts.py into PIPELINE_READS after a rule review); T-6740 on hold (hers).
- **Commute reach (T-6293):** no-cut solve done for the 31 European countries in borders.json `commute_reach_km`,
  Japan, Indonesia 5 km, Bolivia 10, Mexico 5 (12-16). China 8, Korea 5 (12-17). Next: Brazil 5 (settled slowly), the US (California's 17 packs at 7 km first, notes/T-6293-us.md), the Philippines 5; then
  the rest of East and Southeast Asia (~70 machine hours left, notes/T-5548-remaining-estimate.md).
- **Queue:** the rest held, folding into each country's no-cut rebuild (India's scales its 2011 census to state
  projections, her 12-16). Jobs under closed tasks (t1933-us, t4065-pull, t4366-*, t4722-*, t4876-*): fold or drop.
  Failed: t3747-br; t4876-ahw-ir (names 84 zones after the conversion: check before any `again`).
- **Uncommitted on purpose:** `pipeline/world_plan.json`, files runs write in `app/src/game/`. Tree t6732 kept (item 3).
- **Disk:** 55 GB (floor 40). The t6360/root_de12 and t6329 scratch copies are deleted (her yes 00:50); they were
  hard links to data/packs, so they freed nothing.
- **Ask the main orchestrator** how T-6700 closes (`tasks.py done` refuses it, r-4730fe43).
- **Standbys** (this app's list_sessions): A local_604b38ef (12-11), B local_3a502f25 (started 23:24). The 12-16 ones
  (local_4749b0b7, local_0f8fc555) are on the other account's app, not listed here.
- **Trees not mine, no agent:** t5900, t6366, t6305, t6431, t6438 are track work (trainworld orchestrator's).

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
