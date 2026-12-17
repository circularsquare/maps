# Orchestrator handoff, trainworld world data

Orchestrator: session f756d906-2e70-49a3-812c-c7626f214d98, name world data orch 23, account 1, since 2026-12-16 23:19
Updated: 2026-12-16 23:25 (took over cold; world data orch 14 wound down before the account swap, not reachable)

State only; rules in docs/orchestrator-world.md. Live: `handoff.py status`, `rebuildq.py status`.

## Next (12-16 23:08, times local)

1. **China done 00:14:** measure trips 2.666, far 0.196, between 6.66 against with-cut 2.675, 0.211, 6.61 (far 7%
   down, the plan guessed a little up; small, within 40% of the range's 0.22 end, so shipped); `fit_board.py yes CN`
   (freeze 20261217-001401); T-6709 and T-4044 archived. Old notes, for reference:
   **China (T-6709, notes/T-6709-plan.md): shipped, after-checks owed.** Job 5 shipped all 716 rows; fit settle,
   freeze and sync done. Its drive table (timed out at 689/881 tiles) finished by hand 23:05 (cn-drives-1216.cmd and
   .log in artifacts/trainworld/scratch/orchestrator/: drives, corridors, freeze 20261216-225447 all exit 0; nothing
   new to sync); queue job dropped. 434 zones moved over 20% since the 12-14 beta (data/frozen/20261216-225447/moved.md).
   Running (23:21): `fit_board.py measure CN --label "No cut, 12-16"` (cmd pid 10936, python 8752, claim
   world-cn-measure 4 cores; cn-measure-1216.cmd/.log in scratch/orchestrator/), ~2 h; compare against the with-cut
   12-15 measure (trips 1.0, far 0.96, between 1.0 relative); as expected ships with `fit_board.py yes CN`, a surprise
   goes to her; T-4044 closes when China ships. After-checks done (notes/T-6709-afterchecks.md): provinces all within
   0.5% of china_totals.csv, split zones clean, Macau fixed (0.08 km2 in Zhuhai), zone origins 2 rows at 25.2 km
   (rounding, ignored). For T-5549: Hong Kong commuters 1.50x published (gravity on top of the border slice; reverse
   flow 4x the 2017 survey), Macau 1.07. For T-3270: Pudong's staff 0.45 of its figure (census-jobs pack skips the
   top-up, as Tokyo and Osaka).
2. **T-6754** landed 01:12 (049a3c037), tree removed, archived. Done (00:05): purposes miss about half the tests; three purposes same as four (notes/T-6754.md). Her
   12-17 ~00:15: purposes are for a gamelike model like the everyday trips, "not just for its better fit"; never read
   stage 1 as a gate. Her 00:50: purposes are in the thinking stage, "needs a lot more thought"; base-model changes
   may come with them (trip dropping for places with nowhere to go, like Yakutsk). T-6778 holds it; start nothing. Land read-only tooling with `agent-tree.mjs finish t6754` (sentence
   and outcome in the builder's report) once the first builder's dead run (t6754-20261216-225446, 120 min timeout)
   goes stale at 01:10 (started 22:54:46 + 120 min + 5 stop + 10 grace); finish refuses until then; outcome: "purposes
   miss about half the tests with one world set of numbers; three purposes do the same as four; a report, not a gate". No Neon review: read-only report tooling, result keeps status quo.
- **T-6732** (smooth curve; levels US 0.910/2.001, JP 0.802/1.833, Europe 1.149/3.899, the rest incl. Brazil (her
  17:45) and China 0.856/1.917; pull dropped; resort factor far-only): tree t6732 built and green (r-cc00df2d), off
  the board, parked. Agreed with trainworld orch 14: run its 2.3 h market-only pass (4 cores) from t6732's code as a
  world queue job, startable once the CN measure frees cores. Read check done (notes/T-6732-readcheck.md): master
  reads the new files with no error but wrong numbers, so code and data land in one finish; hold master-code market
  writers (country rebuilds, `market_zones --air`) from the pass until that landing. Tree rebased 23:35 onto 7bc4af6f9
  (its registry was stale: wrong China ids, still fii; now same as main tree's). Neon review: VERDICT land
  (notes/T-6732-review.md). Sonnet builder `t6732` (run t6732-20261216-233419, 23:36) makes two minor fixes and runs
  the full Rust suite, WASM, t1148 parity, gates: all green 00:10 (uncommitted in the tree). Pass done ~01:15,
  exit 0 (her yes 00:30; scratch/orchestrator/t6732-pass.log); no master-code market writers until the landing.
  After-check: Sonnet builder `t6732a` (run t6732a-20261217-021054, 420 min, in this tab; brief
  scratch/orchestrator/brief-t6732-after.md) judges Done when 1-4; builders can't start detached jobs, so the jobs
  run from scratch/t6732/after/all.cmd (cmd pid 45620, claim t6732-after 4 cores, progress all.log, ends "ALL DONE").
  After-check passed 03:xx (17 resort gains = master rows stale from T-4065; t4065-pull dropped). Handed to
  trainworld orchestrator 1 for the joint landing (From world data line + message); then T-6741 launches.
  The measures write the tree's tools/fitboard/fit.json; master's copy has China's (committed 63fda1c6c). At landing
  the rebase meets a conflict there: keep master's file with the tree's US, JP, FR, GB, BR rows put in. Then message the
  trainworld orchestrator for the joint landing (code, WASM and the tree's registry/rows), NYC figure diff beside it. Why by hand: `market_zones --full` writes the shared data/packs through the tree's data link, so 8800 (master code)
  shows wrong long trips until the landing. Run it by hand from the tree, not as a queue job (the queue's freeze reads
  the main tree's game json and would pair old registry and rows with new packs, readcheck). After the pass: the plan's after-check, then message the trainworld orchestrator, who lands code and WASM at once. Tell her with it: France's
  300 km+ floor 0.0073 (published bands) against 0.00805 (EMP microdata), so Europe's kT may be ~10% low.
- **T-6741** (demand explorer): brief artifacts/trainworld/scratch/orchestrator/brief-t6741.md (stage 1, Astra);
  launch refused while t6732 holds longtrip_fit.py, so launch when T-6732 lands. At its landing: copy serve.py by
  hand, `serve.py add twdemand`, restart 8800, screenshot.
- **Also open:** T-6730 (trips abroad per border; research/trips-abroad-by-border.md); T-6716 (rerun `longtrip_fit.py
  --check` now China is back; pair_counts.py into PIPELINE_READS after a rule review); T-6740 on hold (hers).
- **Commute reach (T-6293):** no-cut solve done for the 31 European countries in borders.json `commute_reach_km`,
  Japan, Indonesia 5 km, Bolivia 10, Mexico 5 (12-16). After China: Brazil 5 (settled slowly), Korea 5
  (notes/T-6293-asia.md), the US (California's 17 packs at 7 km first, notes/T-6293-us.md), the Philippines 5; then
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
