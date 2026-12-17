# Orchestrator handoff, trainworld world data

Orchestrator: session b2e01da0-912e-4c28-9b81-41729f22f891, name world data orch 13, account 1, since 2026-12-17 13:48
Updated: 2026-12-17 14:00

State only; rules in docs/orchestrator-world.md. Live: `handoff.py status`, `rebuildq.py status`.

## Next (12-17 13:55, times local)

1. **US (T-6814, P2), running.** Reach 25 km. Job 1 t6814-us-build (9 NE metros + Kauai) on the queue since 11:35,
   ~2.5 h. First try faulted 14:35 after 169 min (download 73, read 86): kuc's gate game hit city-browser.mjs's fixed
   240 s NEW_GAME_MS on a starved machine (14/14 claimed); no data fault, downloads and reads all cached (14 states' caches on disk), 9 metros still planned.
   `again` + runner restarted 14:41 (runner pid 44240); batch 20261217-145608 started 14:56. 15:04 nhv FAILED: an
   Overpass 200 with a non-JSON body crashed overpass.query (no retry). T-6887 (P1) filed, Astra t6887 launched 15:05;
   land it after the run, then queue an nhv-only rebuild (no `after` on the run), then the solve.
   15:19 second fault: kuc's gate game again over 240 s (and mcu), plus 5 rows on the Overpass bug. T-6887 LANDED
   (6fb69bd70). Gate cause (Opus, artifacts/trainworld/scratch/t6814-gate-diag/notes.md): the app's first-visit view
   is hard-coded Manhattan; nyc unregistered = dead space, demand never starts. Not load. T-6888 (P1, app) filed for
   the trainworld orchestrator (message + "From world data" line). Runner stopped; requeue `again` once T-6888 is on master. Main holds ~8 cores until ~16:45. Her yes
   ("yes lets raise the required time"): filed T-6885 (gate's new game 240 -> 600 s, reads TW_READY_MS, no retry after an open
   timeout: her "i'd rather not do 2 waits of 10 minutes") and T-6886 (alert at a gate fault, not at run end); launch
   both (trivial) after the US build, since checks/ and pipeline/ can't land mid-run. The nine metros' packs are unregistered until
   rebuilt: tell trainworld orchestrator 13 when build + solve are done (it holds its US-save checks). When it ends clean: add job 2 (`world_run.py solve T-6814 US`, notes/T-6814-plan.md section 4), run; fit vs
   the with-cut row (trips 3.152, far 0.234, between 4.212); to her only if between outside 1.99-4.64, far < 0.157 or
   trips move > 2%; after-checks per the plan; NYC real save riders check to her before any publish. Then check
   twdemand on 8800 (its map ask failed with KeyError 'wdc' while the build had wdc out of registry.json).
2. **T-6730 per-border factors.** All her answers: notes/T-6730.md (five 12-17 rounds). Settled: rule A (real +
   lambda x room to no-border, lambda fitted to keep 25.7M legs abroad a day), land targets min(GTMD, overnight x
   home ratio) else GTMD x 0.86, bridges/tunnels are land borders (5 links), closed = 10% of open (North Korea closed
   with China and Russia), land jumps kept, city pairs checks only (notes/T-6730-citypairs.md; Copenhagen-Stockholm a
   known gap: no distance-dependent factor), visitors from OSM hotels. Landings:
   - **L1 T-6845, built, waits to land** (pipeline code can't land during the US run). Then:
     `git -C .tw-trees/t6845 checkout -- trainworld/app/src/game/`, then `node trainworld/checks/agent-tree.mjs
     finish t6845 "<sentence>" --task T-6845 --outcome "<...>" --change feature` (her 12-17 yes to a-47 "yes please
     allow it": the border_fit.py --dry allowlist line is back in the tree). Tell her in one line it went in.
   - **L2 T-6846 visitors**: code ready in tree t6846. OSM sweep running there (I run pipeline scripts in trees:
     adding them to the worker allowlist was refused to me). Script: scratchpad-free form is
     `TW_SCANS=1 OSMIUM_PATH=artifacts/trainworld/scratch/t6846/pyosmium venv/Scripts/python.exe -I
     trainworld/pipeline/attractions_osm.py run --jobs 6 [--reverse]` from the tree, with `cores.py claim 1
     <name> --pool world`; log artifacts/trainworld/scratch/t6846/osm_sweep.log (21/403 at 33 min, download-bound;
     a killed run leaves data/work/t2667/dl/*.lock to delete). When the US build frees cores, add a --reverse run.
     After the sweep: `OMP_NUM_THREADS=1 venv/Scripts/python.exe -I trainworld/pipeline/market_visitors.py --dry`
     from the tree (1 core, 20-30 min) into scratch/t6846/visitors-dry.log, then a builder (fresh, brief: notes/
     T-6846.md) fills the hand list; I run the writing command. Before finish: checkout app/src/game/ in the tree;
     copy the tree's data/work/osm_hotels to the main tree. After L2: rerun border_fit.py (hotels lower tiny-place
     factors), and change gtmdview_plan.py places_json as t6846's report says.
   - **L3 = T-6730**, the game switch (sim/, app/; trainworld orchestrator lands); includes the sandbox stepper above 1
     (her yes). **L4 T-6847** explorer catchments, any slot.
3. **Demand docs (T-6852, her "as few as makes sense"):** plan + Neon check pass, notes/T-6852-plan.md: 11 files to
   2 (demand-rules.md, a table like track's; demand-engine.md). L1 = T-6852 engine doc (Neon, 60 min); L2 T-6870
   (Opus, 90); L3 T-6871 after L2; L4 T-6872 after L3 and T-6730; L5 T-6857 row/word gate (Astra) after T-6870.
   Start T-6852 and T-6870 next (brief.py; the plan has a Production files block per landing). 11 conflicts: keep
   the code's reading.
4. **Syria, Lebanon, Jordan (T-6853, her "after we finish with the US build stuff"):** plan committed
   (notes/T-6853-plan.md); Neon plan check passed with two small fixes, folded into the plan's top. Her asks a-48 (Jordan-Palestine
   0.01 or 0.05) and a-49 (Syria pre-war pattern, north-east and Turkish-backed north as ordinary Syria). Before the
   solve: T-6845's long-trip table has rows for the three; Damascus/Aleppo airport figures. Runs after the US solve.
5. **Explorer:** T-6812 and T-6841 landed and checked. twtrips hover totals print every digit: round (k/M) next time
   twtrips is touched. Then T-6813 (status warning), T-6741 stage 3 (dials). Thinking stage, start nothing: T-6818
   (far trips from flights), T-6778 (purposes).
6. **Plan ahead:** after Syria/Lebanon/Jordan, the rest of East and Southeast Asia (Brazil 5 also pending).
- **Open asks of hers (world):** a-22 (ack T-6730), a-48, a-49 (T-6853). a-47 answered yes 12-17.
- **t6846 OSM sweep** runs as a background shell in done: world data orch 11's session (kept open until it ends).
  Trees t6845 and t6846 kept, released from the board 14:05 (their agents are finished; the trees wait to land).
- **Commute reach (T-6293):** done for Europe's 31, Japan, Indonesia 5, Bolivia 10, Mexico 5, China 8, Korea 5, the
  Philippines 5, US 25 (solving). Left: Brazil, the rest of East and Southeast Asia, then the world.
- **Queue:** the rest held, folding into each country's no-cut rebuild (India's scales its 2011 census to state
  projections, her 12-16). Jobs under closed tasks (t1933-us, t4065-pull, t4366-*, t4722-*, t4876-*): fold or drop.
  Failed: t3747-br; t4876-ahw-ir (names 84 zones after the conversion: check before any `again`).
- **Uncommitted on purpose:** `pipeline/world_plan.json`, files runs write in `app/src/game/`. Tree t6732 kept.
- **Disk:** 55 GB (floor 40).
- **Ask the main orchestrator** how T-6700 closes (`tasks.py done` refuses it, r-4730fe43).
- **Standbys:** A local_604b38ef; B local_c337b49b (started 12:00). Using one: replace it on her next turn.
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
