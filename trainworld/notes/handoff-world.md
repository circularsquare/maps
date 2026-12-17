# Orchestrator handoff, trainworld world data

Orchestrator: session f5ffcd7b-743c-4b71-a045-4c228548ea6f, name world data orch 11, account 1, since 2026-12-17 11:52
Updated: 2026-12-17 11:52

State only; rules in docs/orchestrator-world.md. Live: `handoff.py status`, `rebuildq.py status`.

## Next (12-17 11:55, times local)

1. **US (T-6814, P2), running.** Reach 25 km (her pick near the CA sweep's 26; notes/T-6293-us.md Stage 2). Job 1
   t6814-us-build (9 NE metros + Kauai) on the queue since 11:35, runner pid 44620, ~2.5 h. When it ends clean: add
   job 2 (`world_run.py solve T-6814 US`, notes/T-6814-plan.md section 4), run; then fit vs the with-cut row (trips
   3.152, far 0.234, between 4.212); to her if between outside 1.99-4.64, far < 0.157 or trips move > 2%; after-checks
   per the plan; NYC real save moves most (riders check to her before any publish).
2. **T-6730 (per-border factors), plan + preview landed** (notes/T-6730-plan.md, check notes/T-6730-check.md PASS
   WITH FIXES, preview on twtrips tabs Before and after / Airports / Visitors). Her answers are all in notes/T-6730.md
   (three 12-17 sections): level 2.7x OK; trips/day beside the factor in Country view; one visitors rule for Hakone and
   Hurghada (domestic/abroad share per place, visitors at hotels); Africa floor in the fit, lifting open-on-paper
   borders; closed borders median x 0.01; hand guesses for important missing pairs (Egypt-Libya, Iran-Afghanistan);
   Dubrovnik via a general rule (an airport's own zone always takes a share). Visitors signal: OSM hotel and guest-house
   counts (her 12-17). Plan rewritten and Neon-checked (fixes folded, 73815e605), split by landing: L1 T-6845
   border factors, Opus builder t6845 started 12:18; L2 T-6846 OSM visitors, Opus builder t6846 started 12:19 (told
   not to touch tools/gtmdview_plan.py, which t6845 holds: after T-6845 lands, have places_json changed as t6846's
   report says); L3 = T-6730 itself, the switch (sim/ and app/, trainworld orchestrator lands), after both; L4
   T-6847 explorer catchments, any slot. Serbia/Poland and "why after isn't real" told to her 12:15. Ack a-22 open.
   12:30 her third round (notes/T-6730.md): maybe additive instead of x2.74, border jumps, land borders' 0.16.
   Design round done (notes/T-6730-level.md). Her 12:50 picks: rule A, land targets overnight x home ratio (GTMD
   x 0.86 without), keep land jumps, floor goes. Fresh Opus builder on tree t6845 (run t6845-20261217-125142)
   built them plus her 13:00 calls (closed = 10% of open, North Korea closed with China and Russia, bridges and
   tunnels as land borders: 5 fixed links, Egypt-Libya guess dropped); fit run 3 and gtmdview_plan.py done in its
   tree 13:25 (lambda 0.018, world 25.70M). Landing waits for t6814-us-build to end (pipeline code can't land during
   a run): then `git -C .tw-trees/t6845 checkout -- trainworld/app/src/game/` and `agent-tree.mjs finish t6845 "..."
   --left T-6845 "Workers may run border_fit.py --dry once Anita says yes"` (no --task; that permission is asked in
   chat, not filed). City pairs: checks only, read loosely (her 12-17), notes/T-6730-citypairs.md. Workers can't run border_fit.py / attractions_osm.py / market_visitors.py (adding them to
   PIPELINE_READS was refused to me): I run those myself in the tree. pyosmium in scratch/t6846/pyosmium
   (OSMIUM_PATH). OSM sweep running in tree t6846 (TW_SCANS=1, --jobs 6, 1 world core; log
   artifacts/trainworld/scratch/t6846/osm_sweep.log; 21 of 403 after 33 min, download-bound): when the US build
   frees cores, add a second run with --reverse (scratchpad osm_sweep.ps1 -Reverse -Name t6846-osm2, or the same
   by hand). After it: run `OMP_NUM_THREADS=1 venv/Scripts/python.exe -I trainworld/pipeline/market_visitors.py --dry`
   from the tree, 1 world core, into scratch/t6846/visitors-dry.log (20-30 min), then resume t6846's builder
   (a2fe99ebd1441e9ee, or fresh) with that log for the hand list. Its tree also has stray market-rows.json /
   registry.json changes: `git -C tree checkout -- trainworld/app/src/game/` before finish. Hotels land in the
   tree's data/work/osm_hotels: copy to the main tree before removing t6846.
3. **Explorer and twtrips:** T-6812 landed 12:05 (dd2de170e). twdemand's map ask fails (KeyError 'wdc', helper.py
   prepare) while the US build has wdc out of registry.json; check it on 8800 once t6814-us-build ends. T-6841
   landed 12:25 (8081744bf), checked on 8800: totals print 7 digits ("about 1,045,369"); round them (k/M) next time
   twtrips is touched.
   Then T-6813 (status warning), T-6741 stage 3 (dials).
4. **Done 12-17:** China (T-6709), Korea (T-6793), the Philippines (T-6809, T-6056), T-6802 (freeze refresh step),
   T-6716 (check 1,630 pairs 1.000). Thinking stage, start nothing: T-6818 (far trips from flights), T-6778 (purposes).
4b. **Demand docs (T-6852, P2, her 12-17 "as few as makes sense"):** plan notes/T-6852-plan.md, 11 files to 2
   (demand-rules.md with a table like track's, demand-engine.md), five landings (~375 min): engine doc (Neon),
   Part A + who travels + calendar (Opus), mode + capacity (Opus), between cities after T-6730 L3 (Opus), a row/word
   gate in checks/track-rules.mjs (Astra). Neon plan check running (notes/T-6852-check.md); then file landings 2-5
   as tasks and start 1 and 2. 11 conflicts found; keep the code's reading (car $2.10 + $0.1365/km, fare power 0.5,
   cross-zone commutes on the ratio curve).
4c. **Syria, Lebanon, Jordan (T-6853, P2, her 12-17 "after we finish with the US build stuff"):** the hole in Asia.
   Opus planner started 13:45 (notes/T-6853-plan.md); then Neon check, run after the US solve.
5. **Plan ahead** (her 12-17 rule, orchestrator-world.md): next country plan after the US is the rest of East and
   Southeast Asia (Brazil 5 also pending); start it when a slot frees.
- **Commute reach (T-6293):** done for Europe's 31, Japan, Indonesia 5, Bolivia 10, Mexico 5, China 8, Korea 5, the
  Philippines 5, US 25 (set, solving). Left: Brazil, the rest of East and Southeast Asia, then the world.- **Queue:** the rest held, folding into each country's no-cut rebuild (India's scales its 2011 census to state
  projections, her 12-16). Jobs under closed tasks (t1933-us, t4065-pull, t4366-*, t4722-*, t4876-*): fold or drop.
  Failed: t3747-br; t4876-ahw-ir (names 84 zones after the conversion: check before any `again`).
- **Uncommitted on purpose:** `pipeline/world_plan.json`, files runs write in `app/src/game/`. Tree t6732 kept (item 3).
- **Disk:** 55 GB (floor 40). The t6360/root_de12 and t6329 scratch copies are deleted (her yes 00:50); they were
  hard links to data/packs, so they freed nothing.
- **Ask the main orchestrator** how T-6700 closes (`tasks.py done` refuses it, r-4730fe43).
- **Standbys** (this app's list_sessions): A local_604b38ef (12-11); B was used at the 11:52 takeover, its replacement
  starts on her next turn (`next_orchestrator.py trainworld --role world --standby`). The 12-16 ones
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
