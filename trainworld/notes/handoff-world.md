# Orchestrator handoff, trainworld world data

Orchestrator: session 5e75257c-1431-44de-ba8b-6a355215e76e, name world data orch 22, account 1, since 2026-12-23 22:58
Updated: 2026-12-24 14:25

State only; rules in docs/orchestrator-world.md. Live: `handoff.py status`, `rebuildq.py status`. Main orchestrator since 12-23 23:00:
trainworld orchestrator 23, local_7383e4a0-b929-48f1-96f4-aa8e50ac11a7 (it sends a line when r051 is merged back; T-5548's solves then go first, and T-7505's memory run after them: tell it when they finish or stop).
Its landings come first: it writes "pause for T-x", then "landed". World data takes 4 cores while Anita is up, 6 when she's in bed or
5+ stay free; tonight ask it before going over 4. Successor: run `reports.py register <your session id>` at takeover, else builders'
reports aren't recorded (a missed one: `reports.py sweep --session <id> --since <UTC time>`).

## Next

0. **0.5.1 is live since 12-23 22:50** on freeze 20261223-183010 (kept). Tomorrow is mostly her bug reports and likely a hotfix from that
   freeze, so keep it. 142834 (kept) can lose its mark once the hotfix is out.
1. **T-5548, no commuter cut, is finished** (12-24, Hong Kong and Singapore last; newest freeze 20261224-142150). By her word the 27 other one-zone countries,
   Puerto Rico and the few small ones keep the old curve until a rebuild for another reason (no-cut-plan.md).
   For any later solve: tell the main orchestrator when it starts and ends (it ends in a freeze and a sync of game json). A stopped runner starts again through
   start_hidden.ps1 (scratch/orchestrator/rebuildq-run.cmd). At the end: scratch/t5548-next/show_fit.py <CC>, moves.py, accept under docs/orchestrator-world.md
   "Before a region's run" (`fit_board.py yes <CC>`). Requeue a stopped job only after `rebuildq.py pause`.
   Still to question: the half share for farm and family workers (borders.json `vulnerable_at_home`). T-7709: delete the old curve code.
   **New countries, T-3764** (her 12-24: "maybe we could do mauritania/senegal/mali, that area? + libya"): planned, 73 rows, 75.7M: Libya, Senegal, Gambia, Cape Verde,
   Guinea-Bissau, Mauritania, Mali and Guinea (mine); plan in notes/T-3764-sahel.md. **Blocked: GHSL tile server down until 4 Jan 2027**, six tiles missing (listed in the plan); build all in one go after it.
   Realms (what players see as regions), drawn by her 12-24 ("for regions maybe we coudl do this?"), as I read it: Mauritania; Senegal, Gambia and Cape Verde;
   Guinea-Bissau, Guinea, Sierra Leone and Liberia; Ivory Coast; Mali and Burkina Faso; Ghana, Togo and Benin; Niger; Nigeria as it is. Libya alone (mine).
   **Nepal and Bhutan, T-7721, go first** (every tile is on disk): plan and decisions in notes/T-3764-himalaya.md. Borders, farm share and realm are set in the main
   checkout. Code, live rows, edits and names are in; Bhutan built (drive factor relaxed: hills). All 18 Nepal zones built, six relaxed for hill roads (kah bfc ith pcu csa tyg); t7721-np-gate rechecks tyg. Then the
   solve (T-7634 below). Sri Lanka joins with Africa. T-7722: Indian zones give the land back. T-7723: hill driving.
2. **Swiss check for T-7693, done**: both rules stay. Cross-line outings by rail 9% (0.4: 20%) against about 8% real (est., 5-12%); reach 10 fits (9-14).
   notes/T-7693-swiss-check.md. Nothing to change unless she wants cars dearer anyway.
3. **T-6730, trips abroad: not final, nothing scheduled, don't raise it** (her 12-23 23:05: "none of the new long trips stuff is finalized, we aren't looking at that yet. just go ahead with resolving with no cut when u can"). Plan notes/T-6730-plan.md, state notes/T-6730-state.md. **A1 (T-7577) and A2
   (T-7609) are built**; neither changes a trip. Real total: 16.0M a day against 19.4M today (she approved 15.89M x 1.2; the rest is small
   places' trips from afar). The "Before and after" tab: http://localhost:8800/twtrips/. India to China and Bangladesh come out at 10 x real,
   the settled lift. **C (mine, 95 min + a 2.5-3 h data run) and F, the switch, wait for T-7600**: her 12-23 18:12, domestic fit first, then the
   abroad fit on it, one update. B, D, E, F are the main orchestrator's; G is mine. For C: count trips place to place from the rows (it fixes
   Macau, 463k people in the field against 671k), and `normalisers` reads shared coarse cells whole while `trip_terms` splits them.
   A worker runs `border_fit.py --dry` only; you run `border_fit.py`, then `gtmdview_plan.py` (never before it; it ends with exit 1 on purpose about
   plan-places.json, whose rows moved). Two acks due to her before F: the second normaliser, income in the lift. Files in scratch/t6730-plan made
   with the UN Tourism file (r7_similar_all.csv, r7_region.json, target_now in r7_similar_gtmd.csv) go nowhere public. My task ids: T-7609 to T-7615.
4. **T-7600, domestic long trips: not settled, nothing scheduled.** She stopped the plan 12-23 ("this plan does not feel settled to me ta all");
   notes/T-7600-plan.md is a draft, paused for the night. Don't raise it; wait for her own words that the design is settled. Until then
   0.5.1's interim far levels hold (longhaul.json: CN IN ID PK BD EG PH 1.3, JP 1.2); the border fit has its own pinned four. Rows for every zone: 7-8 min on 2 cores.
5. **Planning sessions**, both top level since 12-23, Fable, talk to her directly, reports not relayed (hers): Trips abroad
   `local_b36dd195-1aad-4e10-be88-3d83bdd9cd66` (owns notes/T-6730*.md, T-7559.md), Domestic long trips
   `local_205b106f-1bed-4626-8edd-935904da69f8` (owns notes/T-7600*.md); it hands off to a new session on her word. Say "domestic", not "at home", to her.
6. **Networks**: never run `realnet.py ship` for nyc hon tor ber mos osa mad sai fuk before T-7569.
7. **Open world tasks**. T-3838 (which landmass a zone is on; builder t3838 since 23:20, then its queue job for 13 zones before t5548-rest if it lands in time: plan's run section). T-6814's rest went to the main orchestrator (sim/). Ready: T-7178 (after the T-5548 solves), T-7217 (outlier check), T-4020 (measure
   four airports). T-6846: tree t6846 is kept for its builder.
- **Changelog** (hers, 12-22: "please dont put stuff in changelog without thinking about it"): is the item missing from the published version? c991 is hidden.
- notes/zone-fixes-by-country.md before any country's run. A second zone needing Moose Jaw's `gate_relax` on school_rate goes to her.
- **Kept for good**: gdrive:trainworld-backup/keep/world-before-2026-12-09.tar.gz (3.6 GB). **Undo copies** in data/work: pre-T7495; pre-T6995 (2.1 GB) was
  due to go after 0.5.1, but its retired/ holds 147 files of retired Canadian zones: check they are in a kept freeze first.
- **Open with her**: flagship-park pull (an ack); the retry limit for review-fix relaunches. **Uncommitted on purpose:** pipeline/world_plan.json, files runs write in app/src/game/. Stale: notes/T-2106/plan_edit_IDN_*.waves.json.
- T-3838 is closed (seen on 8800 12-24). pre-T6995/pre (1 GB) may go; keep its retired/ (in no freeze).
- T-7660 is landed (c716f976b): a failed outlines, realms, aliases or place index step ends the run not done; rerun it, then freeze again.
- T-7627's --air job goes on a night of its own, and its heal_market part lands after that job (before it, the next solve would heal 1,342 zones).
- Falling income after 0.5.1 (Baltin: Lausanne, Geneva, nearby France; another player in Spain): measured, notes/T-7634.md. The data explains about a tenth fewer riders, not 25%; intercity trips being off would fit. Sent to the main orchestrator; Anita has the two questions for Baltin. No reply to players from us.
- T-5907 and T-7657 are landed and zone_outlines.py ran clean, 12-24 08:35: newest freeze 20261224-083458, publishable. A production build needs `shapes` in outlines.json; 0.5.1's freeze 20261223-183010 and older undo copies lack it. `--split` is gone; T-6502-plan.md line 160 needs a full run.
- T-7634: Finland 10 -> 18, Russia 8 -> 10, asked of her 12-24 03:25; not in t5548-survey, she hadn't answered: if yes, a job of their own, then T-7627's.
- T-7627: 1,342 zones' direct flights name redrawn places. The `--air` job touches nearly every country and the queue then measures each on the fit board (US 17 min, Brazil 13): a night of its own, with more cores.
- registry.json's `legacyFrame` has no reader left (T-7289): drop it with the next registry change. indonesia.ps1 and brazil.ps1 end a failed build with exit 4, which the queue reads as "stopped"; backup.py leaves out .places.json. A job resumed after a sim landing gets its solve stage dropped first.

## From trainworld

- 12-21 03:05 (2): new player reports for you, one player each, not urgent: Shijiazhuang airport is placed far off (g364); Shenyang tram
  Line 5's colour is wrong in the real network, the player gives #353F8D (g366); trips favour city centres more, Shanghai (g365, a demand
  question); Kinmen has no demand with bus, rail and ferry (in the group "Places with no demand"). Text in notes/board-reports.jsonl.
- 12-18 18:20 (17): every built dist logs a 404 for city pack "nig" at load (artifacts/trainworld/scratch/bmaster/b2/runs). A pack
  listed but not shipped? Yours if it is in the freeze or registry.
  (12-21: Niigata; its files and registry row are there, and the cited runs folder doesn't mention it. Look again on a fresh dist.)
- **Lost districts (12-24, a player's report)**: Mettmann (0.47M, should be in dus) and Erding (0.135M, in mun) are in no region since 0.5: both packs were built from outlines saved 10-17.
  The saved files are in artifacts/trainworld/scratch/t7772/old-caches. Running since 12-24 21:46: t7774-dus (T-7774: rebuild dus,mun, solve DE, freeze). Then tell the main orchestrator the freeze's name (for 0.5.2).
  T-7772, the code half, landed (aa1dd7200). No other region has it: checked against 0.4.7.4's packs and every saved outline.
- **T-7600 is settled (her words 12-24 late, through its session)**: domestic trips, trips abroad (T-6730) and holiday places (T-6846) come out together; order in notes/T-7600-joint.md. T-7787 (landing A, mine)
  is with Helium (tree t7787), land it after t7774-dus. T-7788, T-7789 are the trainworld orchestrator's; T-7790 is held for the switch days. They need the world queue empty for a 3 h data pass: agree the dates around Africa.
- **Nepal, Bhutan, Finland 18 km, Russia 10 km are solved** (freeze 20261224-212851, figures in no-cut-plan.md). Playbook section 8 is done but for: start tiers (`start_difficulty.py --fresh`, after t7774-dus),
  leaderboard tables (`country_table.mjs`, then tell the main orchestrator the server needs a deploy), a look at Kathmandu and Thimphu on 8800. Then close T-7721.
- **Car cost question** (hers, 12-24): answered by hand estimate (share goes as cost ratio cubed: +5-8% on cars everywhere gives back all riders lost since 0.4), then by the Swiss check: not needed.
