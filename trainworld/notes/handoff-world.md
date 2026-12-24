# Orchestrator handoff, trainworld world data

Orchestrator: session fa9f4049-42a4-482f-8746-c84437ceb86a, name world data orch 0, account 1, since 2026-12-21 00:52
Updated: 2026-12-23 22:00

State only; rules in docs/orchestrator-world.md. Live: `handoff.py status`, `rebuildq.py status`. Main orchestrator:
trainworld orchestrator 15 (local_d859d0b8-c1ae-4a91-aa95-832ec00fac37, since the 12-22 15:36 reboot). Its track landings come first: it writes
"pause for T-x", then "landed". World data takes 4 cores while Anita is up, 6 when she's in bed or 5+ stay free.
T-6694 landed 12-21: joint_gravity no longer takes `--no-seamless`, so copy t5548-ve-reach/ve_reach.py for the next reach trial
(t6293 and t6814b's sweeps pass it). No figure should move from it; if one does, tell the main orchestrator.

## Next

0. **0.5.1 is held (main orchestrator, 12-23 19:05)**: a trips bug in the page code, T-7598 (its word later that evening; 183010 stays the release's freeze). Until it says 0.5.1 is out: keep freezes 183010 and 142834, commit nothing that changes registry.json, market-rows.json or demand code, and **don't start the solve queue**, though it offered 4 cores: every run ends by syncing those two files to master.
0b. **T-7577 (trips abroad A1) is being built** since 12-23 21:04: builder run t7577-20261223-210353, tree t7577, Opus. **Built and checked** 12-23 21:50, uncommitted in tree t7577 (report done; notes/T-7577.md there). **Review passed, no findings** (artifacts/trainworld/review/t7577-T-7577-final-20261223215212912829-neon.md). Land it once 0.5.1 is out: `agent-tree.mjs finish t7577 "<sentence>" --task T-7577 --outcome "..." --change tooling`. Then build A2; after A2 the real total likely reads 16.0-16.1M, not 15.89M (Anita told 12-23). For C: `normalisers` reads shared coarse cells whole and `trip_terms` split, so the two differ slightly there (the review's note). The T-6730 session has its two findings: Macau is too small in the field (now in C, by counting from the rows), and the finer-cell reading (total -0.1%, kept). Don't run gtmdview_plan.py between A1 and the next border_fit.py write. Its landing waits until 0.5.1 is out. **T-7600 is not settled** (Anita 12-23: "this plan does not feel settled to me ta all. please stop sending it"): notes/T-7600-plan.md is a draft, T-7601 is un-filed, nothing of it is scheduled. Wait until she says in her own words that the design is settled; don't raise it with her. If it comes: far_rule.py, rows, corridors and freeze are mine to run, and the main orchestrator allows changes to sim intercity/tests.rs and t1148. Say "domestic", not "at home", to her.

1. **T-5548 (no cut, solve-only on today's zones)**: Egypt, Vietnam, Venezuela, Canada and the 18 of 12-21/22 are all accepted (Nigeria by Anita, 12-22 14:55);
   newest publishable freeze: the last in data/frozen. Running again since 12-22 16:59: a fit measure, then 8 countries in 5 jobs (`rebuildq.py status`), reach 5 km.
   Each end: scratch/t5548-next/show_fit.py <CC>, then accept or put back (docs/orchestrator-world.md "Before a region's run"), one country per
   `fit_board.py yes`. After them 30 more countries in 8 jobs are queued
   (reaches in no-cut-plan.md), then Puerto Rico (needs a reach from the census), Trinidad and the lone zones
   (Lagos and 24 others, and 29 one-zone countries), which need the zone built again; Nigeria isn't a priority (hers, 12-22).
   Requeue a stopped job only after `rebuildq.py pause`; start the runner only through start_hidden.ps1 once the old one has ended.
   `world_run.py solve ... --dry` takes over 5 min a country: units2.py shows the groups in seconds.
   **Changelog** (hers, 12-22: "please dont put stuff in changelog without thinking about it"): c991 (long trips) is hidden, as it shipped in 0.5.0.4.
   Before the next release, reword c940 once to cover the countries solved by then. Before any item: is it missing from the published beta?
   **Players on Discord say demand is higher** (12-22): told her 0.5.0.4's long-trip refit (T-6732). She may send a save.
   Done of the 8: Ecuador, Guatemala, Honduras (12-22 18:45). Afghanistan accepted 20:22 (freeze 20261222-202240). Tunisia/Azerbaijan next, after St. Gallen.
   T-7495 (five small countries in their neighbours' zones) is done and archived 12-23: freeze 20261223-025134, search names 11407a026, changelog c1018.
   Queue on since 03:29 on 12-23; Tunisia, Azerbaijan, Cuba and the Dominican Republic accepted by 05:15; Laos passed. **Mongolia is held for Anita** (asked 12-23 06:20,
   board and chat): yes = `fit_board.py yes MN`; no = put it back. pre-T5548 holds only packs from 12-14 to 12-17, so no tool puts one country back: brief a worker if she says no.
   Newest publishable freeze: 20261223-092806 (kept, the 0.5.1 candidate, new drives layout, corridor file remade for it; all up to the Middle East, with Mongolia, New Zealand, the Palestinian territories accepted). Then the rest of the 30 small countries: Belarus, Moldova and the six at a longer reach are in freeze 20261223-131157; the final one for 0.5.1 is 20261223-142834, the same plus nine mended real networks (T-7506; corridor file of 13:13 fits both). Never run `realnet.py ship` for those nine before T-7569. Left: casia, camerica, rest, held to 12-24 09:00; queue paused until the main orchestrator says the release checks are done.
   Builders' reports are recorded only for a registered session: a world successor runs `reports.py register <its session id>` at takeover, else close_check says "no builder report".
   **0.5.1 ships about 12-24, cut from master about 20:00 on 12-23** (trainworld orchestrator): give it the final freeze name by 19:00, with the corridor file remade for it. Fallback 20261223-051216 (kept).
   Anita 12-23 on the drops: "i think these drops are probably mostly fine, none are super extreme". By distance (scratch/t5548-next/bands.py, bands_show.py; Vietnam, Colombia, Ecuador, Peru): 10-20 km -16 to -24%,
   20-100 km -33 to -47%, 100-300 km -7 to -12%, over 300 km unchanged. Vietnam now sits with its neighbours; no Vietnamese commuting data looked for. No comparison with 0.4.7.4's data yet. Far trips abroad: T-6730's notes, 12-23.
   Queue paused 09:55 for the release checks (trainworld orchestrator asked): t5548-by-md finishes, the other three groups wait until it says the cores are free; they are not needed for 0.5.1.
   **T-7600, domestic long trips (her 12-23)**: planning session `local_778f28aa-bde0-44cb-a3df-61a877d41f79` (Fable), started 12-23 16:50; it owns notes/T-7600*.md and talks to her directly, so its reports are not relayed. One core until about 21:00 on 12-23, then it asks me. **It touches T-6730**: the border factor there refers to the country's domestic level, and both may need the same rows rebuild. Before building T-6730 A2 or running C, ask it whether the level's meaning changed and whether the two can share C's run. **Her order (12-23 18:12): "we should do domestic long trips fit and then abroad fit once we are ready to do this, and land it all at once in some future update".** So C (one shared run) and F wait for T-7600; A1 and A2 change no trips and may still be built after 0.5.1.
   **Final freeze for 0.5.1: 20261223-183010** (18:32, publishable, kept; 142834 is the fallback, also kept). It is 142834 plus interim lower far levels at home (her yes 12-23 18:12, 18:21 and 18:23): CN IN ID PK BD EG PH [0.856, 1.3], JP [0.802, 1.2] in longhaul.json. Only registry.json's rule and those countries' rows differ. **It must not move trips abroad**: T-6730 A1 pins the four old levels (default 1.917, US 2.001, JP 1.833, Europe 3.899) as the border fit's own numbers. Rows for every zone take 7-8 min on 2 cores. T-7600's real rule replaces these.
   **T-6730 is high priority (her 12-23), after 0.5.1**: design settled with her 12-23 (multiplier 1.2, long trips abroad 19.34M to 15.89M a day), plan checked, state in notes/T-6730-state.md. Order: A1 (T-7577) and A2 mine, beside the main orchestrator's B, D, E; then C (mine, 2.5-3 h data run, needs A2); F, the switch, the main orchestrator's; G mine. Agreed with the main orchestrator 12-23: A1 may land once 0.5.1 is out; F aims for the release after it if C's run and the after-check are good; it files B, D, E, F after the publish (they start after its T-7552, T-7487, T-7508). It uses ids from T-7578. A2 can be launched once A1 is in (plan updated 12-23, ad261b2f8: UN Tourism's file is out, the similar pair scales by GTMD's own totals, 35 official counts; 15.89M a day). No second plan check: only inputs and figures changed. Files in t6730-plan made with the UN file (r7_similar_all.csv, r7_region.json, the target_now column of r7_similar_gtmd.csv) go nowhere public. Two acks due to her before F: the second normaliser, income in the lift. The planning session, "Trips abroad planning (T-6730)", local_b36dd195-1aad-4e10-be88-3d83bdd9cd66, stays open; she talks to it directly, so its reports are NOT relayed to her (her 12-23: "u dont have to relay stuff from trips abroad session, i message them directly"). It owns notes/T-6730*.md and T-7559.md; world data edits neither. She liked it as a pattern (12-23): docs/orchestrator/planning-session.md. She wants the next one, on more modes (cable car, monorail, commuter rail), "at some point prob tmr"; the topic is the main orchestrator's, and it starts only on her word.
   **Six countries to a longer reach (her 12-23)**: scratch/t5548-next/reach6.json, after t5548-by-md; set borders.json first; 4 cores, stop at 14:00; the trainworld orchestrator may write "pause for T-6338".
   After 0.5.1: real commuting data for Argentina first (she expects it higher), then Iraq, Afghanistan, Ecuador, Azerbaijan (no-cut-plan.md).
   **T-7520 landed 12-23 (de8eb34e7)**, the live table was converted 09:27 (scratch/microstates/convert7520.log), and 20261223-092806 carries it. Left: it ships with 0.5.1. T-6338 (trainworld orchestrator) rebases on it.
2. **Canada (T-6995) is done**, 12-21 18:43: trips 2.70, far 0.172 (0.178), between 1.82 (1.74); changelog c959; docs in T-7178; T-3215 is unblocked.
   Moose Jaw (msj) has a `gate_relax` on school_rate (0.0502: village school trips under 500 m are left out since T-5980, scratch/msj-school). The 0.06
   floor predates that rule: a second such zone means the check should count pupils, not trips (goes to her).
   Its new start-difficulty.json reaches master with the next freeze's sync. Undo copies: T6995 pre (2.1 GB), deleted after the next publish.
   Seen on the way: indonesia.ps1 and brazil.ps1 end a failed build with exit 4, which the queue reads as "stopped", and backup.py leaves out .places.json.
3. **Open world tasks**, 50 after the 12-21 sweep. Ready: T-7178 (no-cut docs), T-3838 (Reggio's landmass, small), T-6814 (US code
   clean-up), T-7217 (outlier check), T-4020 (measure four airports). T-6730 and T-6846 (tree t6846 kept for its builder).
- Per-country zone, place and missing-land fixes: notes/zone-fixes-by-country.md, read before any country's run.
- **Kept for good** (T-5548's before-copy): gdrive:trainworld-backup/keep/world-before-2026-12-09.tar.gz (3.6 GB).
- **Open with her**: flagship-park pull (an ack); the retry limit for review-fix relaunches.
- **Uncommitted on purpose:** pipeline/world_plan.json, files runs write in app/src/game/. Stale and untracked: notes/T-2106/
  plan_edit_IDN_*.waves.json (auto mode refused deleting them).
- **Judged, not filed (12-21)**: a kept solve stage isn't tied to the simulation build that made it (artifacts/trainworld/review/
  t7301-review.md, 3). So a job that failed after its solve and is resumed after a sim landing gets its stage dropped first.
- registry.json's top-level `legacyFrame` has no reader or writer left (T-7289): a worker drops it with the next registry change.
- **Overpass**: light check by hand at wakeups (artifacts/trainworld/scratch/orchestrator/overpass_ping.py).

## From trainworld

Hand-overs from the trainworld orchestrator; delete a line once acted on.
- 12-21 03:05 (2): new player reports for you, one player each, not urgent: Shijiazhuang airport is placed far off (g364); Shenyang tram
  Line 5's colour is wrong in the real network, the player gives #353F8D (g366); trips favour city centres more, Shanghai (g365, a demand
  question); Kinmen has no demand with bus, rail and ferry (in the group "Places with no demand"). Text in notes/board-reports.jsonl.
- 12-18 18:20 (17): every built dist logs a 404 for city pack "nig" at load (artifacts/trainworld/scratch/bmaster/b2/runs). A pack
  listed but not shipped? Yours if it is in the freeze or registry.
  (12-21: Niigata; its files and registry row are there, and the cited runs folder doesn't mention it. Look again on a fresh dist.)
