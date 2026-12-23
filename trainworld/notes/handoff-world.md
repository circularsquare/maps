# Orchestrator handoff, trainworld world data

Orchestrator: session fa9f4049-42a4-482f-8746-c84437ceb86a, name world data orch 0, account 1, since 2026-12-21 00:52
Updated: 2026-12-23 01:17

State only; rules in docs/orchestrator-world.md. Live: `handoff.py status`, `rebuildq.py status`. Main orchestrator:
trainworld orchestrator 15 (local_d859d0b8-c1ae-4a91-aa95-832ec00fac37, since the 12-22 15:36 reboot). Its track landings come first: it writes
"pause for T-x", then "landed". World data takes 4 cores while Anita is up, 6 when she's in bed or 5+ stay free.
T-6694 landed 12-21: joint_gravity no longer takes `--no-seamless`, so copy t5548-ve-reach/ve_reach.py for the next reach trial
(t6293 and t6814b's sweeps pass it). No figure should move from it; if one does, tell the main orchestrator.

## Next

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
   **T-7495 (Anita 12-22)**: Monaco, Liechtenstein, Gibraltar, San Marino and Andorra into Nice, St. Gallen, Cadiz, Ravenna, Lleida, not own zones.
   Plan: notes/T-7495-plan.md. Code landed (ac7871650), the five plan rows set in world_plan.json (uncommitted as always; before-copy scratch/microstates/
   world_plan.before.json). St. Gallen rebuilt and checked good 21:50 (41,145 people, 43,370 jobs inside
   Liechtenstein, 23,000 commute in, host unmoved, CH fit fine). Job t7495-four ended 01:13: nic and rvn shipped and good
   (Monaco exact, 44,500 commute in; San Marino 34,094 people, 24,747 jobs after cells merge, 15,000 in), cad and lle built with exact figures but NOT solved (Gibraltar
   19,100 in, Andorra 8,200; cad's own people +1.3% is today's build against October's, far from Gibraltar): Spain's re-check counted the retired nocar layer as a change.
   **Fix: T-7522** (worker t7522, tree t7522, pack_gate.pack_hashes). Then: land it with the queue paused, `rebuildq.py again t7495-four --why`, start the runner; check ES on the
   fit board. **Freeze 20261223-011149 holds cad and lle unsolved: don't publish world data until Spain is solved.** Then the search names (line in handoff.md) and one
   changelog item once they ship.
   Queue paused since 22:59 for T-7476 too: the runner starts only after the trainworld orchestrator's "landed".
   Builders' reports are recorded only for a registered session: a world successor runs `reports.py register <its session id>` at takeover, else close_check says "no builder report".
   **T-7520, our part later** (trainworld orchestrator, 12-23): step A2 of notes/T-7520-plan.md, about 8 MB less for players to download: zone detours move to
   market-zones.bin, no route searches (market_drives.py, freeze.py, pack_integrity.py, checks/build_inputs.py), then a join and the corridor file. A builder does it.
   Start ONLY after that session says A1 (the app's reader) has landed; it ships with the next data release, with an app that has A1.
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
