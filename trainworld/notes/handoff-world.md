# Orchestrator handoff, trainworld world data

Orchestrator: session fa9f4049-42a4-482f-8746-c84437ceb86a, name world data orch 0, account 1, since 2026-12-21 00:52
Updated: 2026-12-22 15:25

State only; rules in docs/orchestrator-world.md. Live: `handoff.py status`, `rebuildq.py status`. Main orchestrator:
trainworld orchestrator 16 (local_424258cd-8cd4-4c84-ba53-8d3f926e8066). Its track landings come first: it writes
"pause for T-x", then "landed". World data takes 4 cores while Anita is up, 6 when she's in bed or 5+ stay free.
T-6694 landed 12-21: joint_gravity no longer takes `--no-seamless`, so copy t5548-ve-reach/ve_reach.py for the next reach trial
(t6293 and t6814b's sweeps pass it). No figure should move from it; if one does, tell the main orchestrator.

## Next

**STOPPED for Anita's reboot, 12-22 15:24** (hers, passed on by the main orchestrator). Nothing of world data's runs; no pack was being written; no
workers or trees. After the reboot, from the maps root:
1. `venv\Scripts\python.exe trainworld/tools/rebuildq.py again t5548-fit-before3 --why "stopped for Anita's reboot 12-22, nothing wrong with it"` (it starts over, about
   25 min; the five solves follow by themselves).
2. `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/country/start_hidden.ps1 C:/Users/anita/projects/maps/artifacts/trainworld/scratch/orchestrator/rebuildq-run.cmd`
3. The estimates for the smallest countries, one core, a few minutes: in scratch/reach-next, `light.py UY:5,7,10 PS:5,7 BA:5,7,10 PR:10,15,25 MN:5,7 MD:5,7
   AL:5,7,10 QA:10,15 JM:5,7 AM:5,7 LS:5,7 MK:7,10 XK:7,10 TT:7,10 TL:5`. The bigger ones are in light.json.
Then delete this block.

1. **T-5548 (no cut, solve-only on today's zones)**: Egypt, Vietnam, Venezuela, Canada and the 18 of 12-21/22 are all accepted (Nigeria by Anita, 12-22 14:55);
   newest publishable freeze: the last in data/frozen. Queued 12-22: a fit measure, then 8 countries in 5 jobs (`rebuildq.py status`), reach 5 km.
   Each end: scratch/t5548-next/show_fit.py <CC>, then accept or put back (docs/orchestrator-world.md "Before a region's run"), one country per
   `fit_board.py yes`. After them 35 more countries of two zones or more (no-cut-plan.md; estimates scratch/reach-next/light_next.log), then the lone zones
   (Lagos and 24 others, and 29 one-zone countries), which need the zone built again; Nigeria isn't a priority (hers, 12-22).
   Requeue a stopped job only after `rebuildq.py pause`; start the runner only through start_hidden.ps1 once the old one has ended.
   `world_run.py solve ... --dry` takes over 5 min a country: units2.py shows the groups in seconds.
   **Changelog** (hers, 12-22: "please dont put stuff in changelog without thinking about it"): c991 (long trips) is hidden, as it shipped in 0.5.0.4.
   Before the next release, reword c940 once to cover the countries solved by then. Before any item: is it missing from the published beta?
   **Players on Discord say demand is higher** (12-22): told her 0.5.0.4's long-trip refit (T-6732). She may send a save.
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
