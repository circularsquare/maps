# Orchestrator handoff, trainworld world data

Orchestrator: session fa9f4049-42a4-482f-8746-c84437ceb86a, name world data orch 0, account 1, since 2026-12-21 00:52
Updated: 2026-12-21 11:20

State only; rules in docs/orchestrator-world.md. Live: `handoff.py status`, `rebuildq.py status`. Main orchestrator:
trainworld orchestrator 11 (local_e9d3f517-4efe-4ebe-ab9e-2c61e72ac6e8, since 11:16). Its track landings come first: it writes
"pause for T-x", then "landed". **No commits outside notes, docs, wiki and .md until it says "landed" (T-7334 with T-7348, asked 11:22)**; before any commit in
pipeline/, look for a landing under way, since one restarts its checks. World data takes 4 cores while Anita is up, 6 when she's in bed or 5+ stay free.
T-6694 landed 12-21: joint_gravity no longer takes `--no-seamless`, so copy t5548-ve-reach/ve_reach.py for the next reach trial
(t6293 and t6814b's sweeps pass it). No figure should move from it; if one does, tell the main orchestrator.

## Next

**Anita is away about 24 h from 11:30 on 12-21** (her: "is there stuff we can work on in that time?"). World data may take 6 cores then. Order: 1, 2, then the rest of 1.
1. **T-5548 (no cut, solve-only on today's zones)**: Egypt, Vietnam (5 km) and Venezuela (7 km, her pick) accepted; newest publishable freeze
   20261221-103004. Next 18 countries are queued
   behind Canada (12 solve jobs, Taiwan + North Korea first, about 19 h in all; reaches in notes/no-cut-plan.md, set in borders.json; t5548-fit-before2 measures
   them with the cut first). Accepting without her: docs/orchestrator-world.md "Before a region's run". data-register.md needs their sources
   (scratch/reach-next/findings.md): add to T-7178.
2. **Canada (T-6995): the full redraw is running** (job t6995-ca, since 11:14 on 4 cores; her "lets do it"), 10 km, about 8 h on 6 cores. State:
   scratch/t6995prep/kit/canada.state, log artifacts/trainworld/t6995-run.log. Backup, replan, edits and retire use one core; when the builds start and she is
   gone (from 11:30), stop it (`world_run.py stop t6995-ca`), set `cores` 6 and `-From build` in its cmd, `rebuildq.py again`, `run`.
   Restart steps: notes/T-6995.md. After: look at the fit (far about 0.20 expected), docs task, changelog item, delete data/work/pre-refill (920 MB).
   Seen on the way: indonesia.ps1 and brazil.ps1 end a failed build with exit 4, which the queue reads as "stopped", and backup.py leaves out .places.json.
3. **Queue leftovers** t4722-spikes and t4722-outlines name closed T-4722: decide whether the 115 spiky outlines still need
   recutting (ride along with each country's next rebuild, or drop).
4. **Open world tasks**, 50 after the 12-21 sweep. Ready: T-7178 (no-cut docs), T-3838 (Reggio's landmass, small), T-6814 (US code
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
