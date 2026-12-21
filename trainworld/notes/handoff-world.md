# Orchestrator handoff, trainworld world data

Orchestrator: session fa9f4049-42a4-482f-8746-c84437ceb86a, name world data orch 0, account 1, since 2026-12-21 00:52
Updated: 2026-12-21 17:10

State only; rules in docs/orchestrator-world.md. Live: `handoff.py status`, `rebuildq.py status`. Main orchestrator:
trainworld orchestrator 12 (session 3de22df1; id in `list_sessions`). Its track landings come first: it writes
"pause for T-x", then "landed". World data takes 4 cores while Anita is up, 6 when she's in bed or 5+ stay free.
T-6694 landed 12-21: joint_gravity no longer takes `--no-seamless`, so copy t5548-ve-reach/ve_reach.py for the next reach trial
(t6293 and t6814b's sweeps pass it). No figure should move from it; if one does, tell the main orchestrator.

## Next

**Anita is away about 24 h from 11:30 on 12-21** (her: "is there stuff we can work on in that time?"). World data may take 6 cores then. Order: 1, 2, then the rest of 1.
1. **T-5548 (no cut, solve-only on today's zones)**: Egypt, Vietnam (5 km) and Venezuela (7 km, her pick) accepted; newest publishable freeze
   20261221-103004. Next 18 countries are queued
   behind Canada (12 solve jobs, Taiwan + North Korea first, about 19 h in all; reaches in notes/no-cut-plan.md, set in borders.json; t5548-fit-before2 measures
   them with the cut first). Accepting without her: docs/orchestrator-world.md "Before a region's run". data-register.md needs their sources
   (scratch/reach-next/findings.md): add to T-7178.
2. **Canada (T-6995): the full redraw is running** (job t6995-ca, her "lets do it"), 10 km. The replan, edits and retire are done; the builds (33 rows,
   then lth, mef, rdd) run since 13:54 on 6 cores with `-From build`, then the solve. The queue is at `cores 6` while she is away: back to 4 when she returns.
   Moose Jaw (msj) parked on school_rate 0.0502 and has a `gate_relax`: village school trips under 500 m are left out since T-5980 (real; the other 32 gated;
   working in scratch/msj-school). The gate's 0.06 floor predates that rule: a second such zone means the check should count pupils, not trips (goes to her).
   State: scratch/t6995prep/kit/canada.state, log artifacts/trainworld/t6995-run.log. Restart steps: notes/T-6995.md. To requeue it, `rebuildq.py pause` first
   (else Taiwan's solve starts in the gap), and start the runner only through start_hidden.ps1 (a shell's `run` dies with the session).
   After: look at the fit (far about 0.20 expected), docs task, changelog item, delete data/work/pre-refill (920 MB).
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
