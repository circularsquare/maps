# Orchestrator handoff, trainworld world data

Orchestrator: session fa9f4049-42a4-482f-8746-c84437ceb86a, name world data orch 0, account 1, since 2026-12-21 00:52
Updated: 2026-12-21 10:29

State only; rules in docs/orchestrator-world.md. Live: `handoff.py status`, `rebuildq.py status`. Main orchestrator:
trainworld orchestrator 8 (local_5de4780d-9a97-43c8-8c8d-c20bdae7aa6e, since 08:40). Its track landings come first: it writes
"pause for T-x", then "landed". World data takes 4 cores while Anita is up, 6 when she's in bed or 5+ stay free.
T-6694 landed 12-21: joint_gravity no longer takes `--no-seamless`, so copy t5548-ve-reach/ve_reach.py for the next reach trial
(t6293 and t6814b's sweeps pass it). No figure should move from it; if one does, tell the main orchestrator.

## Next

**Anita is away about 24 h from 11:30 on 12-21** (her: "is there stuff we can work on in that time?"). World data may take 6 cores then. Order: 1, 2, then the rest of 1.
1. **T-5548 (no cut, solve-only on today's zones)**: Egypt and Vietnam accepted 12-21. **Venezuela solved at 7 km** (her "lets do 7"; job t5548-ve7,
   freezing at 10:28): 2.30 trips, 0.096 over 10 km, 1.61 between per 100; to Caracas from Ocumare 3,721, Charallave 7,101, Guarenas 12,929. As the trial
   said, so once the job ends: `fit_board.py yes VE`, widen changelog c940 to Venezuela, no-cut-plan.md "Where the cut is left", delete
   data/work/pre-T5548 (6.8 GB) and scratch/t5548-ve-before/. Until the yes the newest publishable freeze is 20261220-192931.
   - Next, back to back after Canada: Taiwan, Malaysia, Bangladesh, North Korea, then the rest. Helper reach-next is setting their reaches (scratch/reach-next/).
   - Ask a-2026-12-21-26: may world data accept a country whose only miss is a share over 10 km of 0.09 or more. Without a yes, or on a stranger miss, put the
     country back to its before copy so nothing blocks a publish, and show her when she is back.
2. **Canada (T-6995): the full redraw** (her 12-21: "this full redraw looks pretty good lets do it"), 10 km. Kit ready and matches the approved map; Neon is
   reviewing it (scratch/t6995prep/review-neon.md). On a PASS: `rebuildq.py add` scratch/t6995prep/t6995-ca-job.json, starting at 4 cores while she is up
   (orchestrator 8: 6 once she is gone; her track landings pause it), about 8 h on 6. Restart steps: notes/T-6995.md. Delete data/work/pre-refill (920 MB) after.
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
