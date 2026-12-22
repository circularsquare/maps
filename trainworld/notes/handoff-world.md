# Orchestrator handoff, trainworld world data

Orchestrator: session fa9f4049-42a4-482f-8746-c84437ceb86a, name world data orch 0, account 1, since 2026-12-21 00:52
Updated: 2026-12-22 08:00

State only; rules in docs/orchestrator-world.md. Live: `handoff.py status`, `rebuildq.py status`. Main orchestrator:
trainworld orchestrator 16 (local_424258cd-8cd4-4c84-ba53-8d3f926e8066). Its track landings come first: it writes
"pause for T-x", then "landed". World data takes 4 cores while Anita is up, 6 when she's in bed or 5+ stay free.
T-6694 landed 12-21: joint_gravity no longer takes `--no-seamless`, so copy t5548-ve-reach/ve_reach.py for the next reach trial
(t6293 and t6814b's sweeps pass it). No figure should move from it; if one does, tell the main orchestrator.

## Next

**Anita is away about 24 h from 11:30 on 12-21** (her: "is there stuff we can work on in that time?").
1. **T-5548 (no cut, solve-only on today's zones)**: Egypt, Vietnam (5 km), Venezuela (7 km, her pick) and Canada accepted; newest publishable freeze:
   the last in data/frozen. The next 18 countries run one job after another by themselves (`rebuildq.py status`); each one's reach and result:
   notes/no-cut-plan.md, set in borders.json; before figures on the fit board. The queue is at `cores 4` since 18:40, as the main orchestrator's builds
   were waiting; `rebuildq.py cores 6` when 5+ stay free. Accepting without her: docs/orchestrator-world.md "Before a region's run".
   Zone fixes listed for Iran, Malaysia, South Africa and Uzbekistan need zones redrawn, so they wait for a redraw. Requeue a stopped job only after
   `rebuildq.py pause` (else the next one starts in the gap), and start the runner only through start_hidden.ps1 once the old one has ended.
   **Peru is held** (blocks publishing) at 5 and at 7 km: the farm and family rule kept 79% of Cajamarca's workers home. Her answer 12-22: place only the
   farm workers by rural people, the rest evenly, "lets do this going forward in general" = T-7440 (builder in tree t7440, notes/T-7440.md).
   Everything unsolved waits for it: t5548-ar-cl (stopped 40 min in; drop its kept solve stage first), -dz-ma, -ng, and Peru again at 7 km. The runner is stopped.
   Once T-7440 lands: queue Peru first (scratch/t5548-next/pe7.json under a new id), release the others, start the runner (start_hidden.ps1).
   t5548-pe-back (held) is the way out if Peru still looks strange: scratch/pe-back/pe_back.py swaps 133 files, then after.cmd runs register, drives and
   the corridor file (never the first without the second); show_fit.py PE should then give 2.653, 0.136, 0.897. Drop it once Peru is accepted.
   Colombia and the other solved countries keep the old placing until their next solve.
   **Before the next publish: `world_run.py step @corridors`** (seconds). South Africa's and Colombia's runs ended "failed" on 12-22 only because market-corridors.bin
   could not be replaced: the nightly checks' test server (standing.mjs, port 6183) held it open. Their solves are live, so the jobs were dropped.
   A later run ending the same way while those checks run is the same case (scratch/t5548-next/who_locks.ps1 <file> names the holder). If it
   repeats, the fix to propose to her: corridor_file.mjs writes over the file in place when the rename is refused.
2. **Canada (T-6995) is done**, 12-21 18:43: trips 2.70, far 0.172 (0.178), between 1.82 (1.74); changelog c959; docs in T-7178; T-3215 is unblocked.
   Moose Jaw (msj) has a `gate_relax` on school_rate (0.0502: village school trips under 500 m are left out since T-5980, scratch/msj-school). The 0.06
   floor predates that rule: a second such zone means the check should count pupils, not trips (goes to her).
   Its new start-difficulty.json reaches master with the next freeze's sync. Undo copies: T6995 pre (2.1 GB), deleted after the next publish.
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
