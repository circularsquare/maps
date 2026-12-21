# Orchestrator handoff, trainworld world data

Orchestrator: session fa9f4049-42a4-482f-8746-c84437ceb86a, name world data orch 0, account 1, since 2026-12-21 00:52
Updated: 2026-12-21 08:59

State only; rules in docs/orchestrator-world.md. Live: `handoff.py status`, `rebuildq.py status`. Main orchestrator:
trainworld orchestrator 8 (local_5de4780d-9a97-43c8-8c8d-c20bdae7aa6e, since 08:40), which takes priority on cores. Orchestrator 3 set world to one
4-core job (queue at `cores 4`) and no side trials until told; ask 8 whether that still holds before the next one. Sonnet work goes to Helium now (docs/orchestrator.md "Current settings").
T-6694 landed 12-21 (68916bf60), solves may start; the queue's pause flag is still set and `rebuildq.py run` clears it. joint_gravity
no longer takes `--no-seamless`: old scratch sweeps (t6293, t6814b) pass it, so copy t5548-ve-reach/ve_reach.py for the next reach trial.
No figure should move from it; if the first solve after it shows one, tell the main orchestrator.

## Next

1. **T-5548 (no cut, solve-only on today's zones)**: Egypt and Vietnam solved and accepted 12-21, Venezuela solved but FIT HELD.
   Figures, and the 91 countries left: notes/no-cut-plan.md "Where the cut is left". Changelog c940. The queue has nothing to start.
   - **Venezuela waits on her reach pick** (ask "Venezuela's commute reach: 10 km?"; 5, 7.5 and 10 km side by side in notes/no-cut-plan.md; my
     pick 10). On her pick: VE's reach in borders.json, then one solve like t5548-ve (about an hour; the farm share
     is already in the packs and a second pass does nothing), then `fit_board.py yes VE` (expect it held again: share over 10 km 0.106 is under the range).
     At 5 km: `fit_board.py yes VE` alone. Until then freezes are not publishable (json still syncs to master); the newest
     publishable one is 20261220-192931. Old packs kept: artifacts/trainworld/scratch/t5548-ve-before/.
   - Then reaches and fit measures for Bangladesh (farming 44%), Iran (13.6%) and Russia (5.1%, off the farm share), after her
     Venezuela pick; if it is 10 km, look again at the 5 km Egypt and Vietnam took (both inside the range). data/work/pre-T5548 (6.8 GB) goes once Venezuela is settled.
2. **Canada (T-6995) HELD until she has looked at the map**, http://localhost:8800/zonediff/#ca1221 (full redraw against
   today). Asked 12-21: the small version (today's zones, no cut, only Abbotsford + Chilliwack, Whistler to Vancouver, Okotoks
   to Lethbridge, Parkland County to Edmonton, Marathon to Thunder Bay; my pick, about 3 h) or the full redraw (5-8 h). Reach 10 km
   is in borders.json. Small: needs its own plan edit and kit. Full: add kit/CAN-thunderbay.json to canada.ps1's $EditSrc, redo the
   retire spec and waves on it, run `canada.ps1 -Dry -NoSolveDry`, drop t1375-ca-replan, t5059-ca-plan, t5059-ca-edm and
   t4876-tor-ca, add scratch/t6995prep/t6995-ca-job.json. Either is a worker's job, and that worker also reviews the kit's backup
   steps, which orch 8 changed by hand. Details: notes/T-6995.md. Delete data/work/pre-refill (920 MB) once Canada has
   built on the refilled plan state.
3. **T-7327** (no-code guard covers this role): with "settings changer" (local_d759d2b7-072a-409d-a8c1-4f4b897130a9), which
   is asking her; scope agreed (guard only, pipeline .json open, scratch scripts left out). It messages this file's
   orchestrator. On her yes, add to docs/orchestrator-world.md that rebuild scripts and kits are a worker's job; close the task.
4. **Queue leftovers** t4722-spikes and t4722-outlines name closed T-4722: decide whether the 115 spiky outlines still need
   recutting (ride along with each country's next rebuild, or drop).
5. **Open world tasks**, 50 after the 12-21 sweep. Ready: T-7178 (no-cut docs), T-3838 (Reggio's landmass, small), T-6814 (US code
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
