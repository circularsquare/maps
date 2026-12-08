# T-5638 plan: trips about 2% lower after the update (report 1796563887)

Plan helper, 2026-12-08. Read only; nothing built or run.

## What the report is

Anonymous report, 12-06 (feedback-scan-2026-12-07.md line 27): "trips about 2% lower than before the update". No save,
no contact, so there is nobody to reply to. v0.4.7.2 went live 12-05 22:32 UTC, so "the update" is most likely
v0.4.7.2 against v0.4.7.1. The full message and its build id were not read here (no local copy of reports.jsonl):
step 0 below.

The task's guess ("probably the demand changes") does not fit v0.4.7.2: its brief and notes say "ZERO figure-moving
demand fixes" (notes/brief-t5470-hotfix-build.md line 8, notes/T-5470-hotfix.md line 4; T-4720, T-4728, T-3894,
T-3256, T-2762 were left out). Data is the same in both (packs of 2026-11-25, app-only releases). The declared demand
changes that do lower trips are v0.4.7's (11-25): c011 bus trips (waits of at least 2 min, 500 m walk, slower buses),
c005 bus stop cap of 200, c019 (T-4256) automatic bus stops. Those fit if the player's "before" was v0.4.6.x.

## Code reading: what in v0.4.7.1 -> v0.4.7.2 can move a loaded save's trips

Range: a7180878 (0.4.7.1 as shipped, origin/tw/hotfix471) to 1270443ae (0.4.7.2, built from 058b348af = 0.4.7).
Sim demand code: only T-4390's `Columns::pack` test (`to_bits() != 0`), which stores -0.0 entries too; adds nothing
to a total. Track and app changes that touch figures on a fixed save:

| Commit | Change | Direction, who meets it |
|---|---|---|
| 2839017ac T-4381 | bus lane cap of 100 buses/h removed | up, only busy bus lanes |
| 7d646d2f0 T-4238 | weekend headway never shorter than weekday at a weekend percent under 100 | down, only lines set to a weekend % below 100 with a headway that is not a whole minute (at 100%, the default, the sim skipped the function: service.rs:483) |
| 1270443ae T-5433 | over-cap lowering moved from the main thread after load (old capLoad effect) into the clock worker's restart, before the load's snapshot | none at the end state; it now skips every headway line whole (`line_auto(id).length === 3`) where the old one skipped only auto levels, so if anything it lowers less |
| 1270443ae T-5115 | "none" periods read zero trains in `lines_info`, capLoad skips headway lines | display; the capLoad skip stops a "none" level being turned back on (that would be up, not down) |
| 2c73a33c9 T-4614, 86c0cef8b T-4501, 643ca5b16 T-4502, 96856b172 T-4615 | first estimates shown during calculating trips, marked not final | none at the end; a player reading the total before it is final sees a lower figure |
| e1a475e83 T-4690 | an edit of stops or path keeps rates by slot | only after an edit |

So by the code there is no broad downward change in v0.4.7.2. Expected on a fixed save: totals the same within the
solve's own noise, slightly up where bus lanes were full.

## Simplest model and its invariant

Nothing to store or repair. Invariant: a release declared figure-neutral leaves a fixed save's final trip totals where
the previous release had them, within the solve's noise; every figure move in a release is a changelog item. The
general fix that would make reports like this answer themselves is a figure table per release (total rail trips on
the live-era saves, new build against the live one) in the publish skill. It has not been needed twice yet (no earlier
"trips lower after the update" task in TASKS or ARCHIVE), so not proposed now.

## Steps

0. Read the report (2 min): `python C:/Users/anita/projects/shonei-server/tools/feedback.py --game trainworld --days 0`
   (read-only scp), find 1796563887: its text and `version:` build id (tools/feedback-inbox/builds.json: mxb06f5v is
   0.4.7.2, mwxs0pfz 0.4.7.1, mwwfej2q 0.4.7). If the build is 0.4.7 or 0.4.7.1, or the text points at buses, the
   declared v0.4.7 bus changes explain it: close with that, no run.
1. Only if the build is 0.4.7.2 and the orchestrator wants the figure-neutral claim confirmed: one measurement,
   folded into t5800's live run (notes/T-5800-plan.md section 6 already makes a tree at 1270443ae, "t5800-live", and
   loads live-era saves on it). Add one tree at a7180878 with its WASM, load the same saves there (ref-amsterdam,
   ref-na383, belgrade-df9whrkk-r1; T-007-real-nyc as control), wait for final figures, read total rail trips for a
   weekday and a weekend day and per-line riders. Pass: totals within 0.5%; then the task closes ("nothing in 0.4.7.2
   lowers trips; likely a total read while calculating, or the player's own edits").
2. If a fixed save drops about 2%: bisect the four candidates above (T-4238, T-5433/T-5115 in 1270443ae, the estimate
   commits), one tree each, and file what is found. Owner then: weekend headways are `weekend_headway`
   (sim/src/track/net.rs:881, readers service.rs:484 and service.rs:501, and the app copy `weekendHeadwayAt` in
   app/src/game/world.ts); load lowering is `lowerOverCap` (app/src/game/capLoad.ts:29, its one reader
   app/src/workers/clockMain.ts:733 `saves.loadLowered = reason !== "rebuilt" && lowerOverCap(cs.api!)`, then
   slots.ts:96, 243, 264, 456, 733 read `saves.loadLowered`).

## Files, check, text, minutes

- Production files: none (a measurement). A fix, if step 2 finds one, is its own task.
- Check: this is a "Trip figures, sim" row task, but the only work is the figure comparison, which orchestrator-ref.md
  line 55 gives to a board worker or the orchestrator's own live run (not a read-only helper). One comparison, no
  benchmarks.
- Player text: none. No changelog item. The reporter is anonymous, so no reply.
- Minutes: step 0 about 5. Step 1 alone about 45 (Trip figures, sim median 45, n=134); folded into t5800's live run
  about 25 more (one extra tree and WASM 10-15, three loads at 3-5 each). Step 2 about 30 per bisect build.
- Left guessed after it: the player's own network is unknown, so their 2% is never reproduced; only whether the
  update moves typical saves.
- Beside the track rework trees: yes. It edits nothing; trees at old commits touch none of t5671's or t5800's files.
  It shares t5800's 1270443ae tree and the core hold, nothing else.

## Recommendation

Do step 0. Unless it shows a 0.4.7.2 build and a concrete figure, close the task on the code reading above. If it does,
fold step 1 into t5800's live run rather than starting a worker for it.
