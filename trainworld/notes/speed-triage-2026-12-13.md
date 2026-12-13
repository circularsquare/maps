# Speed triage for the beta exit, 2026-12-13 (read only: TASKS, notes, ledgers, git log; nothing run)

Beta exit (her 12-12): first map, loads and edits within 20% of 0.4.7 on NYC, Tokyo (t3939-standin-13zones) and Belgrade.
Master 85321a532. Dists on disk: v0472, beta96ab, v0.5.0.1, b922922ef, 00be8e520, t6399.

## Per task
- **T-6269 (first map, every load).** Probe done (notes/T-6269.md): re-saved first map is +2.3 s of 9.4 s on NYC (24%), +2.7 s of 8.4 s on Tokyo (32%); all of it is the clock's first state, not demand or the post. Biggest first-build passes (Node, master): corridors 2.2-2.4 s NYC / 1.0-1.2 Tokyo, line slots 2.0 / 1.5, then rows' sRest 1.0-1.2 and sSamples 0.7-0.8. v0472 had none of these.
  Next: **a fix plan** (Opus, read only, then a Neon check), none exists; T-6269-plan.md was the probe's. Would hold app/src/map/corridors.ts, ribbonSlots.ts, lineBands.ts, network.ts (networkSteps), workers/stateRows*.ts. Nothing since 12-12 touched a first build (58412bf43, 68a50d54c, 24375d488 are edit-only). The old-save conversion half is T-6398's (waits on her ask -32).
- **T-6260 (NYC trips on load).** Diagnosis done (T-6260-diagnosis.md): the 22-41 s gap is (1) v0472 opening 0 of 9 market packs (a bench fault, T-6262), (2) the load solve starting after the first map (+7-9 s, goes with T-6269), (3) the solve itself about 12 s slower since the split pool (median 63 -> 75 s). (3) is unproven.
  Next: **the 12-minute paired run** in that note (split against `?split=0`, ABBA, one hold), not run yet; use the v0.5.0.1 or 00be8e520 dist, since beta96ab predates 151bb4b89 and T-6267. No plan until it reads. Code only if the split pool is the cause (workers/demandPlan.ts, the worker's round loop).
- **T-6311 (parent, stop edits).** Parts: T-6321 closed without code, T-6342 landed (5adcd4af5), T-6345 landed (ed3d4c5c4), T-6399 landing, T-6320/T-6345 benches left. Done when one three-save edit_bench reads within 20% of v0472. Holds no files.
- **T-6320 (split the 10-20 s).** Burst mode landed (1fdc435d6). Belgrade master against v0472 ran (12-64x slower), but on 33b8e9b86, before the bounded search and the hover reuse, so it is stale. NYC splits on master exist now (T-6399's runs); Tokyo and every v0472 split don't.
  Next: **a bench only**. Fold it into T-6345's run (below); no plan, no files.
- **T-6322 (bounded slot search).** **Done by T-6342 L1** (5adcd4af5). That plan took this task in (T-6342-plan.md:15), and her OK is a-2026-12-11-4 (E34 in DECISIONS). Sort stops is gone (ff5c5ffdc). Close it with T-6342's outcome.
- **T-6345 (click reuses hover pick).** Code landed (ed3d4c5c4). Native Belgrade add after a hover: 0.35-0.66 s, was 16-23 s before T-6342. Left: the browser bench (Belgrade within 1.2x of v0472, NYC not worse).
  Next: **one Sonnet bench builder** running `edit_bench --dist <x> --save nyc,<tokyo standin>,<belgrade> --only stop,burst --steps --runs 3` for master after T-6399 lands, then v0472 (T-6320-plan.md step 4, about 80-90 min). That also closes T-6320. Holds no files.
- **T-6399 (first frame after the re-order).** Plan checked (Option 1, order_table.rs#quickest_runs, scan_tests.rs); built; landing today on the caller's read: add first frame 20% over b922922ef, bursts 33-55% over, mostly network wait.
  Left after landing: the bursts. On NYC r2 the short line at 0.4 s waits 5.1 s median for the line path (4.9-6.3 s on 5 of 8 clicks). That is the biggest NYC stop wait still standing, and no task owns it. File it from the split before choosing Option 2 (her call).

## Ranked by what a player gains (share of the whole wait)
1. **T-6269**: about 2.3-2.7 s off every load's first map (24-32%), and the same seconds off trips (3-4% of 72-91 s).
2. **T-6260 step (3)**, if the paired run confirms it: 10-16 s off NYC trips (15-20%). The run is cheap and the gain is the largest named, but unproven.
3. **NYC quick-click bursts** (T-6399's leftover): up to about 5 s a click on a short line. Unowned; split first.
4. **T-6345/T-6320 bench**: no time saved by itself. It confirms Belgrade's 16-23 s adds went (natively they did), and it is required for the edit half of the gate.
5. **T-6399 Option 1**: tens of ms on a ~250 ms first frame (about 25%). Small in seconds; it gates on the 20% line.
T-6322: nothing left.

**Start next:** (a) the T-6269 fix plan (an Opus planner; needs no cores, launch now), and (b) T-6260's paired 12-minute run (a Sonnet bench builder, one 4-core hold). The three-save edit bench follows once T-6399 lands, since it needs that master dist.
