# Report sort 2026-12-13 (read-only helper; trees t6348 t6416 t6418 t6419 t6121b t6425 skipped)

## Done, mark read
r-6cc57649 (T-6269 L1 landed 2c79451c8), r-0daebded r-0031d3c3 (T-6320 tables in notes/T-6320.md), r-7c1594be (T-6335/T-6336),
r-e54f5995 (T-6342 L1 5adcd4af5), r-6d22b59c (T-6349), r-02a9b6d2 (T-6352), r-eac4bad8 (T-6353), r-e7df9490 (T-6336 plan 2),
r-90f4cfff r-e6904321 r-94ef6cb6 (T-6398), r-a46bbd7c (T-6345 ed3d4c5c4; browser benches owed), r-7bf3ad7b r-c5f20e8a
r-a7aaf4a1 r-a34d6267 (T-6392 archived, T-6391 shelved), r-6de91c14 (T-6394..6397), r-2d70cf63 (T-6285 parked on -30/-21),
r-567df801 r-b39706c9 (T-6399 6279d2f95), r-80e99a2d (T-6238 L1-L3 landed), r-aff87e5c r-ce7d459d (asks -50..-52),
r-d160e2ad (T-6412, T-6404 archived; T-6410 plan checked).

## Needs action
- r-76a956f7 + r-e3e24ff2 (T-6399): three-way bench: add click 20.4% over b922922ef, bursts not within 20%. Option 1 built, not
  enough. Ask (unfiled): show the click in the stop list at once, reorder into the quickest order a moment later when it changes.
- r-aa577b3e (T-6260): bench not run (hook refused the ABBA command and a `>` redirect). Waits on the perf_bench --query tool fix.
- r-3eaa000c (T-6305): plan checked, P3, waits on ack -7. Ask: fold the legacy-stations "Redraw them for free?" question into the
  0.4-save card as a row with Redraw all.
- r-9b88050d (T-6417): ask for a save with a platform-spread loose end (or whether a Niigata day-5 island station has one).
- r-e934dc1f (T-6263, world data's): t6263f stopped before reporting; log artifacts/trainworld/codex/agents/t6263f-20261213-102510/codex.jsonl.

## Ready to launch (plan checked, open, no tree)
- T-6269 L2: app/src/map/ribbonSlots.ts#lineSlots + one profile-named function. Not track. Plan notes/T-6269-fix-plan.md.
- T-6238 L4: app/src/map (bandConstants, pick, drawnJoins, oneWayMarks, trafficBands, strokeLod, networkLines, trackStrokes),
  checks t2222 t1799 t3157. Not track. Overlaps T-6405's app files.
- T-6336 (plan 2), T-6390: after t6348 lands (net/cycle.rs). T-6410 after T-6390. T-6405 after t6416 lands.
- Not ready: T-6305 (ack -7), T-6285 (parked), T-6391 (shelved), T-6399 (ask above).
