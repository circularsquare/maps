# T-6261 diagnosis: why removing 96 St on NYC shows up 1-2 s late (2026-12-12, read only)

Read against master (HEAD d9a611b2f) and the step-0 probe (.tw-trees/t6261/trainworld/notes/T-6261.md). Nothing was
built or run; git log/show only.

## What the probe's laps measure on master

- `b.corridors` (lineBands.ts `bands`, the lap after the orders) is `besideSamples` plus `steadyBeside` (lineBands.ts:800-801,
  lap at :822). The probe puts 0.67-1.0 s there, nearly all of `n.lines.bands`.
- The rest of the bands step is narrow on the edit: `bw.whole` 11 (ribbon records redone), no orders re-walked, and
  `bw.followed` counts up, so the call took the T-4153 incremental path (`delta` set, lineBands.ts:82-95). The memo did hit.
  The corridors are what does not stay narrow.

## The fault on master: steadyBeside is told every edge of every line that moved

- lineBands.ts:800 builds `besideIn.edges = [delta.edges, delta.moved.edges]` and passes it to both `besideSamples` and
  `steadyBeside` (:801).
- `delta.moved.edges` is `patchOn`'s output (lineBands.ts:155-217): every edge on the old and the new path, both runs, of
  each line whose band run changed. Removing a station deletes its node (stations.rs `remove_station` -> `delete_pieces`),
  so the pieces at 96 St are replaced and every line through it (line 1 with 49 stops, per the perf ledger's edit row, and
  any other line through node 62) gets a new path: its whole route, both runs, likely a few hundred edges (not counted).
- `besideSamples`' incremental path (`besideChanged`, corridors.ts:368-453) is fine with that list: it skips each edge whose
  points and ends are the same object as last time (:376), so only the pieces at 96 St are worked out again.
- `steadyBeside` (corridors.ts:733) is not: :738 adds every edge of the list that has samples to `C`, with no check that
  anything about it changed. From `C` it grows `C1` (edges meeting them), `N` (every edge their samples name, everything
  their gaps were measured against, the tracks within TRACK_M) and `R` (a walk out to 2 x CORRIDOR_MIN_M plus each
  HOLD_RUN_M window), and runs `ownOf` on all of `R`: the graze walk (`settle`) for every record and `nearest`'s scan of
  partner polylines for every held-gap sample, with the T-6181 reach walk on top where packing is on (dev and 8800).
  So an edit at one station re-steadies the whole route of each line through it and everything beside it.
- Not measured: the sizes of `C` and `R` at the edit. The plan's step 1 measures them before changing anything.
- `steadyBeside`'s own doc says `changed` is "the edges whose points or ends may differ besides those `beside.remade`
  names". A line's path is not its input: its result depends only on the raw samples, points and ends of the edges with
  lines. Moved lines are outside that contract; lineBands passes them because the same list also feeds `besideSamples`,
  which needs them to see an edge start or stop carrying lines.
- Brought in by ca6ab7895 (T-6079, 12-10). T-6181 (502b49acc, 12-11) made each `ownOf` dearer with packing on.

## The 11-29 -> 12-04 step (the release bench's +1 s) is a separate, earlier thing

- perf-ledger NYC `editShows`: 0.4 s at df210148c (11-29), 1.4 at fd5468c4a (12-04), 1.2-2.0 at 12-09, before steadyBeside
  existed. corridors.ts is byte-identical between df210148c and fd5468c4a, and lineBands' call into it is the same shape.
  So the window's +1 s was not the corridors; it was elsewhere in the buffers build, and the probe (master only) cannot
  say where. The old per-line band sweep that was then in that build (bandSweep.ts) was deleted on 12-10 (T-6078), so
  a bisect of the window may find code that is gone.
- Commits in the window touching the lines/bands build, if the window still needs a bisect after the fix below
  (`edit_bench --steps` on each, read `n.lines.*` and `b.*`), most likely first:
  - 2628ee0bf (12-01) T-4814: return-only and pattern legs drawn as ribbons: every two-way line adds a second band run.
  - f692a2407 (12-01) incremental trafficBands and transfer bubbles on edits.
  - 4688d5f72 (12-01) BandMemo as flat typed columns.
  - 8692684b2 (12-03) continuous drawn line routes with a continuity check (networkLines.ts, +188 lines).
  - 136247052 (12-02), 25e28bc3f (12-02), 0b398c2e1 (12-03), c11453822 (12-03): networkLines.ts slot work.
  - 070c48f79 (12-03) T-5401 stored eases on edge pieces (networkEdges.ts).
  - Not suspects: bbf8d9d11 (file split), f1cbd0687 (1 line), 1178c872b (shader width helper).
- Today's other big lap, `n.lines.slots` 0.2-0.8 s (ribbonSlots, T-6077/T-6078, 12-10), is also after the window and is
  not touched by the plan.

## Verdict

The master cost the probe found has a clear cause: steadyBeside is handed the moved lines' whole paths as "changed".
Fix plan: notes/T-6261-plan2.md. It does not explain the 11-29 -> 12-04 step; if the plan's timing still reads over
0.8 s, the next step is the bisect list above on `n.lines.slots` and the remaining `b.*` laps.
