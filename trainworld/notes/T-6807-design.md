# T-6807 design round (after rewrite 5's probe): why line 1's strokes change on an end drop

Read-only, from code in tree t6807 and notes T-6807-plan.md, -diagnosis.md, -steps.md, -probe.md (tree t6807).

## Two corrections to the premises

- **Line 1 is the line whose end stop is dropped, not another line.** `edit_bench.mjs` `PLACES` picks the longest rail
  line (NYC "2", id 1, 49 stops) and drops its stop 0. So line 1's strokes on its dropped first stretch and at the new
  terminus change as expected. The open question is the ~30 edges where line 1's strokes change but `record` (12 edges,
  which sees which lines run on which tracks) saw no change.
- **The probe's counts come from the first edit after load.** The end drop is sample 1 of the `order` block. The master
  bench notes show that sample is whole-save work ("nNodes 1661, nLines 109 on the first"; later samples 172 and 21), and the
  steps run's `w.keptAll` is 276 on it against 572-580 on the later edits. So dirty 42, near 105, 14 lines and
  **T-6837's "108 of 109 lines retimed" are all first-sample counts**. The middle drop and endLineAt they are compared with
  are samples 2 and 3. The end drop stays slow on later samples (dist `buffers` 530/559/510, built 881/865/792), so something
  still widens there, but by how much is not measured.
- **"All 14 come out different" does not prove a visible redraw.** `sameSlots` compares `traffic` too, and a ribbon's
  id (`ribOf`) is built from its members' stretch keys. If line 1's keys change, every line sharing a ribbon with it gets
  new ribbon ids and counts as "different" while its drawn knots (`prof`) stay the same.

## Q1. Why line 1's strokes change beyond its first stretch

Not settled by reading. The code narrows it to two causes:

1. **The stop-drop path re-plans line 1 (a side effect).** `drop_stop` -> `take_stop` -> `commit_runs` ->
   `commit_line_in` runs `quickest_runs` over the whole line, then the Removal branch re-routes it (`plan_removal_ops`,
   `route_on_track`). Laying the turnback crossover then forces `write_cycle_runs`, which writes the cheapest cycle on
   existing track for the whole line. `endLineAt` cuts the runs in place instead (`keep_cut_run` + `refill`). It also lays
   a crossover (w.edges 4), but stays narrow: dirty 10, near 14, 1 line different, slots 54 ms, speeds 1 line. Only the
   stop-drop path can move line 1's platforms or windows at stops far from the end. If it does, that breaks the track rule
   "existing rails/routes staying put" before "cheapest automatic choice". A player would not expect it.
2. **Stroke identity churn (also a side effect).** `planOf` derives each stroke's `key` from `l.stops` and the row's
   stretch (return rows as `lastStretch - q.stretch`), and `stroke_lead` picks a stroke's direction from which member
   runs (`LINE_FADED`, from `svc_geom`). If either goes out of step on a start drop (stops renumbered, or the service still
   owed, which the diagnosis found for the T-4149 check), line 1's strokes get a new `key` or `rev` on unchanged track.
   The other lines then get new ribbon ids and are redone, with nothing visible moving.

A genuine move (line 1 really on other tracks across Manhattan) would show in `record`, which saw only 12 edges. That
makes 1 (platforms or windows only) or 2 more likely than a real reroute.

## Q2. Simplest model, and what it would save

- **If 1:** one owner for shortening a line at an end. `drop_stop` at index 0 or n-1 cuts the runs the way `end_line_at`
  does (`end_line_at(id, 1)` drops exactly `stops[0]`), so the rest of the line keeps its runs. That is a few lines in
  `lines.rs`, with no new state. A dropped middle stop keeps `take_stop`.
- **If 2:** store the key once. The sim sends each row's stretch start as a stop node (it already has `s.stops`), and
  `planOf` stops deriving it from `l.stops` and a renumbered stretch. A faded flag must not change the key.
- **Saving (estimated, not measured):** if the end drop narrows to what `endLineAt` does in the same run, `n.lines.slots`
  goes from 331 to about 54 ms, so about 275 of the 330 ms slots lap (85%). Loop, bands and speeds add about 90, 50 and
  45 more. Altogether about 55-60% of the end drop's wait (roughly 400 of 709 ms built, dist). That leaves it near the
  middle drop, which is still behind live (246 vs 143), a separate gap.
- **If it turns out genuine:** live 0.4.7.4 has no `ribbonSlots` (T-6077 is not in it). It redraws only the moved
  line's edges (live nEdges 2, nLines 1) and never recomputes neighbours' places on unchanged edges, so it would not draw
  a 14-line reshuffle. That cost would then be master's slot model reading whole corridors, and the question would be
  the corridor walk at a busy terminus. That is not a simple fix. It would go to Anita as a trade-off before any build.

## Q3. The missing measurement (one probe, about 15 minutes)

Tree t6807, DEV Vite, scratch counters only (removed after), one run under the core hold:
`bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/edit_bench.mjs --save nyc --only order --steps --no-ledger"`.
Per sample, log: `dirty.size`, `near.size`, lines redone, and lines different split into "`prof` differs" vs "only
`traffic`/`base` differs". Also log line 1's changed strokes on edges outside `record`'s set, by which field differs
(`e`, `w0`/`w1`, `rev`, `key`, `tracks`), and `w.speeds`. **Read end-drop samples 2 and 3, not sample 1.**

Go/stop rule:
- On samples 2-3, dirty at most about 15 and at most 2 lines different: the widening is a first-edit effect. **Stop.**
  The steady 510-560 ms `buffers` needs a fresh split of samples 2-3. T-6837 gets the same re-check.
- Line 1's extra strokes differ in `w0`/`w1` or `tracks`: cause 1. **Go:** an end drop cuts the runs (`end_line_at`'s path).
- They differ only in `key` or `rev`, and the other lines only in `traffic`: cause 2. **Go:** store the key once (sim row,
  app `planOf`), no route change.
- The other lines' `prof` differs and line 1 moved tracks: genuine. **Stop.** Report the trade-off for Anita (live
  draws no reshuffle). No fix planned.

Rewrite 5's `lows` helper and rewrite 4's rails identity stay out of this plan. Rewrite 4's change is worth about 18 ms
and can land separately.

VERDICT: probe first (about 15 min, samples 2-3 of the end drop, changed strokes sorted by field). The likely fix is
small either way: an end drop cuts the line like endLineAt, or the stroke key is stored once. T-6837's 108 retimed lines
may only be a first-edit count.
