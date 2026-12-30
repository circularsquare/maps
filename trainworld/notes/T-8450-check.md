1.
VERDICT: simplest
- ~15 lines in one pass inside `besideRail` ([thin.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8433/trainworld/app/src/diagram/thin.ts#L380-L403)), reusing `meet`, `turn`, and `folds`, with no old path kept beside it. Dropping every short jog before shifting would move unshifted buses away from rail and still not replace fold handling.
- rule: When a bus runs beside a rail line and a jog of up to one pitch would take it across the rail and right back to turn away on its own side, skip the jog and turn directly where the two runs meet; exceptions: parallel neighbours or U-turns (keep — no meeting point), a neighbour too short to reach the meeting point without folding (keep — avoids reversing the neighbour or adding a diagonal chord), first/last runs of an open route (keep — keeps the terminus).
- **Hard cases & worth building:**
  - *Several buses side by side:* each bus is fitted and shifted independently ([thin.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8433/trainworld/app/src/diagram/thin.ts#L427-L510)), so identical fits get the same `meet` point and stay aligned (covering each other as documented in [ui-diagram.md](file:///C:/Users/anita/projects/maps/.tw-trees/t8433/trainworld/docs/ui-diagram.md#L143)).
  - *Sharp corner (90° / 135°):* condition 2 is exact and symmetric under path reversal. At a 135° turn away from a wide bundle (e.g. `shift = 5`, `L = 1`), `meet` pulls `p.to` back by `shift + L` and trims `q.from` forward by `(shift + L)√2`; if both runs are long enough, it avoids crossing the whole bundle twice, and `rounded` clamps tangents to `0.49 * la/lb` ([borders.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8433/trainworld/app/src/diagram/borders.ts#L199)).
  - *Very short next run:* `meet` lies past `q.to`, so `folds({ ...q, from: at })` rejects the drop and keeps the small dip with no chord.
  - *Worth building:* agree with the plan's "only just" — worth landing only if it stays within this single ~15-line pass and `recheck.mjs` stays clean; drop if it needs extra cases.

2. edit time ok
- `thinLines` runs only off-thread in [diagram.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/diagram.worker.ts#L120) when the schematic is open and `thinSig` changes. The new pass is O(runs) per bus with O(1) `turn`/`meet`/`folds` checks.

3. derived state: none
- Pure local geometry pass inside `besideRail` before emitting `moved`; no cache, table, or synced copy added.

4. visible: as asked
- Matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L402-L404) goal with no unasked UI, strings, or changelog entries.

5. limits: ok
- No fixed speed/memory stop rule, no loosened check or removed refusal, and no change to `docs/track-rules.md`. All existing expectations in [thin.test.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8433/trainworld/app/src/diagram/thin.test.ts#L28-L124) stay unchanged; the proposed Hong Kong assertion holds numerically (`(186.41 + 294.70 - 479.8505) / √2 = 0.8906 = lane`, and the left-turn Bezier stays ≥ `lane` for all `x > 160`, failing today at `-0.285`).

6. gaps: two minor implementation/instruction details to fix before launch
- **Merged spans in `kept`:** `spans()` merges collinear runs across a zero-length jog into one `Span` whose `r` is only `runs[first]` ([thin.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8433/trainworld/app/src/diagram/thin.ts#L330-L338)). Checking `j.r.length <= pitch` on a merged span could drop a long unshifted run, and reading `p.r.shift` instead of `run(p.last).shift` can mismatch `meet(p.last, q.first)`. Fix: require `j.first === j.last && !j.r.shift && j.r.length <= pitch` and read shifts/turns from `p.last` and `q.first` (plus don't skip the next index after splicing).
- **Step 3 & Proof paths:** `besideRail` has only one caller ([thin.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8433/trainworld/app/src/diagram/thin.ts#L510)), `thin.test.ts` already cites `docs/ui-diagram.md "Buses and ferries"` ([thin.test.ts](file:///C:/Users/anita/projects/maps/.tw-trees/t8433/trainworld/app/src/diagram/thin.test.ts#L1)), and all commands (`npm run check`, `npm run test:ts`, `node <scratch>/recheck.mjs`, `cores.py claim/release`, `play.mjs`) are allowed by [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L210-L337) and fit the App logic budget ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L119)). Fix: in Step 3 note that `recheck.mjs` ([recheck.mjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8433/recheck.mjs#L9-L81)) uses `scratch` for both reads and the output write (so change only line 81's write path, and copy via file tool or `worker_copy.py`, not shell `cp`), and in Proof name the save `artifacts/trainworld/perfbench/saves/hongkong-tram-bus-day3.save` for the Hong Kong screenshot.

## Goals
- T-8450 has no goal id in its head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L402)).
- goals: none further away

CHECK: PASS WITH FIXES
