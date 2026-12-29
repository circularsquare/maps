**Is this the simplest model that works?** No. The recorder already saves both intervals. Matching them while recording creates a deadline and a buffer that the report does not need.

**Yes, `busyMs` can be zero for a fully busy gap.** I cannot establish how many of the 51 cases this explains without the recording.

Reviewed `master` at `85a153bd2`. References below use `trainworld/app/src/game/frameTrace.ts` (F).

| Cause | Possible? How much is missed? |
|---|---|
| Wrong time origin | No. Both use the same performance clock. The gap runs from the previous animation timestamp to the current one. F:86–93,107–111. |
| Wrong long-frame boundaries | No. It uses `startTime` through `startTime + duration`. `renderStart` is an internal boundary. Scripts and layout are separate summaries. F:49–61,107–111. |
| Late observer callback | No loss if already queued. `takeRecords()` drains it before posting. F:79–84. |
| Entry queued after posting | **Yes, the entire gap.** Waiting one more frame gives no guarantee. Chromium can queue the entry after presentation feedback. Nothing revises the posted gap. F:77–93,107–116. [Chromium source, lines 385–487]. |
| Twenty-entry buffer | Yes, if 20 newer arrivals displace a relevant entry before posting. Its entire overlap is lost. Unlikely for ordinary short gaps. F:108–111. |
| Wrong overlap cut | No. The intersection formula is correct. Overlapping entries could inflate the sum. F:84. |
| Frames under 50 ms | **Yes.** Two consecutive 40 ms frames can contribute zero measured coverage across an 80 ms gap. The threshold applies to each frame separately. F:108–109. |
| Work after the animation timestamp | The earlier callback's work counts if covered. Work after the ending timestamp belongs to the next interval. A delayed callback can differ from its timestamp by the whole delay. F:86–93. [Animation timestamp semantics]. |
| Browser blind spots | Worker and GPU work have no independent coverage here. Short scripts can lack attribution without losing the enclosing long frame. Missing coverage can span the whole gap. Long-frame duration also includes elapsed time that need not be CPU work. [Browser timing limits]. |

**The report compounds the problem.** A 51 ms gap with 49 ms covered qualifies as “idle.” `trainworld/tools/diag_report.mjs:72–86` trusts stored `busyMs` and tests `<50`. Uncovered time is unknown.

**Simplest fix.** Record each gap immediately. Remove the pending gap and twenty-entry list. In `trainworld/tools/diag_report.mjs:72–86`, calculate the union of retained long-frame intersections once, calling it long-frame coverage. Preserve unsupported reporting as unknown.

**Regression test.** Force animation timestamps `0,80,96`, with `takeRecords()` empty. Deliver the `[0,80]` long frame only after the third callback. Feed the resulting events to the report and require 80 ms coverage. `trainworld/app/src/game/frameTrace.test.ts:10–41` currently tests thresholds and retention only.

**Existing recordings are recoverable for retained coverage.** Match `[gap.at − gap.detail.gap, gap.at]` against `[slow.at, slow.at + slow.detail.duration]`. The worker preserves sender timestamps in `at` (`trainworld/app/src/workers/freezeTrace.worker.ts:22–27`).

Evicted, never delivered or unreported work cannot be recovered. Frames and gaps have separate limits of 3,000 each, reduced to 1,500 for previous sessions (`trainworld/app/src/workers/traceRetention.ts:3–8,11–28`).

VERDICT: FAIL - redo simpler: store each interval once and calculate long-frame coverage in the report.
