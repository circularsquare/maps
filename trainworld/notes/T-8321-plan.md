# T-8321: the slow frame report never calls a busy gap idle

The finding with its sources: `trainworld/notes/T-8269-clock-check.md`. The general rule: the recorder stores each interval once, as it happened; what overlaps what is worked out in the report.

1. `frameTrace.ts` posts each gap at once with its raw interval and no `busyMs`. The pending gap and the twenty entry list go.
2. `diag_report.mjs` works out per gap how much of it the kept `frame-slow` events cover (the union of the overlaps) and calls it "covered by long frames". What isn't covered is "not known", never "idle". It ignores `busyMs` in recordings made by the version of 464ba0490, so they stay readable.
3. The stroke and upload figures are totals since the page opened: the report prints the difference to the gap before, with the total beside it.
4. Test: animation timestamps 0, 80, 96, with the long frame [0, 80] delivered after the third callback; the report's figure is 80 ms.
5. `docs/architecture.md`: the sentence on busy time follows. No player text, no changelog line, no game run. Typecheck, the frame test, gates.

## Production files

- `trainworld/app/src/game/frameTrace.ts`
- `trainworld/app/src/main.ts`
- `trainworld/tools/diag_report.mjs`
