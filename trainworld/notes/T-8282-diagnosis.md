**T-8282 — still possible before the full refresh.** I cannot establish from reading that the difference survives that refresh. Nothing changed in the repository.

### Simplest model

Profit should come from the restored network and its demand. Undo should need no separate profit history. The present model deliberately lets some demand come from an earlier network to make edits faster.

### What feeds profit

- Expected daily fares minus running cost minus upkeep. `trainworld/app/src/ui/inspector/schedule.tsx:662-674`
- Fares depend on passenger-km, fare scales, line multiples, fare adjustments and the line's share of network-wide base fares. `trainworld/app/src/game/moneyRules.ts:166-201,245-295`
- Running cost uses the service behind the demand result. Upkeep includes fixed costs, train wear and passenger use. `trainworld/app/src/game/today.ts:225-231,274-275`
- Base fares also retain the previous share within one part per million. This is history-dependent, but cannot plausibly explain the reported large swings. `trainworld/app/src/game/moneyRules.ts:239-242,296-308`

### How it can happen

The original report explicitly mentions train counts and stops. `trainworld/TASKS.md:568-570` at commit `7e2972504`.

1. Open a busy intercity line, pause with recalculation enabled, and record its fully calculated profit.
2. Reduce its train count without switching off any service period. Leave stops and fares unchanged.
3. Wait for the two-minute idle refresh and its full calculation to finish.
4. Undo the train change. Read profit after the edit calculation finishes, before the next idle refresh.

`editedStations` treats this as a city edit if running times move less than three minutes. `planJob` then permits a local result. The market keeps the reduced service's routes and loads even though the original trains are back.

`trainworld/app/src/workers/demandWorkerNet.ts:119-125,170-195`  
`trainworld/app/src/workers/demandWorkerPlan.ts:463-482`  
`trainworld/app/src/workers/demandWorkerSolve.ts:520-533`

There is measured precedent. Delhi–Mumbai retained 20,662 rides after a train increase until the full refresh produced 75,054. The reverse Undo sequence is my inference, not a reproduced result. `trainworld/notes/T-4564.md:40-64`

### What has been closed

- `b3c985c09` enabled order-independent sums. `trainworld/checks/t3373-sums.mjs:28-44` checks shuffled workers and fare sums.
- `1294b4771` fixed losing intercity riders through intermediate networks. `trainworld/notes/T-7858.md:5-11` and `trainworld/checks/t3925-restart-solve.mjs:130-176` cover boardings, with tolerances, not profit.
- `b92417657` checks fare restoration and reload. `trainworld/app/src/workers/lineFaresSave.test.ts:73-80,93-110`. It does not compare calculated profit.

### Smallest fix and risk

If immediate restoration is required, make a changed positive train frequency on an intercity line require the existing whole solve. Use `editedStations` and the existing classification in `trainworld/app/src/workers/demandWorkerPlan.ts:255-257,469-482`. No Undo-specific repair.

**On the edge.** This costs calculation time. Anita explicitly accepted stale figures until refresh in `trainworld/ARCHIVE.md:3488`. I would retain that decision unless the four-step run above still shows different profit **after the second full refresh**. That is the smallest remaining check, comparing fares, running cost and upkeep separately on the same weekday.

VERDICT: STILL POSSIBLE before refresh. Persistent profit drift remains unproved.
