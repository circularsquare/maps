Read-only review. Paths relative to `.tw-trees/t8417/trainworld/sim/src/track/`. No tests run.
The simpler model fits. Both previous deletion faults appear fixed. The stub mark dies with the edit (`world/ops.rs:885–888`, `wasm/links.rs:1668–1671`).
**1. Whole deletion can still be refused.** Build 4 km of straight track with a 200 m platform at 3,500 m. Slide it to 3,897 m, then delete the whole track.
The planned cut needs 5 m beyond the platform but has only 3 m. It fails before the stub can discard the slide (`net/move_plan.rs:372–374,543,631,664–679`, `net/paths.rs:55–58`).
**2. Partial deletion can leave an unbuildable slide.** Slide the same platform 20 m east, delete only the eastern stretch, then Construct.
The planned cut lands exactly at the platform end, missing the required 1 m clearance (`net/move_plan.rs:360–375,513`, `net/stations.rs:1025–1033,1182–1193`). Unsure whether the picker prevents this.
No further fault found in repeated cuts, reversed joins, crossover carrying, pricing or history. No new whole-save scan found.
VERDICT: FIX 2
