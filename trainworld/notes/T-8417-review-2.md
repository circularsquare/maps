Read-only review. Nothing run. Paths below relative to `.tw-trees/t8417/trainworld/sim/src/track/`.
**A. Size — a simpler model exists.**
Keep planned cut positions, paired crossover clearance, unchanged-shape detection and crossover geometry (`net/move_plan.rs:408–445,595–645,803–836`). R3 and R7 require these.
The expensive part is reconstructing old stretches through arbitrary interleaved cuts, reversed joins, sideways joins and subsequent cuts (`net/move_plan.rs:324–376,649–749`).
Joining parallel curved track and cutting it again in one click looks particularly unlikely. Even now its position is approximate (`net/move_plan.rs:349,368`).
Carry each piece’s planned line directly through the actual split/join operations, using `world/join.rs:84–121`. Keep paired cut planning. Estimated saving **100–150 lines**, uncertain without implementing it.
Ends alone cannot recover a dragged curve. Refusing ordinary rejoins would break R7 (`../../../docs/track-rules.md:50`).
**B. Faults**
All four original examples appear fixed (`wasm/move_plan_tests.rs:382–394,920–928,789–799,1022–1031`). The first tests a split directly, the fourth calls `lay_alongside` directly.
**Deletion can leave a move behind.** Slide an intermediate station slightly toward a free end 6 m beyond its platform box, then delete the whole track.
Removal absorbs that 6 m into the stub because its minimum cut distance is 7 m (`loops.rs:41`, `wasm/links.rs:1827–1834,1847–1849`). The 4.5 m test misses it and preserves the slide (`net/move_plan.rs:750–753,759–780,792–799`).
Conversely, leave 3 m beyond the box and delete only the opposite part. The same test can erase a deliberately retained move. Unsure whether the picker permits this exact layout (`wasm/links.rs:1736–1759`).
**Price:** slide a platform onto a proposed crossover, then click the stop. Both adjoining pieces acquire shifted ends and are charged whole despite unchanged rail alignment (`net/move_plan.rs:424–430,639–644`, `world/history.rs:1379–1383,1433`). Accepted explicitly in `trainworld/notes/T-8417-plan.md:84–86`.
No new whole-save scan found. Every edit visits the waiting plan and its nearby joints, with repeated searches per cut (`net/move_plan.rs:549–584,703–714,842–850`).
Undo/redo and refusal look sound (`world/reroute.rs:365–373`, `world/history.rs:1605–1615`, `wasm/move_plan_tests.rs:857–860,929–932`).
The decisive simplification is to retain removal intent already known at `wasm/links.rs:1170–1193`, instead of guessing it afterward from metres.
VERDICT: FAIL - redo simpler: carry planned lines through edits and record which remnants are platform-only at removal
VERDICT: SMALLER
