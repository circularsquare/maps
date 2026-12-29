# T-7961 — Crossovers where trains must turn away from a stop

## Track lead's calls, 12-28 (they win over what follows; read against the code, nothing run)

**It waits for T-7229,** which comes after T-7911. Both rewrite how turns and junctions are searched, so a case traced now would have to be traced again. The diagnosis is accepted, and its one focused case is the first step when this resumes.

1. **The open point, by reading:** a train may turn past a junction only where the track it comes back on leads somewhere other than where it came from (`shunt_ok`). So it depends on the junction. Where that way out exists, only the rule against crossovers on a wrong-way leg stops the game (`Pass::search`, `cut_off.rs`). Where it doesn't, the crossover itself has to make the move.
   Both can be among the seven lines. Trace two cases: C16 L27, and one where the way out exists already.
2. **Ordinary search, not only the detour offer.** One proposer, with today's Auto-build and offers. No second search that tries crossovers around a detour.
3. **The 450 m** is measured from a platform and doesn't apply here: the nearest fitting spot past the junction, with R27's clearance.
4. **If it makes ordinary edits slower or needs a second kind of move in the search,** take the other half of the task's goal: the message says where to draw the crossover. Seven lines in old saves don't justify more.
5. R80's wording goes to Anita only when the plan is ready.

## Diagnosis

**Worth doing. The missing movement is clear. The proposed implementation is on the edge.** There is a distinction between permitting a crossover on a reachable wrong-way leg and proposing the crossover that makes the reversal reachable in the first place.

### What the evidence establishes

The seven lines are identified in `trainworld/notes/T-7681-plan.md:48–57` and `trainworld/notes/T-7960.md:5–7`. I also read the saved probe outputs.

| Earlier probe [P] | Reported trip before → after | Evidence |
|---|---:|---|
| C16 L27 | 5,653 → 4,957 s | `artifacts/trainworld/scratch/t7681/use/C16-27.txt:2–7` |
| C03 L260 | 18,216 → 9,773 s | `artifacts/trainworld/scratch/t7681/use/C03-260.txt:2–9` |
| C03 L542 | 13,020 → 6,548 s | `artifacts/trainworld/scratch/t7681/use/C03-542.txt:2–7` |
| sb5dg8cm L20 | 42,736 → 31,267 s | `artifacts/trainworld/scratch/t7681/use/sb5dg8cm-20.txt:2–11` |
| p8wmu5fz L31 | 4,868 → 3,821 s | `artifacts/trainworld/scratch/t7681/use/p8wmu5fz-31.txt:2–6` |
| ejzetvbe L35 | 26,108 → 21,469 s | `artifacts/trainworld/scratch/t7681/use/ejzetvbe-35.txt:2–9` |
| C19 L42 | 5,806 → 4,401 s | `artifacts/trainworld/scratch/t7681/use/C19-42.txt:2–6` |

These are historical comparisons. They are useful evidence of benefit, with two limitations:

- `artifacts/trainworld/scratch/t7681/use.mjs:100–113` constructs the drawn track, enables automatic crossovers, sets the stops again and labels every new single as new. It reports piece directions and lengths. It does not establish which single enabled the trip or where within a piece the train reversed.
- C19 L42 also needs the room investigation, T-7962. The sb5dg8cm trace contains two distinct new singles used at different turns. I would not make all seven passing a condition of this task.

### What happens now [R]

1. The router already understands a train reversing beyond a branch. It stores the trip out and back on the same track and runs only the necessary distance (`trainworld/sim/src/track/shunt.rs:1–4,326–359`).
2. `train_steps` gets these movements from existing `shunts_from` and `shunt_walk` results (`trainworld/sim/src/track/net/steps.rs:89–106`).
3. `Pass::next` offers reversing crossover candidates only with a permitted `turn_s`. `Pass::search` supplies one at a stop, an end or a lent turning point. An ordinary shunt uses a separate condition (`trainworld/sim/src/track/net/cycle.rs:992–1010,1263–1283`).
4. `Pass::search` expressly excludes ordinary crossover proposals from wrong-way entries (`trainworld/sim/src/track/net/cycle.rs:1288–1297`). The reachability search has the same exclusion (`trainworld/sim/src/track/net/cut_off.rs:72–81`).
5. `build_cands` requires an entry resolved on the network. `far_cand` starts from a platform (`trainworld/sim/src/track/net/propose.rs:298–322,379–395`). `far_turn_run` already explains the central difficulty explicitly — before the crossover splits the piece, there may be no shunt entry to walk (`trainworld/sim/src/track/shunt.rs:259–309`).
6. The existing detour offer depends on `propose_cycle` finding a proposal before it sketches and verifies one (`trainworld/sim/src/track/wasm/detour.rs:157–202`). The map's `detour_place` deliberately declines a junction with no link either way (`trainworld/sim/src/track/wasm/detour.rs:55–65`). C16 has exactly that obstruction in the earlier trace (`artifacts/trainworld/scratch/t7681/out6/C16.txt:3–13`).

**Conclusion.** Removing the wrong-way guard alone is an unproven fix. The new crossover may itself supply the branch and the reversible track movement. The existing code has a model for that problem at a platform. Whether it can serve these junctions unchanged is the remaining uncertainty.

## The rule and track lead calls

- R27, R28 and R73 govern the reversal, turnaround and wrong-way speed. R80 governs placement. D1 governs whether to spend on a crossover. R63 protects a dropped proposal (`trainworld/docs/track-rules.md:142–150`). Preserve R13, R32–R33 and R36 (`:79,160–161,165`).
- **Proposed R80 wording for Anita:** “A line's turnback crossover goes on its tracks within 450 m of its platform where the round trip is quickest, else at the nearest fitting spot. A train changing direction past a branch between stops may also get a crossover there to return on the other track.”
- Decide whether that permission belongs to every ordinary round-trip search or only to a detour offer. I recommend the ordinary proposer, with today's Auto-build and offer behaviour.
- Decide whether the 450 m placement limit applies from the junction. Keep R27's train-length-plus-40-m clearance distinct from that decision.
- Keep multi-piece crossover fitting under T-7962. Confirm whether both orientations of the diagonal are required. The historical traces include a new single before the reversal as well as after it.
- Respect the track lead's recorded sequencing after T-7229 (`trainworld/notes/track-lead.md:39–43`).

## What must be established before a build plan

I would return this one to diagnosis for one focused case, before authorizing a router change.

1. Start with C16 L27. It has two facing double-track arms at n49, no exact stops or vias, and one successful manual placement on e122 in the earlier probe (`artifacts/trainworld/scratch/t7681/out6/C16.txt:2–13`, `artifacts/trainworld/scratch/t7681/use/C16-27.txt:2–7`).
2. Reproduce the junction with the player tools in the existing `t6313_a_line_turns_back_past_a_junction` scene (`trainworld/sim/src/track/wasm/turns_tests.rs:483–507,717–742`). Put the two requested stops on the facing arms and leave the continuation free of stops.
3. Require the same stops and directions with Auto off before and after drawing the one diagonal. Record the actual track keys, `shunt_spans`, reversal position, and cost of the resulting closed cycle. Confirm the manual diagonal alone is sufficient.
4. With that diagonal absent, establish whether the returning entry already exists and is reached by the proposer. If it does, the wrong-way exclusion is a candidate cause. If it does not, the proposer needs to price the future branch as part of the movement.
5. The eventual failing case should require the proposer to find that movement and the real edit to build it. Extend the existing reversal-position and price checks in `trainworld/sim/src/track/wasm/turns_tests.rs:1752–1799`. Preserve the present platform-turn assertions at `:751–775`.
6. Do not add a second search that draws trial crossovers around every detour ring. The game's existing proposer, physical placement and cycle verification should share the movement if the diagnosis supports it.

**Why I am stopping short of a build plan here:** choosing between those two causes changes the search state, pricing, placement and reachability work. The historical probes cannot distinguish them. A production file list and promised result for either implementation would imply more certainty than the evidence supports.

VERDICT: on the edge — establish whether the crossover creates the shunt movement before choosing the proposer change.
