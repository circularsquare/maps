# T-8234 plan — A train turning back keeps its way out

**Keep the task open. A player can build this network.** The long wait was observed with the game's own timetable in a playable sandbox. Whether an existing player's save exhibits it remains unverified.

Reviewed master `060af5ef9` and the incoming T-8170 tree. Read only. No files changed or game tests run.

## Why the train waited 1,109 seconds

The three branches are separate single-track sections. A train coming from C enters the branch to B, reverses there and needs the branch from J to A to get out.

1. The simulation deliberately ends single-track sections at a three-way junction. The renderer receives those sections separately (`trainworld/sim/src/track/capacity/sections.rs:117-134`, `trainworld/sim/src/track/wasm/service.rs:605-617`).
2. Master considers the next uncleared section, looking further only when the train already occupies that section and its clearance overlaps entry to the next (`trainworld/app/src/map/trainGuard.ts:1457-1483`).
3. T-8170 protects the return over the **same** section and prevents a train waiting for its own grant. That protects J–B–J. It does not secure J–A while the train is turning at B (`.tw-trees/t8170/trainworld/app/src/map/trainGuard.ts:1458-1484,1517-1521`).
4. The train leaving A can therefore occupy A–J and wait for the stub. The train leaving B can occupy B–J and wait for A–J. Each needs the track the other holds. The guard keeps charging lateness while both stand (`.tw-trees/t8170/trainworld/app/src/map/trainGuard.ts:1495-1550`).

The builder recorded departures at 714.41 and 896.43 seconds, the returning train at 3,834 m and peak lag of 1,108.95 seconds (`.tw-trees/t8170/trainworld/notes/T-8170.md:49-51`). The forced-departure replay on line 49 was a different experiment.

**Uncertainty:** The circular wait is possible from the code and fits the observation. The note lacks the frame-by-frame grants needed to prove which event released it. The 1,200-second drop limit is real (`trainworld/app/src/map/profiles.ts:13-16`), but 1,109 seconds is not that limit. I would not claim a drop without the trace.

The existing player report concerns a different, potentially self-blocking reversal (`trainworld/TASKS.md:344-346`). The São Paulo example ran without lag on a double-track reversal (`.tw-trees/t8170/trainworld/notes/T-8170.md:59`). Neither establishes this fault on a real save.

## Simplest model and invariant

**A train may enter a single-track movement only when it can reach the next place where an opposing train can pass, including the way out after a reversal.**

A junction dividing capacity sections does not itself give two trains somewhere to pass.

The renderer already has the ordered passes, their directions, timetable times and train identity. Give the connected movement one admission decision, retaining each section's actual occupancy interval. A train waiting for admission stays at the movement's entrance.

Checking only the stub leaves the circular wait. Combining all three branches into one permanent resource would unnecessarily exclude trains using compatible routes. A timeout would merely conceal the conflict.

**On the edge:** The guard must distinguish a genuine opportunity to pass from a junction between consecutive single sections. Use the existing run and section boundaries. If they cannot identify that distinction without reconstructing track connectivity in the renderer, stop and reconsider the model before coding.

## Rules and goals

- R61, shared single track (`trainworld/docs/track-rules.md:78`).
- R27, permitted reversals (`trainworld/docs/track-rules.md:143`).
- R37, drawing on the simulation's paths (`trainworld/docs/track-rules.md:180`).
- **Rows added 0, removed 0, rewritten 0.** No new track rule or exception. The existing rule about taking single track in turn already requires trains to leave each other somewhere to pass.
- The timetable deliberately approximates meetings (`trainworld/docs/track-and-service.md:1484-1491`). Exact equality between every drawn and scheduled wait is therefore not promised.
- Goals none further away. No refusal, rollback, edit, route, width, capacity or save change (`trainworld/GOALS.md:5-41,43-58`). No departure from Anita's request.

## What the player will see

When a train goes down a dead-end branch and comes back out, an approaching train waits where it can still let the first train through. The returning train continues towards its next station without the two trains trapping one another for many minutes. The timetable, passenger journeys and service frequency stay the same.

## Not asked for

None. No new controls, indicators or player text.

## Changes

One landing after T-8170, Gemini Neon.

1. **Confirm the cause first.** Read the current player saves available to the worker for this arrangement. Look for two opposing scheduled trips through a reversal with a shared single exit. Record whether a real instance exists. Do not treat an old-save conversion test as a track behaviour test.
2. **`networkEval.test.ts`, existing switchback and shunt block.** Extend the incoming fixture with both single approaches. Establish the circular wait on the landed baseline before changing the guard. Record each train's first hold, occupied section, blocking train, release, peak lag and arrival.
3. **`TrainGuard.holdOnSingles`.** Use the ordered passes already supplied by `singleRow` and the entry and clearance times already supplied by `singleSpan`. Make the uninterrupted movement through the reversal one request for admission.
4. Decide conflicting requests together before committing any of their grants. A train already committed keeps its exit. Otherwise preserve first-due order and the existing tie break. A refused request gains no partial grant. Charge its wait once at the entrance.
5. Keep separate section intervals, same-direction following, the five-second clearance, the trip-end limit and the existing handling of late trips. Release each occupied section when clear. Stop looking ahead at a real passing opportunity.
6. Apply the same decision in both run directions. Stops and waypoints use the same physical passing opportunities. A waypoint alone creates none.
7. **`docs/ui-map.md`, “Taking single track in turn”.** Clarify that a train reversing without room to pass keeps the exit it needs, and that an opposing train waits before entering that exit.

## Readers, from grep

Paths below refer to `.tw-trees/t8170/trainworld/`, the prerequisite version. All guard entries are in `app/src/map/trainGuard.ts`.

| Thing | One owner | Readers |
|---|---|---|
| Single-track pass construction | `singleRow:563` | `app/src/map/trainGuard.ts:556` |
| Ordered passes, `singleOn` | `readSingles:501` | `app/src/map/trainGuard.ts:337,341-342,346,352,355-356,394,447,834,862,1453` |
| Entry and clearance times | `singleSpan:1563` | `app/src/map/trainGuard.ts:1461,1481` |
| Existing return reservation | `holdOnSingles:1444` | `app/src/map/trainGuard.ts:1469` (created at 1458, assigned at 1475) |
| Single-track registrations and grants | `holdOnSingles:1444` | `app/src/map/trainGuard.ts:1470-1472,1489-1505,1509-1521,1531-1534` |
| Single-track admission | `holdOnSingles:1444` | `app/src/map/trainGuard.ts:862`, in `update` |
| Regression fixture | Existing numeric parity block | `app/src/map/networkEval.test.ts:254-302` |

No exported data, buffer layout or simulation resource changes. The crossing grants in `app/src/map/trainGuard.ts:1296-1417` are separate and remain untouched.

## Deletes

- Delete the incoming `heldReturn` special case. The movement's admission owns the return and its exit together.
- Delete independent admission of the constituent passes of that movement. Keep one path through the ordinary grant decision.
- Remove temporary tracing after recording the evidence.
- No saved model changes, conversion, fallback or later deletion landing.

## Edit time and derived state

**Edit time ok.** No edit, preview, pricing or network construction changes. No whole-save scan inside a stops, pairs or lines loop. Keep the existing candidate filtering, incremental network update and `singleSpan` cache.

Frame work stays within the existing visible candidates and their ordered passes. Walk the connected movement once, using registrations indexed by section. No searches over unrelated lines or the network for each train.

**Derived state:** No new persistent state. The admission request and its grants live for the current guard update. Existing lag, FIFO wait times and previous position remain with `TrainGuard`. No second route table or reservation cache to invalidate after edits.

## Production files

Paths relative to `trainworld/`.

- `app/src/map/trainGuard.ts#holdOnSingles`
- `app/src/map/networkEval.test.ts#switchbackAdmission` — new named local test helper extending the existing switchback block
- `docs/ui-map.md`
- `changelog/next.json` — through the changelog tool only

## Tests, fixture and stop rules

Copy the incoming `networkEval.test.ts:254-302` fixture. Its current single-track list includes the stub and unrelated train, leaving both approaches out. Preserve its existing shunt, reversal and following-train assertions.

Extend that same test under `docs/ui-map.md` “Taking single track in turn”. No additional unnamed track test.

- Both single approaches, opposite departures. The first train exits without waiting for the opposing train it would otherwise trap. The second waits outside, then completes its trip. Neither disappears.
- Reverse the departures and run direction. The same rule must hold.
- A genuine passing opportunity ends the reservation. Compatible trains still proceed, and a following train still waits for the reversal.
- Preserve the five-second clearance and the existing late-trip behaviour. Compare both trains' peak lag, actual holds and completion with the unchanged baseline in the same run. A shorter wait obtained by dropping a trip or overlapping opposing trains fails.

**Stop** if the extended fixture does not reproduce the circular wait in two runs. Report the missing shape or timing. If the trace shows another cause, stop before implementing this model. If the existing shunt or switchback assertions fail, do not weaken them.

The game check uses the builder's NYC three-single-branch layout, 999 m stub and the game's own two-train departures. Use a matching current player save instead if found.

## Done command and budget

**App logic** (`trainworld/CLAUDE.md:114-125`). Typecheck, targeted unit test and one game run showing the fix. No benchmark, standing game sweep, Rust build or new option.

- `npm run test:ts --prefix trainworld/app src/map/networkEval.test.ts`
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/play.mjs start nyc --port <assigned-port> --mode sandbox`
- `node trainworld/checks/play.mjs do --file <worker-scratch-probe>`
- `node trainworld/checks/play.mjs stop`
- Done command `node trainworld/checks/gates.mjs --change fix`

Record one raw track fix through `trainworld/tools/changelog.py add`, following `trainworld/docs/changelog-style.md:7-12`. Suggested wording: “Fixed trains waiting for each other on single track after one turned back at a dead end.”

**Verification gap:** No existing standing game check is proposed. The only measured baseline available is T-8170's 1,108.95 seconds. I have no independent master result. The permission checker failed while locating a writable temporary directory (`trainworld/tools/worker_allowlist.py:915,929`, `trainworld/tools/gemini_agent.py:136`). The command forms are supported by the source at `trainworld/tools/worker_allowlist.py:209-210,293-305` and `trainworld/tools/gemini_agent.py:154`. Question 6's executable permission verification remains outstanding.

## Estimate

**80–90 minutes, Gemini Neon, one landing.** Comparable guard fixes T-8188 and T-8199 landed with 62 and 48 added lines (`trainworld/notes/landings.jsonl:2110,2115`). Their recorded worker times were 89.9 and 70.9 minutes (`trainworld/notes/agent-tokens.jsonl:4647,4652`).

If the renderer lacks sufficient information about passing opportunities, split before implementation. The first landing supplies that fact from the simulation's existing section construction. The second replaces the renderer's independent grants with admission through the reversal. Do not build a second connectivity model in TypeScript.

VERDICT: simplest
