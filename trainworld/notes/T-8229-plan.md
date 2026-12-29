# T-8229 — A refused Construct links to the place at fault

**Call made mid-build, 12-29 10:07 (orchestrator, to t8229):** The plan is final, not a draft: its check passed (trainworld/notes/T-8229-check.md on master, which the brief missed). Build it as written; both of the check's side notes in point 6 apply.

**Call made mid-build, 12-29 10:50 (orchestrator, to t8229):** Neon's review (artifacts/trainworld/review/t8229-T-8229-code-written-20261229104647791947-neon.md) finds the core right, two mends: 1. take out the hover pause (the hovered state, both pointer handlers and the sentence in ui-building.md): a notice keeps its 7 seconds as today. 2. Extend the Crossing refusal's row in edit_table_tests.rs (about 636) with its destination, both pieces' ends, and the unchanged save. Then finish: WASM, typecheck, app tests, gates, the Rust tests near the change, and one game run: a refused Construct, the button takes you to the right spot for a piece, a station and a crossing, also from Construct all, and nothing moves until you click. One picture of the notice with its button in artifacts/trainworld/scratch/t8229. Report with Fate: done.

**Call made mid-build, 12-29 11:53 (orchestrator, to t8229):** Neon's second look: FIX 1 and 2. 1) Remove the hover pause of the notice (the hovered state and onPointerEnter/onPointerLeave in ToolNotes.tsx, and its sentence in docs/ui-building.md): the plan says the lifetime stays, and it fails when a second notice replaces the first. 2) edit_table_tests.rs near 636-639: the Crossing refusal (a.construct(&[e], &[])) gets the destination and unchanged-save assertions too, for both crossing pieces. Expected results of existing tests stay as they are. Then that test file, the ToolNotes test, typecheck and gates; no full suite, no new game run. Report in a few lines.

Orchestrator, 12-29. `trainworld/TASKS.md:350–352`. Anita wants the player to choose when to move the map.

**Rule.** When Construct refuses and knows where, click the link beside the reason to see that place. The map stays still until clicked.

## Today
- Construct on a selection and Construct blueprints use separate handlers. C chooses between them. `trainworld/app/src/ui/Blueprint.tsx:227,246`, `trainworld/app/src/main.ts:940–941`.
- One press uses the ordinary edit refusal. Construct all asks for a quiet answer and reports it itself, except when the only issue is `NothingToConstruct`. `trainworld/app/src/game/lineActions.ts:247–287`, `trainworld/app/src/game/world.ts:257–274`.
- Both put plain text in the same seven-second notice. Nothing in that refusal is clickable. `trainworld/app/src/ui/ToolNotes.tsx:135–144,167,249–251`.
- Both reach `construct_run_ops`. An empty batch refuses with `NothingToConstruct`. An unsuccessful sketch can return just its first issue. `trainworld/sim/src/track/wasm/links.rs:163–179,239–255,289–292,521–524`.
- Rust already has `Issue::named()`, with piece, pair, joint, station, passage, line and other targets. `trainworld/sim/src/track/net.rs:1126–1157,1171–1197`.
- `issue_kind` drops most locations. `issue_kinds()` deduplicates the resulting strings, and the worker sends those strings. `trainworld/sim/src/track/wasm.rs:618–649`, `trainworld/sim/src/track/wasm/edits.rs:1429–1436`, `trainworld/app/src/workers/clockEdits.ts:753–754`.
- No particular place for insufficient money, missing terrain or roads, an empty build, an internal failure, or a line-only reason. `trainworld/app/src/workers/clockGround.ts:572–587`, `trainworld/app/src/game/issues.ts:133–136,198`, `trainworld/sim/src/track/net.rs:1189–1197`.
- Some issues classified as line faults still carry a stop or two endpoints. Preserve those where present. I’m unsure which can reach Construct today. `trainworld/sim/src/track/net.rs:1030–1050,1076`.

## Do
- Give the existing refusal one optional destination, expressed as node IDs for the existing `locateNodes`. No fault list, saved state, geometry search or retry.
- Beside `issue_kinds()`, expose the first locatable reported fault from the original issues, before kind deduplication loses identity. Money returns no destination. Use `named()` and its existing node and piece accessors.
- A station or joint gives its node, a passage gives its ends, a piece gives its two ends, a crossing gives both pieces’ ends. Use live IDs only. `trainworld/sim/src/track/net/store.rs:378–389,1032–1038`.
- For line issues carrying actual stop nodes, use those directly. Never guess a place from the selected piece, the first blueprint or the nearest station. Leave `named()`’s existing meaning for validation alone.
- Read the destination only on refused construction edits, using the existing `constructionNotice` trait covering selection, all, line and move group. `trainworld/app/src/workers/editTraits.ts:59,103,115–120`.
- Pass it with `edited` and `EditAnswer` into `say` and the current notice. `trainworld/app/src/workers/clock.worker.ts:764–775`, `trainworld/app/src/workers/protocolState.ts:818–823`, `trainworld/app/src/workers/clockClient.ts:155–158,1406`, `trainworld/app/src/game/world.ts:37,74–78`.
- Remove Construct all’s private refusal reporting. Use the ordinary edit path with its sole `NothingToConstruct` exception there. Keep successful construction unchanged.
- In `ToolNotes`, beside the reason, reuse the alert’s target button, icon, tooltip and accessible label. Its click alone calls `locateNodes`. Keep the current notice lifetime.
- The full-track station link already moves the camera. The target button already frames a fault. Blueprint rows already frame node IDs. `trainworld/app/src/ui/inspector/LineInspector.tsx:443–444,937–945,973`, `trainworld/app/src/ui/Blueprint.tsx:450–461`, `trainworld/app/src/ui/locate.ts:184–201`.
- Document the click under The Build tab, `trainworld/docs/ui-building.md:45–48`. Follow `trainworld/docs/ui-inspectors.md:414–415` and `trainworld/docs/ui-panels.md:380–384`.

## Player text
| Key and place | Old | New | Why |
|---|---|---|---|
| `lineTitle.show`, refusal button hover and accessible label | new | Show on the map | Reused |
| `issues.groundOverWater`, notice | Track at ground level cannot cross water. | Track at ground level cannot cross water. | Keep |
| `issues.platformCrossing`, notice | Another track crosses the platform here. | Another track crosses the platform here. | Keep |

All other reasons keep their wording. `trainworld/app/src/i18n/messages/en.json:1306,1335,1650`, `trainworld/docs/text-style.md:9–29,126`.

## Done when
- Extend the existing piece and station refusals in `trainworld/sim/src/track/wasm/edit_table_tests.rs:636–672` and the selected tight curve in `trainworld/sim/src/track/wasm/spread_tests.rs:4122–4139`. Assert the destination and unchanged save. No new track test.
- Rust tests, typecheck, gates and one game run. With distant blueprints, verify selection and all, no movement before clicking, correct place after clicking, no link for money and silence for empty Construct all. If it doesn't reproduce in 2 runs, stop and report the shape you need.
- Changelog, track fix, new → “A refused construction now has a link to the piece or station at fault.”

## Production files
- `trainworld/sim/src/track/wasm/edits.rs`
- `trainworld/app/src/workers/clock.worker.ts`
- `trainworld/app/src/workers/protocolState.ts`
- `trainworld/app/src/workers/clockClient.ts`
- `trainworld/app/src/game/world.ts`
- `trainworld/app/src/game/lineActions.ts`
- `trainworld/app/src/ui/ToolNotes.tsx`

## Plan check
VERDICT: simplest
edit time ok — bounded by the refusal’s own issues and direct ID lookups.
derived state: none
visible: as asked
limits: ok — no changed refusal, price or track rule.
goals: none further away. No goal tag on T-8229.
gaps: Worker command allowlisting and a playable reproduction remain unverified in this read-only review.
CHECK: PASS WITH FIXES
