# T-8229 — Show where Construct was refused

One landing after T-8190 reaches master. Its `Issue::named` is the dependency. The supplied diff is still under review (`trainworld/TASKS.md:401–403`, `trainworld/notes/T-8190-plan.md:7`).

## Simplest model and invariant

**A refused Construct takes the player to the place named by the fault that stopped it.**

The fault already owns the identity of the piece, station or joint. Read that identity once, while answering the edit, and send the existing map locator the corresponding nodes. No search through the blueprints, second validation, saved fault list or new map layer.

The reason alone cannot distinguish two identical pieces in different cities (`artifacts/trainworld/review/t8190-opus.md:18–20`). Naming stations alone leaves ordinary track unidentified.

## What the player will see

When Construct refuses a blueprint because of a fault, the map jumps to the station or joint, or fits the offending piece in view. For a crossing it fits both pieces. The existing reason appears as today. The player's selection stays intact and nothing is built. With several faults, show one place, so faults in different cities never zoom the map out to both cities.

An empty Construct all stays silent. A shortage of money or another refusal without a track location leaves the camera alone.

**New or changed in-game strings:** none. Reuse the existing refusal text unchanged, including “A station at ground level cannot stand in water.” (`artifacts/trainworld/review/t8190-opus.md:19`).

## Changes

1. In `TrackApi::issue_nodes` (new), read the current refusal's issues through T-8190's `Issue::named`. Return the first locatable fault's live node IDs. A station, joint or passage supplies its own nodes. A piece supplies both ends, a pair both pieces' ends. Prefer the joint itself when it also names an edge. Skip line-only and other placeless faults. Money takes precedence exactly as in `issue_kinds`.
2. Read the network after the refused edit has been put back. Check `node_ok` and `edge_ok` before reading ends. Never guess the replacement for a trial piece that no longer exists. Keep all existing reason strings and their order.
3. In `handleEdit`, capture those nodes alongside `editIssues`, synchronously before yielding, only for a refused Construct. Use the existing `CONSTRUCT` grouping through `constructionNotice`, shared by all four Construct operations. Send the optional nodes on the existing `edited` reply.
4. In `FromClock` and `ClockClient.receiveMessage`, carry the optional nodes to `locateNodes` once for the matching pending refusal. Leave the existing promise answer and notices alone. No extra request to the worker, no camera movement for a preview, quote, successful edit or abandoned reply.
5. Keep the camera operation separate from picking. The existing locator already handles a single point, bounding several points and changing the active city.

## Readers and owners

Paths below are relative to `trainworld/` unless marked otherwise. T-8190 references are lines of `artifacts/trainworld/scratch/orchestrator/t8190/now.diff`.

| One owner | Readers found by search |
|---|---|
| `sim/src/track/net.rs` — `Issue::named`, `IssueTarget` | Diff `26–57,67–94`; `sim/src/track/wasm/copy.rs` diff `138,143`; `sim/src/track/wasm/rebuild.rs` `280`; `sim/src/track/world/history.rs` `330`; `sim/src/track/world/reroute.rs` `379,392`. New reader `issue_nodes`. |
| `sim/src/track/net/store.rs:378–383,1032–1036` — live IDs and ends | New locator uses these existing reads. No change to network storage. |
| `app/src/workers/editTraits.ts:43,59,103,115–116,120` — Construct membership | `app/src/workers/clock.worker.ts:737` and new refusal read in `handleEdit`. |
| `sim/src/track/wasm/edits.rs:1429–1435` — existing reason encoding | `app/src/workers/clockEdits.ts:758,765,776,795`; `app/src/workers/lineFaresSave.test.ts:34,42,45`. Encoding unchanged. |
| `app/src/workers/clock.worker.ts:763–778` — refusal reply | `app/src/workers/protocolState.ts:794,816–819`; `app/src/workers/clockClient.ts:1395–1407`. Only `receiveMessage` reads the new field. |
| `app/src/ui/locate.ts:185–206` — camera | `app/src/game/clips.ts:47`; `app/src/ui/SideSwitch.tsx:75,82,86`; `app/src/ui/Blueprint.tsx:450,461,488`; new reader in `ClockClient`. |

Construct dispatch is `app/src/workers/clockEdits.ts:369–374,381–382`.
The two notice paths remain `app/src/game/world.ts:236,251–252` and `app/src/game/lineActions.ts:273–287`.
Selection and keyboard entry points are `app/src/game/lineActions.ts:247–269`, `app/src/main.ts:913–914`, `app/src/ui/Blueprint.tsx:227,246`.
Other callers are `app/src/ui/inspector/StationInspector.tsx:286`, `BusInspector.tsx:433,474`, `LineInspector.tsx:648` and `MovePlanActions.tsx:15`, all in that inspector directory.

## Deletes

None. This exposes information the existing refusal already holds. No replaced system, save conversion or fallback model.

## Rules, edit time and derived state

R78 and R81 keep their existing construction scope. R108 keeps its existing curve refusal (`trainworld/docs/track-rules.md:53,91–92`). **0 rows added, 0 removed.** No new refusal, rollback, routing or pricing rule. No change to stops or waypoints.

Only refused construction reads the existing issues until one supplies a place, with at most four endpoint lookups per issue. No world scan, cache bypass, whole-save work, preview work or loop over lines or stops. Derived state none. The reply lives for one edit.

## Production files

- trainworld/sim/src/track/wasm/edits.rs#issue_nodes (new function)
- trainworld/sim/src/track/wasm/edit_table_tests.rs#t8186_a_ramp_beside_a_junction_clears_what_it_crosses
- trainworld/sim/src/track/wasm/tests/blueprint_tests.rs#blueprint_construct_run
- trainworld/app/src/workers/clock.worker.ts#handleEdit
- trainworld/app/src/workers/protocolState.ts#FromClock
- trainworld/app/src/workers/clockClient.ts#receiveMessage

## Done command, fixtures and budget

Extend T-8190's existing water, platform crossing and joint rows (`artifacts/trainworld/scratch/orchestrator/t8190/now.diff:179–228`) and the crossing refusal at `trainworld/sim/src/track/wasm/edit_table_tests.rs:630–639`. Assert the exact nodes, unchanged reason and unchanged save. Include an unrelated blueprint outside the fault's bounds. Check that two faults return one place.

Extend `trainworld/sim/src/track/wasm/tests/blueprint_tests.rs:520,548–554` to prove an insufficient-cash refusal returns no place. No new track test or rule slot.

- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/play.mjs do --file artifacts/trainworld/scratch/t8229/probe.js`
- `node trainworld/checks/gates.mjs --change fix`

App logic budget, one game run on the worker's Vite, no benchmarks or standing checks (`trainworld/CLAUDE.md:114–126`). Use a scratch probe in the open game to check the camera against known nodes from the existing blueprint fixture, from another city, with selection preserved. Check the empty and money cases leave the view still.

Master has no location field and shows only the reason. T-8190's scan found no faulty blueprint among 1,617 pieces (`trainworld/notes/T-8190-plan.md:22`). I am unsure a real game can reproduce the stale blueprint directly. If it doesn't reproduce in 2 runs, stop and report the shape you need. Do not weaken drawing checks to manufacture it.

Stop on a wrong target, changed refusal, changed save or unexpected camera jump. The read-only sandbox prevented `worker_allowlist.py` from obtaining a temporary directory, so command permissions remain unverified. No tests run in this review.

Changelog, track fix — “When construction stops because of a fault, the map shows where it is.”

**Estimate:** 45–65 minutes, Gemini Neon. Comparable scope T-8201 and T-8208 (`trainworld/notes/landings.jsonl:2120,2138`). Those entries record change sizes and landing times, so the duration is an estimate.

VERDICT: simplest
