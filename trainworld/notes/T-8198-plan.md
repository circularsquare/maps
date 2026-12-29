# T-8198: Shift click makes a bus stop serve one direction

## Now
- Anita wants to choose a direction on the shared road of a one-way loop, then flip it. The third click restoring both is the track lead's addition (`trainworld/notes/T-8198.md:3–14`, `trainworld/TASKS.md:233–235`).
- `HandStop` stores a point and what it snaps to. `HandRoute::places` makes a stop on every nearby pass. `hand_stops` orders them and enforces spacing (`trainworld/sim/src/track/bus.rs:195–197,722–731,909–929,984–1007`).
- `bus_stop_edit` adds one placement. Removal finds the placements responsible through `placed_as`. Redrawing reconstructs each surviving placement (`trainworld/sim/src/track/wasm/bus.rs:69–87,207–276`).
- `build_bus` builds both runs from the same plan. `BusRoute::only` governs boarding and alighting, not whether a bus stops (`trainworld/sim/src/track/service/build.rs:707–733`, `trainworld/sim/src/track/bus.rs:237–240`).
- `service_stop_ways` already reports one-way loop stops and suppresses opposite passes. Two-way buses return no headings (`trainworld/sim/src/track/wasm/lines.rs:853–861,1552–1592`).
- `lineTool` forwards Ctrl/Cmd alone. `BusStopMarkers` draws the existing half marker and sends add/remove (`trainworld/app/src/map/lineTool.ts:98–100`, `trainworld/app/src/map/busStops.ts:178–189,214,259–281`).

## The rule
**Store the player's choice once on the placed stop.** Both is the default. On an eligible shared road, Shift cycles outward, return, both. A normal click adds both or removes the placement. A single-pass road keeps normal click behavior.
- Use the same hover, click, drag and removal conventions for stops and waypoints. Bus drawing handles already own route geometry (`trainworld/app/src/map/busDraw.ts:14–26`). Rail waypoints have their own run and position (`trainworld/app/src/map/lineTool.ts:184–191`).
- **On the edge.** Choosing a pass on a one-way loop fits the current model. An ordinary return service needs different stopping patterns on its two runs. Treating its return as another nearby geometric pass would be wrong.

## Steps
1. Add `Both | Out | Back` to `HandStop`, independent of `HandAt`. Preserve it through redraw, copying and `hand_kept`. Existing placements default to Both.
2. For a one-way loop, apply the choice to the existing passes in `HandRoute::places` before spacing. Use the same result for `placed_as`. Keep both-way placement unchanged. Never infer the saved choice from a heading or generated stop ID.
3. Make Shift an atomic edit of the placement, including the first addition. Keep station snapping, exact placement, undo and the closing stop. A protected last intermediate stop may change direction without being removed.
4. Save the choice with the placement using the existing sparse placement-block convention (`trainworld/sim/src/track/save/blocks/mid.rs:231–251`). Register the block and level as required by `trainworld/sim/src/track/save.rs:399,441–445`.
5. Return the placement's choice and available directions with the editable stops. Keep the shared eight-number `bus_stops` records intact (`trainworld/app/src/workers/clockDemand.ts:648–665,695,792`).
6. Forward Shift separately from exact placement. Hover names the next action. Use the existing heading for the half marker. A hold performs the same edit once and consumes the tap. Train holds currently call `loopAt` or add a waypoint (`trainworld/app/src/map/stopMarkers.ts:1535–1581`).
7. **Track lead's call before building** — agree how ordinary out-and-back lines and directional bus waypoints share a stored run choice. Also settle roads with more than two passes and what reversing a line preserves. I would keep the same choice on each player-placed item and build the runs from those choices.
8. **Anita's call** — separate return roads and choosing one-way while drawing are separate design decisions. The report supports directional stops (`trainworld/notes/feedback-triage-2026-11-18.md:509–513`). I couldn't verify the original Discord messages. Keep that investigation open as requested in `trainworld/notes/T-8198.md:16–19`.

## Tests
- Extend `trainworld/sim/src/track/wasm/loop_tests.rs:139–183,277–289`. At x=1,000, Shift gives one outward stop, then one return stop with opposite heading, then two without a one-way mark. Master gives two immediately.
- Repeat the 10 m separated passes at a station and with exact placement. Check removal from either pass, single-pass fallback, last intermediate stop, undo, redraw, Auto/Manual and save/load.
- Extend `trainworld/app/src/map/busStops.test.ts:46–59,85–87` with the Shift action and next tag for each choice, Ctrl+Shift, blocked and protected hits. Check touch and waypoint parity in game.

## Done when
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` and `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
`npm run check --prefix trainworld/app` and `npm run test:ts --prefix trainworld/app src/map/busStops.test.ts`
`node trainworld/checks/gates.mjs --change feature`. Verify both directions by watching buses actually stop. The full task remains open pending the run-model decision.

## Production files
- `trainworld/sim/src/track/bus.rs#*`
- `trainworld/sim/src/track/wasm/bus.rs#*`
- `trainworld/sim/src/track/save.rs#*`
- `trainworld/sim/src/track/save/blocks/early.rs#read_lbh1`
- `trainworld/sim/src/track/save/blocks/mid.rs#*`
- `trainworld/sim/save-levels/T-8198.level#*`
- `trainworld/app/src/workers/protocolEdits.ts#*`
- `trainworld/app/src/workers/protocolState.ts#*`
- `trainworld/app/src/workers/clockEdits.ts#*`
- `trainworld/app/src/workers/clockDemand.ts#busRow`
- `trainworld/app/src/map/lineTool.ts#*`
- `trainworld/app/src/map/busStopPick.ts#*`
- `trainworld/app/src/map/busStops.ts#*`
- `trainworld/app/src/i18n/messages/en.json#*`
- `trainworld/docs/ui-building.md#*`

VERDICT: FAIL - redo simpler: store Both, Out or Back once on each placed stop or waypoint and build the runs from those choices
