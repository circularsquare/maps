**Cause & visual check:**
- **Cause is right by the code:** One blueprint track anywhere sets `this.hasBlueprint = true` ([renderer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L835-L836)). When blueprints are not hidden, [rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L396-L416) runs `part` for `[1, 2]` on every camera-move redraw (`strokesPass` at [L474](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L474) and the station-box `through` pass at [L492](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L492)). Both rounds send all visible gathered/culled strokes ([rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L294-L314)) and the vertex shader discards the other half ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L433-L449)).
- **Nothing drawn changes for a player:** The stroke shader does not use `gl_InstanceID`, binds `placeTex`/`bendTex` from `s0` ([rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L287-L293)), and discards every stroke without `F_BLUEPRINT` (`flags & 1`) when `u_bp_part == 2` ([rendererShaders.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererShaders.ts#L433-L449)). Drawing only the `F_BLUEPRINT` subset in the same order produces the same pixels; returning early when `planned` is empty leaves GL depth/uniform state clean ([rendererDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererDraw.ts#L352-L366)).

1.
VERDICT: simplest
Blueprint strokes can be interspersed in `n.lines` ([networkLines.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkLines.ts#L1041)) and on widened built tracks in `n.track` ([networkEdges.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEdges.ts#L606), [L643](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/networkEdges.ts#L643)), and WebGL2 has no `baseInstance`. A lazy `planned: StrokeGather | null` reuses `StrokeGather` ([strokeGather.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeGather.ts#L40)) with no offset-rebind code and allocates nothing when no blueprint is in view.
rule: the blueprint pass draws only the blueprint strokes in view; exceptions: none

2. edit time ok
Nothing runs per edit. `StrokeGather.fill` ([strokeGather.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeGather.ts#L128-L163)) scans `flags` only when refilling on camera move/upload, bounded by `GATHER_MAX` = 40,000 ([rendererParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererParts.ts#L292)) alongside ten attribute copies. Step 1 counts `window.tw.renderer.strokeInstances` on master before any edit and stops if a blueprint adds under 60% at zooms 13 and 16.

3. derived state: `planned` on `StrokeGather`, refreshed in `StrokeGather.fill` alongside its owner
`covers()` ([strokeGather.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeGather.ts#L113-L126)) invalidates both together; recomputing per draw would defeat gathering. Implementation note: when `planned` already exists and a later `fill` finds zero blueprint strokes in the new ranges, `fill` must set `planned.count = 0` so previous-view blueprints are not redrawn.

4. visible: as asked
The rendered picture is unchanged and matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L409-L412) ("Panning is as smooth with blueprints down as without").

5. limits: ok
Step 1's 60% stop rule compares with and without a blueprint in the same run (no fixed ms/MB threshold). No track rule rows added or removed; no penalties or test limits removed.

6. gaps: none
- **Readers/callers checked:** `rnd.gathers` and `StrokeGather` are only read/disposed in [renderer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L397), [L1346](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L1346), [rendererStrokes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererStrokes.ts#L506), [L540-L554](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererStrokes.ts#L540-L554), [L873-L874](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererStrokes.ts#L873-L874), [L918-L919](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererStrokes.ts#L918-L919), and [t7650-lost-strokes.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t7650-lost-strokes.mjs#L36-L41), [L68-L71](file:///C:/Users/anita/projects/maps/trainworld/checks/t7650-lost-strokes.mjs#L68-L71) (calls `dispose()` and wraps `fill` on built lines; unaffected). T-7650's known limit matches [strokeCheck.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/strokeCheck.ts#L61).
- **Master claims, commands, budget:** `window.tw.renderer.strokeInstances` ([renderer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/renderer.ts#L407)), `docs/architecture.md` "Fewer stroke instances" ([architecture.md](file:///C:/Users/anita/projects/maps/trainworld/docs/architecture.md#L472)), and `npm run check --prefix trainworld/app`, `play.mjs`, `changelog.py add` all match master and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L279), [L295](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L295), [L495](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L495). Fits the App logic budget ([CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L118)); no new tests added.

## Goals
T-7719 has no `{goal:...}` head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L409)).
goals: none further away

CHECK: PASS
